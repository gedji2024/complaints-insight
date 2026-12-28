"""Zero-shot classification and extraction with small open-weight LLMs on CPU.

Models: Qwen2.5-1.5B-Instruct and Qwen3-4B, 4-bit GGUF (Apache-2.0), served locally by llama.cpp (MIT).
The JSON schema is enforced while decoding, so every answer is valid JSON with a known label.
"""

import json
import subprocess
import sys
import time
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager

import pandas as pd
from sklearn.metrics import f1_score

from .classify import LLM_DEV_PREDS, LLM_TEST_PREDS, labels_of, llm_sample, load
from .config import INTERIM, MODELS, RESULTS

GGUF = {"qwen2.5-1.5b": MODELS / "qwen2.5-1.5b-instruct-q4_k_m.gguf", "qwen3-4b": MODELS / "Qwen3-4B-Q4_K_M.gguf"}
# Compared on validation: three simple prompts on the smallest model, then a better prompt on both models.
CANDIDATES = {"qwen2.5-1.5b": ["names", "descriptions", "evidence", "grouped"], "qwen3-4b": ["grouped"]}
SERVER = MODELS / "llama-b13741" / "llama-server"
PORT = 8099
LLM_DEV = RESULTS / "dev_llm.json"
MAX_WORDS = 350  # longer complaints are cut to keep CPU time reasonable

DESCRIPTIONS = {
    "Advertising and marketing, including promotional offers":
        "credit card bonus, reward or promotional rate advertised but not given",
    "Closing an account": "bank account closed or frozen by the bank, or hard to close, or money held after closing",
    "Closing your account": "credit card account closed by the company, or hard to close",
    "Fees or interest": "credit card late fee, annual fee, interest charge or rate",
    "Getting a credit card": "credit card application denied, delayed, or card opened without consent",
    "Managing an account": "bank account deposits, withdrawals, transfers, access, errors, debit card, scams",
    "Opening an account": "bank account could not be opened, opened without consent, or opening bonus not paid",
    "Other features, terms, or problems": "credit card rewards, balance transfer, customer service, other card problem",
    "Problem caused by your funds being low": "bank account overdraft, insufficient funds fee, returned payment",
    "Problem when making payments": "credit card payment not credited, rejected, or problem paying the card bill",
    "Problem with a credit report or credit score": "wrong information on a credit report, or a bad investigation of it",
    "Problem with a lender or other company charging your account":
        "a company or a stranger took money from the bank account without authorization",
    "Problem with a purchase shown on your statement": "credit card dispute, refund not received, or unknown card charge",
    "Struggling to pay your bill": "cannot afford the credit card bill, hardship or payment plan",
    "Trouble using your card": "credit card declined, locked, or credit limit changed",
}
TASK = ("You sort complaints about bank accounts and credit cards. Choose the one issue that best matches "
        "the main problem of the customer.")


GROUPED = """You sort complaints about bank accounts and credit cards by their main problem.
First decide the product: a bank account (checking, savings, debit card, transfers, payment apps) or a credit card.
Then choose one issue from the list of that product.

Bank account issues:
- Managing an account: the general choice for bank accounts. Deposits, withdrawals, transfers, holds, access, \
errors, scams, debit card or payment app problems.
- Problem with a lender or other company charging your account: a charge or debit the customer did not authorize.
- Closing an account: the bank closed or locked the account, or keeps the money after closing it.
- Opening an account: application refused, account opened without consent, or opening bonus not paid.
- Problem caused by your funds being low: overdraft or insufficient funds fees, returned payments.

Credit card issues:
- Problem with a purchase shown on your statement: the general choice for disputed charges, refunds and card fraud.
- Fees or interest: late fee, annual fee, interest.
- Getting a credit card: application refused or delayed, or card opened without consent.
- Closing your account: the company closed the card account, or will not close it.
- Problem when making payments: a card payment was refused, lost or credited late.
- Advertising and marketing, including promotional offers: welcome bonus or promotional rate not given.
- Trouble using your card: card declined or locked, credit limit changed.
- Struggling to pay your bill: hardship, cannot afford the card bill.
- Other features, terms, or problems: rewards, balance transfer, customer service, anything else about a card.

Both products:
- Problem with a credit report or credit score: only when wrong credit report information is the main problem."""


def system_prompt(variant: str, labels: list[str]) -> str:
    if variant == "grouped":
        return GROUPED
    if variant == "names":
        return TASK + "\nIssues:\n" + "\n".join(f"- {name}" for name in labels)
    text = TASK + "\nIssues:\n" + "\n".join(f"- {name}: {DESCRIPTIONS[name]}" for name in labels)
    if variant == "evidence":
        text += "\nFirst write the main problem in at most 15 words, then the issue."
    return text


def issue_schema(variant: str, labels: list[str]) -> dict:
    fields: dict[str, dict] = {"issue": {"type": "string", "enum": labels}}
    if variant == "evidence":
        fields = {"problem": {"type": "string", "maxLength": 120}, **fields}
    return {"type": "object", "properties": fields, "required": list(fields), "additionalProperties": False}


@contextmanager
def server(model: str) -> Iterator[None]:
    cmd = [SERVER, "-m", GGUF[model], "--port", PORT, "-c", 4096, "-np", 1, "-t", 4, "--no-webui",
           "--cache-ram", 0]  # without this, saved prompts fill the memory
    proc = subprocess.Popen([str(c) for c in cmd], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(120):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2)
                break
            except OSError:
                time.sleep(1)
        else:
            raise RuntimeError("llama-server did not start")
        yield
    finally:
        proc.terminate()
        proc.wait()


def ask(system: str, complaint: str, schema: dict, max_words: int = MAX_WORDS) -> dict:
    text = " ".join(complaint.split()[:max_words])
    body = {"messages": [{"role": "system", "content": system},
                         {"role": "user", "content": f"Complaint:\n{text}"}],
            "chat_template_kwargs": {"enable_thinking": False}, "temperature": 0, "seed": 0, "max_tokens": 120,
            "response_format": {"type": "json_schema", "json_schema": {"name": "answer", "schema": schema}}}
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                return json.loads(json.load(r)["choices"][0]["message"]["content"])
        except OSError as error:  # a stalled CPU, not a bad answer: same request again
            print("retry", attempt + 1, error, flush=True)
    raise RuntimeError("no answer from llama-server after 3 attempts")


def classify(sample: pd.DataFrame, model: str, variant: str, labels: list[str]) -> pd.DataFrame:
    """Every answer is saved at once, so an interrupted run restarts where it stopped (delete the file to redo)."""
    system, schema = system_prompt(variant, labels), issue_schema(variant, labels)
    saved = INTERIM / f"llm_{model}_{variant}_{len(sample)}.jsonl"
    rows = [json.loads(line) for line in saved.read_text().splitlines()] if saved.exists() else []
    for row in sample.iloc[len(rows):].itertuples():
        start = time.perf_counter()
        answer = ask(system, row.text, schema)["issue"]
        rows.append({"complaint_id": row.complaint_id, "model": model, "prompt": variant, "label": row.label,
                     "prediction": answer, "seconds": round(time.perf_counter() - start, 2)})
        with saved.open("a") as f:
            f.write(json.dumps(rows[-1]) + "\n")
    out = pd.DataFrame(rows)
    print(model, variant, "accuracy", (out.label == out.prediction).mean(), "sec/doc", out.seconds.mean(), flush=True)
    return out


def macro_f1(answers: pd.DataFrame) -> float:
    used = sorted({*answers.label, *answers.prediction})
    return float(f1_score(answers.label, answers.prediction, average="macro", labels=used, zero_division=0))


def main(stage: str) -> None:
    df = load()
    labels = labels_of(df)
    if stage == "dev":
        runs = []
        for model, prompts in CANDIDATES.items():
            with server(model):
                runs += [classify(llm_sample(df, "val"), model, prompt, labels) for prompt in prompts]
        pd.concat(runs).to_csv(LLM_DEV_PREDS, index=False)
        rows = [{"model": r.model.iloc[0], "prompt": r.prompt.iloc[0], "macro_f1": macro_f1(r),
                 "accuracy": float((r.label == r.prediction).mean())} for r in runs]
        best = max(rows, key=lambda r: r["macro_f1"])
        LLM_DEV.write_text(json.dumps({"validation_runs": rows, "chosen": best}, indent=2) + "\n")
        print(best)
    else:
        best = json.loads(LLM_DEV.read_text())["chosen"]
        with server(best["model"]):
            classify(llm_sample(df, "test"), best["model"], best["prompt"], labels).to_csv(LLM_TEST_PREDS, index=False)


if __name__ == "__main__":
    main(sys.argv[1])
