"""Zero-shot classification and extraction with a small open-weight LLM on CPU.

Model: Qwen2.5-1.5B-Instruct, 4-bit GGUF (Apache-2.0), served locally by llama.cpp (MIT).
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

from .classify import LLM_DEV_PREDS, LLM_TEST_PREDS, labels_of, llm_sample, load
from .config import MODELS, RESULTS

GGUF = MODELS / "qwen2.5-1.5b-instruct-q4_k_m.gguf"
SERVER = MODELS / "llama-b13741" / "llama-server"
PORT = 8099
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


def system_prompt(variant: str, labels: list[str]) -> str:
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
def server() -> Iterator[None]:
    cmd = [SERVER, "-m", GGUF, "--port", PORT, "-c", 4096, "-np", 1, "-t", 4, "--no-webui"]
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
            "temperature": 0, "seed": 0, "max_tokens": 120,
            "response_format": {"type": "json_schema", "json_schema": {"name": "answer", "schema": schema}}}
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.loads(json.load(r)["choices"][0]["message"]["content"])


def classify(sample: pd.DataFrame, variant: str, labels: list[str]) -> pd.DataFrame:
    system, schema, rows = system_prompt(variant, labels), issue_schema(variant, labels), []
    for row in sample.itertuples():
        start = time.perf_counter()
        answer = ask(system, row.text, schema)["issue"]
        rows.append({"complaint_id": row.complaint_id, "variant": variant, "label": row.label,
                     "prediction": answer, "seconds": round(time.perf_counter() - start, 2)})
    out = pd.DataFrame(rows)
    print(variant, "accuracy", (out.label == out.prediction).mean(), "sec/doc", out.seconds.mean(), flush=True)
    return out


def main(stage: str) -> None:
    from sklearn.metrics import f1_score

    df = load()
    labels = labels_of(df)
    with server():
        if stage == "dev":
            runs = pd.concat(classify(llm_sample(df, "val"), v, labels) for v in ("names", "descriptions", "evidence"))
            runs.to_csv(LLM_DEV_PREDS, index=False)
            f1 = {v: f1_score(g.label, g.prediction, average="macro", zero_division=0, labels=sorted(set(g.label)|set(g.prediction)))
                  for v, g in runs.groupby("variant")}
            choice = {"validation_macro_f1": f1, "chosen_prompt": max(f1, key=lambda v: f1[v])}
            (RESULTS / "dev_llm.json").write_text(json.dumps(choice, indent=2) + "\n")
            print(choice)
        else:
            variant = json.loads((RESULTS / "dev_llm.json").read_text())["chosen_prompt"]
            classify(llm_sample(df, "test"), variant, labels).to_csv(LLM_TEST_PREDS, index=False)


if __name__ == "__main__":
    main(sys.argv[1])
