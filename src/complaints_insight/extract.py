"""Information extraction: dollar amounts, contact channels, dates. Rules versus the small LLM.

The rules were written by looking at training complaints only. The 60 checked complaints
come from the test months and are AI-labelled (see labels/README.md), not human-labelled.
"""

import json
import re
import sys

import pandas as pd

from .config import LABELS, RESULTS, SEED
from .prepare import DATASET

AMOUNT = re.compile(r"\$\s?(\d[\d,]*(?:\.\d+)?)")
DATE = re.compile(
    r"X+/X+/(?:year>|scrub>)?(?:X{4}|\d{4})?"  # redacted by the CFPB: XX/XX/XXXX, XX/XX/year>, XX/XX/2025
    r"|\b\d{1,2}/\d{1,2}/\d{2,4}\b"
    r"|\b(?:January|February|March|April|May|June|July|August|September|October|November|December)"
    r"\s+(?:\d{1,2}(?:st|nd|rd|th)?,?\s+)?(?:\d{4}|X{4})\b")
CHANNEL_RULES = {
    "phone": r"\b(?:phone|telephone|called|calling|calls?|spoke|hung up|on hold|hotline)\b",
    "branch": r"\b(?:branch|in person|teller|went (?:in)?to the bank|bank manager)\b",
    "online": r"\b(?:online|website|app|web site|portal|log(?:ged)? ?in)\b",
    "email": r"\be-?mail(?:s|ed|ing)?\b",
    "letter": r"\b(?:letters?|mailed|by mail|in the mail|certified mail|fax(?:ed)?)\b",
    "chat": r"\b(?:chat|chatted|secure messages?|messaged)\b",
}
CHANNELS = list(CHANNEL_RULES)
N_CHECKED, MAX_CHARS = 60, 2600  # labels, rules and LLM all see the same first 2,600 characters
CHECK_FILE, LLM_FILE = LABELS / "extraction_ai_labels.csv", RESULTS / "llm_extraction.csv"


def extract_amounts(narrative: str) -> list[float]:
    return sorted({float(a.replace(",", "")) for a in AMOUNT.findall(narrative)})


def extract_channels(narrative: str) -> list[str]:
    return [name for name, rule in CHANNEL_RULES.items() if re.search(rule, narrative, re.IGNORECASE)]


def extract_dates(narrative: str) -> list[str]:
    return DATE.findall(narrative)


def checked_sample() -> pd.DataFrame:
    df = pd.read_parquet(DATASET, columns=["complaint_id", "narrative", "text", "split"])
    sample = df[df.split == "test"].sample(N_CHECKED, random_state=SEED + 1)
    return sample.assign(narrative=sample.narrative.str[:MAX_CHARS])


def run_llm() -> None:
    from .llm import LLM_DEV, ask, server

    system = ("You read complaints about banks. Return JSON with two fields. "
              "channels: every channel the customer and the bank used to contact each other about the problem. "
              "main_amount: the dollar amount in dispute, or null if no amount is given.")
    schema = {"type": "object", "additionalProperties": False, "required": ["channels", "main_amount"],
              "properties": {"channels": {"type": "array", "items": {"type": "string", "enum": CHANNELS}, "maxItems": 6},
                             "main_amount": {"type": ["number", "null"]}}}
    rows = []
    with server(json.loads(LLM_DEV.read_text())["chosen"]["model"]):
        for row in checked_sample().itertuples():
            answer = ask(system, row.narrative, schema, max_words=1000)
            rows.append({"complaint_id": row.complaint_id, "channels": "|".join(sorted(set(answer["channels"]))),
                         "main_amount": answer["main_amount"]})
    pd.DataFrame(rows).to_csv(LLM_FILE, index=False)


def prf(true: list[set], pred: list[set]) -> dict[str, float]:
    """Micro precision, recall and F1 over sets of extracted items."""
    hit = sum(len(t & p) for t, p in zip(true, pred))
    n_true, n_pred = sum(map(len, true)), sum(map(len, pred))
    return {"precision": hit / max(1, n_pred), "recall": hit / max(1, n_true), "f1": 2 * hit / max(1, n_true + n_pred),
            "n_true": n_true, "n_pred": n_pred}


def with_interval(true: list[set], pred: list[set], reps: int = 1000) -> dict:
    index = pd.Series(range(len(true)))
    draws = [prf([true[i] for i in s], [pred[i] for i in s])["f1"]
             for s in (index.sample(frac=1, replace=True, random_state=r) for r in range(reps))]
    ci = pd.Series(draws).quantile([0.025, 0.975]).tolist()
    return {**prf(true, pred), "f1_ci95": ci}


def evaluate() -> None:
    def split(col: pd.Series) -> list[set]:
        return [set(filter(None, v.split("|"))) for v in col.fillna("")]

    gold = pd.read_csv(CHECK_FILE, dtype={"channels": str, "amounts": str})
    llm = pd.read_csv(LLM_FILE).set_index("complaint_id").loc[gold.complaint_id]
    text = checked_sample().set_index("complaint_id").narrative.loc[gold.complaint_id].tolist()
    rule_amounts = [extract_amounts(t) for t in text]
    main_true = [{v} if pd.notna(v) else set() for v in gold.main_amount]
    out = {
        "n_complaints": len(gold), "label_source": "AI-labelled, not human-labelled",
        "all_amounts": {"rules": with_interval([{float(x) for x in s} for s in split(gold.amounts)],
                                               [set(a) for a in rule_amounts])},
        "date_mentions": {"rules_exact_count_rate": float(pd.Series(
            [len(extract_dates(t)) == n for t, n in zip(text, gold.n_dates)]).mean())},
        "main_amount": {
            "rules_largest_amount": with_interval(main_true, [set(a[-1:]) for a in rule_amounts]),
            "llm": with_interval(main_true, [{v} if pd.notna(v) else set() for v in llm.main_amount])},
        "channels": {"rules": with_interval(split(gold.channels), [set(extract_channels(t)) for t in text]),
                     "llm": with_interval(split(gold.channels), split(llm.channels))},
    }
    (RESULTS / "extraction.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    {"llm": run_llm, "evaluate": evaluate}[sys.argv[1]]()
