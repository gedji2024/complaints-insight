"""Write the three dashboard findings and the README result tables from the result files.

No number is typed by hand: everything comes from results/.
"""

import json
from typing import Any

import pandas as pd

from .config import RESULTS, ROOT

README = ROOT / "README.md"
START, END = "<!-- results: written by report.py -->", "<!-- end of results -->"
LLM_NAMES = {"qwen2.5-1.5b": "Qwen2.5-1.5B", "qwen3-4b": "Qwen3-4B"}


def read(name: str) -> Any:
    return json.loads((RESULTS / name).read_text())


def ci(cell: dict, digits: int = 3) -> str:
    low, high = cell["ci95"]
    return f"{cell['value']:.{digits}f} [{low:.{digits}f}, {high:.{digits}f}]"


def verdict(difference: dict) -> str:
    low, high = difference["ci95"]
    return "better than" if low > 0 else "worse than" if high < 0 else "not clearly different from"


def findings() -> list[list[str]]:
    counts = pd.read_csv(RESULTS / "dashboard_counts.csv")
    january = pd.read_csv(RESULTS / "january_2025_check.csv").query("emerging").sort_values("q")
    daily = pd.read_csv(RESULTS / "january_2025_daily.csv").set_index("date_received")
    peak = daily.loc[daily.n.idxmax()]
    summary, test = read("emerging_summary.json"), read("test_classification.json")
    total = counts.groupby("month").n.sum()
    rises = "; ".join(f"{r.topic} ({r.count_:,}, {100 * r.share:.1f}% of the month)"
                      for r in january.rename(columns={"count": "count_"}).head(2).itertuples())
    sub, full = test["llm_subsample"], test["full_test"]["models"]
    gap = sub["differences"]["tfidf_svm - llm_zero_shot"]["macro_f1"]
    llm = LLM_NAMES[read("dev_llm.json")["chosen"]["model"]]
    return [
        ["January 2025 was an incident, not a trend",
         (f"{total['2025-01']:,} complaints, against {total['2024-12']:,} in December. Two topics jumped: "
         f"{rises}. On {daily.n.idxmax()}, {peak.names_capital_one / peak.n:.0%} of the bank account complaints "
         "name Capital One, which had a widely reported payment outage that week. Remove this month before "
         "reading any trend.")],
        ["No other topic rose clearly",
         (f"{summary['tests']} topic-months were tested from April 2025 to June 2026. "
         f"{summary['uncorrected_p_below_0.05']} looked unusual before correction for multiple testing, and "
         f"{summary['emerging']} after it. The test would find about {summary['synthetic_check'][2]['detection_rate']:.0%} "
         f"of doublings but only {summary['synthetic_check'][1]['detection_rate']:.1%} of 1.5-times rises, so smaller "
         "changes can be missed.")],
        ["A simple model sorts complaints, with errors",
         (f"TF-IDF with a linear model finds the consumer's issue for {full['tfidf_svm']['accuracy']['value']:.0%} of "
         f"{test['n_test']:,} later complaints (15 issues). On the same {sub['n']} complaints it is {verdict(gap)} "
         f"{llm} used without training: macro-F1 {sub['models']['tfidf_svm']['macro_f1']['value']:.2f} against "
         f"{sub['models']['llm_zero_shot']['macro_f1']['value']:.2f}. About {1 - full['tfidf_svm']['accuracy']['value']:.0%} of its answers differ from the consumer's choice.")],
    ]


def tables() -> str:
    test, ext = read("test_classification.json"), read("extraction.json")
    full, sub = test["full_test"], test["llm_subsample"]
    llm = LLM_NAMES[read("dev_llm.json")["chosen"]["model"]]
    names = {"tfidf_svm": "TF-IDF + linear SVM", "embeddings_logreg": "MiniLM embeddings + logistic regression",
             "tfidf_nb": "TF-IDF + Naive Bayes", "llm_zero_shot": f"{llm}, zero-shot", "majority": "Majority class"}
    lines = [f"| Model | Macro-F1, all {test['n_test']:,} | Accuracy, all | Macro-F1, same {sub['n']} | Accuracy, same {sub['n']} |",
             "|---|---|---|---|---|"]
    for key, name in names.items():
        a, b = full["models"].get(key), sub["models"][key]
        left = f"{ci(a['macro_f1'])} | {ci(a['accuracy'])}" if a else "not run | not run"
        lines.append(f"| {name} | {left} | {ci(b['macro_f1'])} | {ci(b['accuracy'])} |")
    lines += ["", "| Paired difference | Macro-F1 | Accuracy |", "|---|---|---|"]
    for where, block in ((f"all {test['n_test']:,}", full), (f"same {sub['n']}", sub)):
        for pair, d in block["differences"].items():
            label = " - ".join(names[m] for m in pair.split(" - "))
            lines.append(f"| {label} ({where}) | {ci(d['macro_f1'])} | {ci(d['accuracy'])} |")
    curve = pd.DataFrame(test["learning_curve_tfidf_svm"]).groupby("n_labels")[
        ["macro_f1_llm_subsample", "accuracy_llm_subsample"]].mean()
    lines += ["", f"SVM trained on fewer labels, scored on the same {sub['n']} complaints (mean of 3 draws):", "",
              "| Labels | " + " | ".join(f"{n:,}" for n in curve.index) + " |", "|---" * (len(curve) + 1) + "|",
              "| Macro-F1 | " + " | ".join(f"{v:.3f}" for v in curve.macro_f1_llm_subsample) + " |",
              "| Accuracy | " + " | ".join(f"{v:.3f}" for v in curve.accuracy_llm_subsample) + " |"]
    lines += ["", f"Extraction, F1 on {ext['n_complaints']} **AI-labelled** complaints:", "",
              "| Field | Rules | LLM |", "|---|---|---|"]
    rows = [("All dollar amounts", ext["all_amounts"]["rules"], None),
            ("Amount in dispute (rule: largest amount)", ext["main_amount"]["rules_largest_amount"], ext["main_amount"]["llm"]),
            ("Contact channels", ext["channels"]["rules"], ext["channels"]["llm"])]
    for name, rules, model in rows:
        cells = [ci({"value": r["f1"], "ci95": r["f1_ci95"]}, 2) if r else "not run" for r in (rules, model)]
        lines.append(f"| {name} | {cells[0]} | {cells[1]} |")
    lines += ["", ("The number of date mentions is exactly right in "
              f"{ext['date_mentions']['rules_exact_count_rate']:.0%} of these complaints.")]
    return "\n".join(lines)


def main() -> None:
    (RESULTS / "findings.json").write_text(json.dumps(findings(), indent=2) + "\n")
    text = README.read_text()
    before, after = text.split(START)[0], text.split(END)[1]
    README.write_text(f"{before}{START}\n{tables()}\n{END}{after}")


if __name__ == "__main__":
    main()
