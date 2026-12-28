"""Topic model (NMF on TF-IDF), stability check, and monthly emerging-topic tests."""

import json
import sys

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.stats import false_discovery_control
from scipy.stats import t as student
from sklearn.decomposition import NMF
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

from .config import INTERIM, LABELS, RESULTS
from .extract import extract_amounts, extract_channels
from .prepare import DATASET

N_FOLDS, TOP_WORDS, K_GRID, MIN_STABILITY = 5, 10, (10, 15, 20, 25, 30), 0.5
WINDOW, FDR, MIN_LIFT = 6, 0.05, 1.25
LAST_FULL_MONTH = "2026-06"  # July 2026 is incomplete in the archive
STOP = [*ENGLISH_STOP_WORDS, "said", "told", "did", "didn", "don", "just", "ve", "wasn", "doesn", "couldn", "xx",
        "bank", "account", "accounts", "card", "credit"]


def vectorise(texts: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    vec = TfidfVectorizer(stop_words=STOP, token_pattern=r"[A-Za-z]{2,}", min_df=20, max_df=0.5,
                          max_features=20_000, sublinear_tf=True, dtype=np.float32)
    return vec.fit_transform(texts), vec.get_feature_names_out()


def fit_nmf(x, k: int) -> NMF:
    return NMF(k, init="nndsvda", max_iter=200, tol=1e-3, random_state=0).fit(x)


def top_words(model: NMF, vocab: np.ndarray) -> list[list[str]]:
    return [vocab[np.argsort(-row)[:TOP_WORDS]].tolist() for row in model.components_]


def match_topics(a: list[list[str]], b: list[list[str]]) -> np.ndarray:
    """Jaccard overlap of the top words of each topic in `a` with its best one-to-one match in `b`."""
    j = np.array([[len(set(s) & set(t)) / len(set(s) | set(t)) for t in b] for s in a])
    rows, cols = linear_sum_assignment(-j)
    return j[rows, cols]


def fit() -> None:
    """Choose k: the largest k whose topics are found again, on average, in 5 disjoint data folds."""
    df = pd.read_parquet(DATASET, columns=["complaint_id", "text"])
    x, vocab = vectorise(df.text)
    folds = np.random.default_rng(0).permutation(len(df)) % N_FOLDS
    runs: dict[int, tuple[NMF, np.ndarray]] = {}
    for k in K_GRID:
        full = fit_nmf(x, k)
        overlap = np.stack([match_topics(top_words(full, vocab), top_words(fit_nmf(x[folds == f], k), vocab))
                            for f in range(N_FOLDS)])
        runs[k] = full, overlap.mean(axis=0)
        print("k", k, "mean stability", round(float(overlap.mean()), 3), flush=True)
    stable = [k for k in K_GRID if runs[k][1].mean() >= MIN_STABILITY]
    k = max(stable) if stable else max(K_GRID, key=lambda k: runs[k][1].mean())
    model, stability = runs[k]
    df["topic"] = model.transform(x).argmax(axis=1)
    df[["complaint_id", "topic"]].to_parquet(INTERIM / "topics.parquet")
    size = df.topic.value_counts(normalize=True)
    out = {"mean_stability_by_k": {str(k): float(s.mean()) for k, (_, s) in runs.items()}, "chosen_k": k,
           "topics": [{"topic": i, "share": float(size.get(i, 0)), "stability": float(stability[i]), "top_words": w}
                      for i, w in enumerate(top_words(model, vocab))]}
    (RESULTS / "topics.json").write_text(json.dumps(out, indent=2) + "\n")
    for t in out["topics"]:
        print(t["topic"], f"{t['share']:.3f} {t['stability']:.2f}", " ".join(t["top_words"]))


def emerging(counts: pd.DataFrame) -> pd.DataFrame:
    """Is a topic's share this month above its share in the previous 6 months?

    One-sided quasi-binomial test: the variance is inflated by the month-to-month dispersion
    seen in the 6 baseline months (never below the binomial variance), with a t reference
    distribution (5 degrees of freedom). Benjamini-Hochberg correction over all topic-months.
    """
    totals = counts.sum(axis=1).to_numpy()
    rows = []
    for name in counts:
        c = counts[name].to_numpy()
        for m in range(WINDOW, len(counts)):
            base, n = c[m - WINDOW : m], totals[m - WINDOW : m]
            p0, p1 = base.sum() / n.sum(), c[m] / totals[m]
            if p0 == 0:
                continue
            dispersion = max(1.0, float((((base - n * p0) ** 2) / (n * p0 * (1 - p0))).sum() / (WINDOW - 1)))
            se = np.sqrt(dispersion * p0 * (1 - p0) * (1 / totals[m] + 1 / n.sum()))
            rows.append({"topic": name, "month": counts.index[m], "count": int(c[m]), "share": p1,
                         "baseline_share": p0, "lift": p1 / p0, "p": float(student.sf((p1 - p0) / se, WINDOW - 1))})
    out = pd.DataFrame(rows)
    out["q"] = false_discovery_control(out.p, method="bh")
    out["emerging"] = (out.q < FDR) & (out.lift >= MIN_LIFT)
    return out


def trends() -> None:
    df = pd.read_parquet(DATASET, columns=["complaint_id", "month", "product", "label", "narrative"])
    df = df.merge(pd.read_parquet(INTERIM / "topics.parquet"), on="complaint_id")
    df["month"] = df.month.astype(str).str[:7]
    names = pd.read_csv(LABELS / "topic_names_ai.csv").set_index("topic").name
    df["topic_name"] = df.topic.map(names)
    full = df[df.month <= LAST_FULL_MONTH]
    result = emerging(pd.crosstab(full.month, full.topic_name))
    result.to_csv(RESULTS / "emerging_topics.csv", index=False, float_format="%.6g")

    # Placebo: with months shuffled between complaints nothing is really emerging.
    rng = np.random.default_rng(0)
    placebo = [int(emerging(pd.crosstab(rng.permutation(full.month), full.topic_name)).emerging.sum()) for _ in range(20)]
    summary = {"tests": len(result), "significant_q_below_0.05": int((result.q < FDR).sum()),
               "emerging": int(result.emerging.sum()), "uncorrected_p_below_0.05": int((result.p < FDR).sum()),
               "placebo_emerging_in_20_shuffles": placebo}
    (RESULTS / "emerging_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary)
    print(result[result.emerging].to_string())

    # Aggregates for the dashboard: counts only, no complaint text.
    df["has_amount"] = df.narrative.map(lambda t: bool(extract_amounts(t)))
    df["max_amount"] = df.narrative.map(lambda t: max(extract_amounts(t), default=np.nan))
    channels = df.narrative.map(extract_channels)
    df.groupby(["month", "product", "label", "topic_name"]).size().rename("n").reset_index().to_csv(
        RESULTS / "dashboard_counts.csv", index=False)
    by_topic = df.groupby("topic_name").agg(n=("topic", "size"), share_with_amount=("has_amount", "mean"),
                                            median_largest_amount=("max_amount", "median"))
    for c in ("phone", "branch", "online", "email", "letter", "chat"):
        by_topic[f"mentions_{c}"] = channels.map(lambda found, c=c: c in found).groupby(df.topic_name).mean()
    by_topic.to_csv(RESULTS / "dashboard_topics.csv", float_format="%.4g")


if __name__ == "__main__":
    {"fit": fit, "trends": trends}[sys.argv[1]]()
