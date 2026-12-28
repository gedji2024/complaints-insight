"""Issue classification. `dev` chooses settings on validation; `test` runs the final evaluation once."""

import json
import sys
from itertools import product
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import ComplementNB
from sklearn.svm import LinearSVC

from .config import RESULTS, SEED
from .embed import EMBEDDINGS
from .evaluate import bootstrap, per_class_f1, scores
from .prepare import DATASET

DEV, TEST = RESULTS / "dev_classification.json", RESULTS / "test_classification.json"
LLM_DEV_PREDS, LLM_TEST_PREDS = RESULTS / "llm_dev_predictions.csv", RESULTS / "llm_test_predictions.csv"
N_LLM_DEV, N_LLM_TEST = 150, 500
LEARNING_SIZES, LEARNING_DRAWS = [150, 500, 1500, 5000, 20000], 3


def load() -> pd.DataFrame:
    df = pd.read_parquet(DATASET, columns=["complaint_id", "text", "label", "split"])
    df["y"] = df.label.astype("category").cat.codes.astype(int)
    return df


def labels_of(df: pd.DataFrame) -> list[str]:
    return sorted(df.label.unique())


def llm_sample(df: pd.DataFrame, split: str) -> pd.DataFrame:
    """Fixed random subsample for the LLM, drawn before any prediction is made."""
    n = N_LLM_DEV if split == "val" else N_LLM_TEST
    return df[df.split == split].sample(n, random_state=SEED)


def make_tfidf(min_df: int = 5) -> TfidfVectorizer:
    return TfidfVectorizer(lowercase=True, token_pattern=r"[A-Za-z']{2,}", ngram_range=(1, 2), min_df=min_df,
                           max_features=200_000, sublinear_tf=True, dtype=np.float32)


def linear_svm(c: float, weight: str | None) -> LinearSVC:
    return LinearSVC(C=c, class_weight=weight, random_state=0)


def logistic(c: float, weight: str | None) -> LogisticRegression:
    return LogisticRegression(alpha=1 / c, class_weight=weight, max_iter=500)


def dev() -> None:
    df = load()
    train, val = (df.split == "train").to_numpy(), (df.split == "val").to_numpy()
    y, k = df.y.to_numpy(), df.y.nunique()
    tfidf = make_tfidf()
    x_train, x_val = tfidf.fit_transform(df.text[train]), tfidf.transform(df.text[val])
    emb = np.load(EMBEDDINGS)
    rows: list[dict[str, Any]] = []

    def record(name: str, params: dict, model) -> None:
        a, b = (emb[train], emb[val]) if name == "embeddings_logreg" else (x_train, x_val)
        s = scores(y[val], model.fit(a, y[train]).predict(b), k)
        rows.append({"model": name, "params": params, **s})
        print(rows[-1], flush=True)

    for alpha in (0.1, 0.5, 1.0):
        record("tfidf_nb", {"alpha": alpha}, ComplementNB(alpha=alpha))
    for c, w in product((0.03, 0.1, 0.3), (None, "balanced")):
        record("tfidf_svm", {"c": c, "weight": w}, linear_svm(c, w))
    for c, w in product((1.0, 10.0), (None, "balanced")):
        record("embeddings_logreg", {"c": c, "weight": w}, logistic(c, w))

    chosen = {name: max((r for r in rows if r["model"] == name), key=lambda r: r["macro_f1"])["params"]
              for name in ("tfidf_nb", "tfidf_svm", "embeddings_logreg")}
    DEV.write_text(json.dumps({"validation_runs": rows, "chosen": chosen}, indent=2) + "\n")


def test() -> None:
    df = load()
    names, y, k = labels_of(df), df.y.to_numpy(), df.y.nunique()
    chosen = json.loads(DEV.read_text())["chosen"]
    fit, held = (df.split != "test").to_numpy(), (df.split == "test").to_numpy()
    tfidf = make_tfidf()
    x_fit, x_test = tfidf.fit_transform(df.text[fit]), tfidf.transform(df.text[held])
    emb = np.load(EMBEDDINGS)
    preds = {
        "majority": np.full(held.sum(), np.bincount(y[fit]).argmax()),
        "tfidf_nb": ComplementNB(**chosen["tfidf_nb"]).fit(x_fit, y[fit]).predict(x_test),
        "tfidf_svm": linear_svm(**chosen["tfidf_svm"]).fit(x_fit, y[fit]).predict(x_test),
        "embeddings_logreg": logistic(**chosen["embeddings_logreg"]).fit(emb[fit], y[fit]).predict(emb[held]),
    }
    y_test = y[held]
    out = {"n_fit": int(fit.sum()), "n_test": int(held.sum()),
           "full_test": bootstrap(y_test, preds, k, [("tfidf_svm", "embeddings_logreg"), ("tfidf_svm", "tfidf_nb")]),
           "per_class_f1": {m: per_class_f1(y_test, p, names) for m, p in preds.items()}}
    cm = pd.crosstab(pd.Series(y_test), pd.Series(preds["tfidf_svm"])).reindex(index=range(k), columns=range(k), fill_value=0)
    cm.index, cm.columns = names, names
    cm.to_csv(RESULTS / "confusion_tfidf_svm.csv")

    # Same 500 complaints for every model, including the LLM.
    llm = pd.read_csv(LLM_TEST_PREDS)
    position = {cid: i for i, cid in enumerate(df.complaint_id[held])}
    sub = np.array([position[c] for c in llm.complaint_id])
    code = {name: i for i, name in enumerate(names)}
    sub_preds = {m: p[sub] for m, p in preds.items()} | {"llm_zero_shot": llm.prediction.map(code).to_numpy()}
    out["llm_subsample"] = {"n": len(sub), **bootstrap(
        y_test[sub], sub_preds, k, [("tfidf_svm", "llm_zero_shot"), ("embeddings_logreg", "llm_zero_shot")])}

    # How many labelled complaints does the simple model need to match the zero-shot LLM?
    curve = []
    for n in LEARNING_SIZES:
        for draw in range(LEARNING_DRAWS):
            part = df[fit].sample(n, random_state=SEED + draw)
            vec = make_tfidf(min_df=2)
            model = linear_svm(**chosen["tfidf_svm"]).fit(vec.fit_transform(part.text), part.y)
            p = model.predict(vec.transform(df.text[held]))
            curve.append({"n_labels": n, "draw": draw, **scores(y_test, p, k),
                          "macro_f1_llm_subsample": scores(y_test[sub], p[sub], k)["macro_f1"],
                          "accuracy_llm_subsample": scores(y_test[sub], p[sub], k)["accuracy"]})
    out["learning_curve_tfidf_svm"] = curve
    TEST.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({"full": out["full_test"], "sub": out["llm_subsample"], "curve": curve}, indent=1))


if __name__ == "__main__":
    {"dev": dev, "test": test}[sys.argv[1]]()
