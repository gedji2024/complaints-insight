import json

import duckdb
import numpy as np
import pandas as pd
import pytest

from complaints_insight.config import INTERIM, LABELS, RESULTS, SQL
from complaints_insight.dedup import first_of_each_group
from complaints_insight.evaluate import bootstrap, scores
from complaints_insight.extract import extract_amounts, extract_channels, extract_dates, prf
from complaints_insight.llm import DESCRIPTIONS, issue_schema
from complaints_insight.report import verdict
from complaints_insight.topics import emerging, match_topics

LETTER = "I am writing about the bank account that was closed without any notice and my money is still held by them"


def test_dedup_keeps_first_copy_and_different_text():
    other = "The credit card company charged me a late fee although I paid the full balance before the due date"
    # Changed amounts and case must not hide a copied letter.
    texts = [LETTER, other, LETTER.upper() + " $500", LETTER]
    assert first_of_each_group(texts).tolist() == [True, True, False, False]


def test_prepare_sql_cleans_text_merges_labels_and_splits_by_date(tmp_path):
    raw = pd.DataFrame({
        "complaint_id": [1, 2, 3, 4], "date_received": pd.to_datetime(["2025-12-31", "2026-01-01", "2026-03-01", "2023-01-01"]),
        "product": "Credit card", "sub_product": None, "sub_issue": None, "company_response": "",
        "issue": ["Improper use of your report", "Fees or interest", "Fees or interest", "Fees or interest"],
        "narrative": ["On XX/XX/XXXX I called  XXXX bank", "On XX/XX/year> ok", "plain text", "too old"]})
    raw.to_parquet(tmp_path / "CCDB_Export_test.parquet")
    con = duckdb.connect()
    con.execute((SQL / "02_prepare.sql").read_text().format(interim=tmp_path))
    rows = con.execute("SELECT split, label, text FROM complaints ORDER BY complaint_id").fetchall()
    assert rows == [("train", "Problem with a credit report or credit score", "On I called bank"),
                    ("val", "Fees or interest", "On ok"), ("test", "Fees or interest", "plain text")]


def test_scores_match_hand_computation():
    s = scores(np.array([0, 0, 1, 1]), np.array([0, 1, 1, 1]), 3)
    assert s["accuracy"] == 0.75
    assert s["macro_f1"] == pytest.approx((2 / 3 + 4 / 5) / 2)


def test_bootstrap_interval_contains_value_and_equal_models_have_zero_difference():
    y = np.tile([0, 1], 100)
    p = np.where(np.arange(200) < 150, y, 1 - y)
    out = bootstrap(y, {"a": p, "b": p}, 2, [("a", "b")], reps=100)
    low, high = out["models"]["a"]["accuracy"]["ci95"]
    assert low < 0.75 < high
    assert out["differences"]["a - b"]["accuracy"]["ci95"] == [0, 0]


def test_extraction_rules():
    text = "On XX/XX/2025 I called the branch about {$1,200.50} and $30. They sent an email on March 3, 2025."
    assert extract_amounts(text) == [30.0, 1200.5]
    assert extract_channels(text) == ["phone", "branch", "email"]
    assert len(extract_dates(text)) == 2
    assert extract_amounts("no money here") == []


def test_prf():
    out = prf([{"a", "b"}, set()], [{"a"}, {"c"}])
    assert out["precision"] == 0.5 and out["recall"] == 0.5


def test_llm_schema_only_allows_known_labels():
    assert issue_schema("names", list(DESCRIPTIONS))["properties"]["issue"]["enum"] == list(DESCRIPTIONS)
    assert len(DESCRIPTIONS) == 15


def test_topic_matching_ignores_order():
    a, b = ["fee", "late"], ["fraud", "claim"]
    assert match_topics([a, b], [b, a]).tolist() == [1.0, 1.0]


def test_emerging_flags_a_real_jump_only():
    counts = pd.DataFrame({"jump": [100] * 8 + [300], "flat": [200] * 9}, index=[f"m{i}" for i in range(9)])
    counts["rest"] = 5000 - counts.sum(axis=1)
    found = emerging(counts).query("emerging")
    assert found[["topic", "month"]].values.tolist() == [["jump", "m8"]]


def test_committed_results_contain_no_complaint_text():
    for path in [*RESULTS.glob("*.csv"), *LABELS.glob("*.csv")]:
        assert not {"text", "narrative"} & set(pd.read_csv(path, nrows=1).columns), path


@pytest.mark.skipif(not (INTERIM / "dataset.parquet").exists(), reason="needs the downloaded data")
def test_dataset_split_is_ordered_in_time_and_matches_summary():
    df = pd.read_parquet(INTERIM / "dataset.parquet", columns=["complaint_id", "split", "date_received"])
    limits = df.groupby("split").date_received.agg(["min", "max"])
    assert limits.loc["train", "max"] < limits.loc["val", "min"] and limits.loc["val", "max"] < limits.loc["test", "min"]
    assert df.complaint_id.is_unique
    assert len(df) == json.loads((RESULTS / "data_summary.json").read_text())["kept"]


def test_verdict_needs_the_whole_interval_on_one_side():
    assert verdict({"ci95": [0.1, 0.3]}) == "better than"
    assert verdict({"ci95": [-0.3, -0.1]}) == "worse than"
    assert verdict({"ci95": [-0.1, 0.3]}) == "not clearly different from"
