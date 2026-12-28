"""Run the DuckDB SQL steps, remove near-duplicates, save the dataset and its counts."""

import json

import duckdb
import pandas as pd

from .config import INTERIM, RESULTS, SQL
from .dedup import first_of_each_group

DATASET = INTERIM / "dataset.parquet"


def main() -> None:
    con = duckdb.connect()
    con.execute((SQL / "02_prepare.sql").read_text().format(interim=INTERIM))
    df = con.sql("SELECT complaint_id, text, n_words, split, month FROM complaints "
                 "ORDER BY date_received, complaint_id").df()
    long_enough = df[df.n_words >= 10].reset_index(drop=True)
    kept = long_enough[first_of_each_group(long_enough.text.tolist())]
    con.register("kept", kept[["complaint_id"]])
    con.execute((SQL / "03_dataset.sql").read_text().format(out=DATASET))

    by_month = pd.DataFrame({
        "published": df.groupby("month").size(),
        "kept": kept.groupby("month").size(),
    })
    by_month.index = by_month.index.astype(str).str[:7]
    summary = {
        "narratives_in_window": len(df),
        "removed_under_10_words": len(df) - len(long_enough),
        "removed_near_duplicates": len(long_enough) - len(kept),
        "kept": len(kept),
        "kept_by_split": kept.split.value_counts().to_dict(),
        "by_month": by_month.to_dict("index"),
    }
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "data_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "by_month"}, indent=2))


if __name__ == "__main__":
    main()
