"""Paths, data source and fixed experimental choices (mirrors PROTOCOL.md)."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW, INTERIM = ROOT / "data" / "raw", ROOT / "data" / "interim"
RESULTS, SQL, LABELS, MODELS = (ROOT / d for d in ("results", "sql", "labels", "models"))

BASE_URL = "https://files.consumerfinance.gov/f/documents/"
# Official CFPB narratives archive. We start in September 2023 because the complaint
# form changed on 2023-08-24, so issue names are stable over this whole period.
ARCHIVE_FILES = [
    "CCDB_Export_5_September_2023_through_March_2024",
    "CCDB_Export_6_April_2024_through_July_2024",
    "CCDB_Export_7_August_2024_through_October_2024",
    "CCDB_Export_8_November_2024_through_December_2024",
    "CCDB_Export_9_January_2025_through_February_2025",
    "CCDB_Export_10_March_2025_through_April_2025",
    "CCDB_Export_11_May_2025_through_June_2025",
    "CCDB_Export_12_July_2025_through_August_2025",
    "CCDB_Export_13_September_2025_through_October_2025",
    "CCDB_Export_14_November_2025_through_December_2025",
    "CCDB_Export_15_January_2026_through_February_2026",
    "CCDB_Export_16_March_2026",
    "CCDB_Export_17_April_2026",
    "CCDB_Export_18_May_2026",
    "CCDB_Export_19_June_2026",
    "CCDB_Export_20_July_2026",
    "CCDB_Export_21_August_2026",
]
SEED = 20261227
