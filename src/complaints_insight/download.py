"""Download the CFPB archive, check SHA-256 sums, keep only the rows we need."""

import hashlib
import json
import shutil
import urllib.request
import zipfile
from pathlib import Path

import duckdb

from .config import ARCHIVE_FILES, BASE_URL, INTERIM, RAW, ROOT, SQL

CHECKSUMS = ROOT / "data" / "checksums.json"


def sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch(name: str) -> Path:
    path = RAW / f"{name}.zip"
    if not path.exists():
        part = path.with_suffix(".part")
        with urllib.request.urlopen(f"{BASE_URL}{name}.zip", timeout=120) as r, part.open("wb") as f:
            shutil.copyfileobj(r, f)
        part.rename(path)
    return path


def extract(zip_path: Path) -> None:
    out = INTERIM / f"{zip_path.stem}.parquet"
    if out.exists():
        return
    with zipfile.ZipFile(zip_path) as z:
        csv = Path(z.extract(z.namelist()[0], INTERIM))
    sql = (SQL / "01_extract.sql").read_text().format(csv=csv, parquet=out)
    duckdb.execute(sql)
    csv.unlink()


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    INTERIM.mkdir(parents=True, exist_ok=True)
    known: dict[str, str] = json.loads(CHECKSUMS.read_text()) if CHECKSUMS.exists() else {}
    for name in ARCHIVE_FILES:
        path = fetch(name)
        digest = sha256(path)
        if known.setdefault(name, digest) != digest:
            raise ValueError(f"{name}: file changed at the source since this study was run")
        extract(path)
        print("ready:", name, flush=True)
    CHECKSUMS.write_text(json.dumps(known, indent=2) + "\n")


if __name__ == "__main__":
    main()
