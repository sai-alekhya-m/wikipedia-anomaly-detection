"""Index the frozen daily archive once. Unobserved days have the sentinel -1."""
from __future__ import annotations

import csv
import hashlib
import os
from datetime import date, timedelta
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
VIEWS = ROOT / "data/processed/pageviews_v2.csv.gz"
CATALOG = ROOT / "data/raw/articles_v2.csv"
CACHE = ROOT / ".cache"
START = date(2023, 1, 1)
END = date(2025, 12, 31)
DAYS = (END - START).days + 1
DATES = tuple(START + timedelta(days=i) for i in range(DAYS))


def catalog():
    with CATALOG.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def build_index(path, titles, destination):
    import pandas as pd

    with path.open("rb") as stream:
        if stream.read(2) != b"\x1f\x8b":
            raise ValueError(f"{path.name} is not a gzip file. Run git lfs pull in this repository.")
    row_for = {title: i for i, title in enumerate(titles)}
    col_for = {day.isoformat(): i for i, day in enumerate(DATES)}
    if len(row_for) != len(titles):
        raise ValueError("Duplicate titles in the article catalog.")
    matrix = np.full((len(titles), DAYS), -1, dtype=np.int32)
    total = 0
    for frame in pd.read_csv(path, chunksize=500_000, keep_default_na=False,
                             dtype={"article": str, "date": str, "views": np.int64}):
        row = frame["article"].map(row_for)
        col = frame["date"].map(col_for)
        values = frame["views"].to_numpy()
        if (row.isna().any() or col.isna().any() or values.min() < 0
                or values.max() > np.iinfo(np.int32).max):
            raise ValueError("Invalid title, date or count in the pageview archive.")
        matrix[row.to_numpy(), col.to_numpy()] = values
        total += len(values)
    if total != np.count_nonzero(matrix >= 0):
        raise ValueError("Duplicate article-days in the pageview archive.")
    destination.parent.mkdir(exist_ok=True, parents=True)
    with NamedTemporaryFile(dir=destination.parent, delete=False) as stream:
        np.save(stream, matrix, allow_pickle=False)
    os.replace(stream.name, destination)


def load_archive():
    titles = [r["article"] for r in catalog()]
    stat = VIEWS.stat()
    signature = f"v1/{stat.st_size}/{stat.st_mtime_ns}/{START}/{END}/{titles!r}"
    key = hashlib.sha256(signature.encode()).hexdigest()[:16]
    path = CACHE / f"views-{key}.npy"
    if os.getenv("WIKIPULSE_SNAPSHOT") == "1" or os.getenv("RENDER") == "true":
        path = CACHE / "render.npy"
    elif not path.is_file():
        print("Indexing the archive for faster lookups on subsequent runs…", flush=True)
        build_index(VIEWS, titles, path)
    matrix = np.load(path, mmap_mode="r", allow_pickle=False)
    if matrix.shape != (len(titles), DAYS):
        raise ValueError(f"Invalid index. Remove {path} and retry.")
    return dict(zip(titles, matrix))


def points(row):
    return [(DATES[i], float(row[i]), True) for i in np.flatnonzero(row >= 0)]


if __name__ == "__main__":
    archive = load_archive()
    print(f"{sum(np.count_nonzero(v >= 0) for v in archive.values()):,} observations")
