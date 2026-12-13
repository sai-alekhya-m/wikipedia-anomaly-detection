"""Read-only, paged discovery over the frozen detector's archive predictions."""
from __future__ import annotations

import csv
from datetime import date
from functools import lru_cache

from archive import ROOT, START, VIEWS
import context_model as cm

INDEX = ROOT / "results/peak_index.csv"
FEATURED = (
    ("2024 Summer Olympics", "2024-08-11"),
    ("DeepSeek", "2025-01-28"),
    ("Oppenheimer (film)", "2024-03-11"),
    ("Eurovision Song Contest 2024", "2024-05-11"),
    ("Chandrayaan-3", "2023-08-24"),
    ("Hurricane Milton", "2024-10-10"),
)


class Discovery:
    def __init__(self, catalog, events, series):
        self.series = series
        self.rows = []
        self.featured = []
        self.titles = set()
        use_context = cm.PATH.is_file() and cm.INDEX.is_file() and VIEWS.is_file()
        self.method = cm.METHOD if use_context else "peak_boost"
        index = cm.INDEX if use_context else INDEX
        if not index.is_file():
            return
        lookup = {}
        with index.open(newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                name = row["article"]
                if name not in catalog:
                    continue
                level = float(row["baseline"] or 0)
                day = date.fromisoformat(row["date"])
                matched = any(abs((date.fromisoformat(e["date"]) - day).days) <= 2
                              for e in events.get(name, []))
                spike = {
                    "article": name, "date": row["date"], "category": catalog[name]["category"],
                    "views": int(row["views"]), "score": float(row["score"]),
                    "fold": round(int(row["views"]) / level, 1) if level > 0 else None,
                    "matched": matched, "split": catalog[name]["split"],
                }
                if (name, row["date"]) in FEATURED:
                    lookup[name, row["date"]] = spike
                self.rows.append(spike)
                self.titles.add(name)
        self.rows.sort(key=lambda row: row["views"], reverse=True)
        self.featured = [self.preview(name, stamp, lookup[name, stamp])
                         for name, stamp in FEATURED if (name, stamp) in lookup]

    def preview(self, name, stamp, spike):
        row = self.series.get(name)
        if row is None or isinstance(row, list):
            return spike
        center = (date.fromisoformat(stamp) - START).days
        return dict(spike, trend=[int(row[j]) if 0 <= j < len(row) and row[j] >= 0 else None
                                 for j in range(center - 21, center + 22)])

    @lru_cache(maxsize=32)
    def search(self, query, category, year, sort, match, page, split=""):
        rows = self.rows
        if query:
            rows = [r for r in rows if query.casefold() in r["article"].casefold()]
        if split:
            rows = [r for r in rows if r["split"] == split]
        if category:
            rows = [r for r in rows if r["category"] == category]
        if year:
            rows = [r for r in rows if r["date"].startswith(year)]
        if match in ("yes", "no"):
            rows = [r for r in rows if r["matched"] == (match == "yes")]
        if sort in ("date", "fold", "score"):
            rows = sorted(rows, key=lambda row: row[sort] or 0, reverse=True)
        size = 12
        start = (page - 1) * size
        return {"total": len(rows), "page": page, "page_size": size,
                "items": [self.preview(r["article"], r["date"], r) for r in rows[start:start + size]]}
