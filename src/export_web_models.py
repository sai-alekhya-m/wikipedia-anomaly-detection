"""Run after retraining. Export CPU inference weights and published baseline peaks."""
import csv
import gzip
import json
import sqlite3
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
for name in ("event_cnn", "neural"):
    weights = torch.load(RESULTS / (name + ".pt"), map_location="cpu", weights_only=True)
    if name == "event_cnn":
        weights = weights["state"]
    np.savez(RESULTS / (name + ".npz"), **{k:v.numpy() for k,v in weights.items()})

# Group rows on disk so the web server only needs to decode one article.
with sqlite3.connect("") as db:
    db.execute("create table peaks(title text, method text, row text)")
    with (ROOT / "data/processed/baseline_spikes_v2.csv").open(newline="") as f:
        db.executemany("insert into peaks values(?,?,?)",
                       ((r[0], r[1], json.dumps(r[2:], separators=(",",":"))) for r in csv.reader(f)
                        if r[1] in ("isolation_forest", "stl")))
    print(db.execute("select method,count(*) from peaks group by method").fetchall(), flush=True)
    with gzip.open(RESULTS / "baseline_peaks.jsonl.gz", "wt") as f:
        for title, method, rows in db.execute("select title,method,group_concat(row) from peaks group by title,method"):
            f.write(json.dumps([title, method]) + "\t[" + rows + "]\n")
