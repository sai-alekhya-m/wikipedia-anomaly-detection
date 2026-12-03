#!/usr/bin/env python3
"""Run labels, page views, the detector, the baselines, and the evaluation.

Page views are downloaded only when data/processed/pageviews_clean.csv.gz
is missing. A second run resumes the download instead of starting over.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
CLEAN = ROOT / "data" / "processed" / "pageviews_clean.csv.gz"


def run(script, *args):
    command = [sys.executable, str(SRC / script), *args]
    print("+", " ".join(command), flush=True)
    subprocess.check_call(command, cwd=ROOT)


def main():
    run("labels.py")
    run("detector.py", "--self-test")
    if not CLEAN.is_file():
        run("collect_pageviews.py")
        run("preprocess_pageviews.py")
    run("detector.py")
    run("baselines.py")
    run("evaluate.py")


if __name__ == "__main__":
    main()
