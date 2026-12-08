import csv
import math
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

NEURAL = ROOT / "results/neural_validation_scores_full.csv"
ADAPTIVE = ROOT / "results/history_adaptive_validation.csv"
OUTPUT = ROOT / "results/combined_validation_scores_full.csv"

FIELDS = [
    "article", "date", "method", "actual_views",
    "predicted_views", "residual", "score",
    "fold", "history_days", "flagged"
]


def load_neural():
    results = []

    with NEURAL.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            results.append({
                "article": row["article"],
                "date": row["date"],
                "method": "neural",
                "actual_views": row["actual_views"],
                "predicted_views": row["predicted_views"],
                "residual": row["residual"],
                "score": row["score"],
                "fold": row["fold"],
                "history_days": "56+",
                "flagged": row["flagged"].strip().lower() == "true"
            })

    return results


def load_adaptive():
    results = []

    with ADAPTIVE.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            actual = float(row["views"])
            predicted = float(row["predicted_views"])

            results.append({
                "article": row["article"],
                "date": row["date"],
                "method": "history_adaptive",
                "actual_views": actual,
                "predicted_views": predicted,
                "residual": round(
                    math.log1p(actual)
                    - math.log1p(max(predicted, 0.0)), 4
                ),
                "score": row["score"],
                "fold": round(
                    actual / max(predicted, 1.0), 4
                ),
                "history_days": row["history_days"],
                "flagged": row["flagged"].strip().lower() == "true"
            })

    return results


def main():
    neural = load_neural()
    adaptive = load_adaptive()

    combined = neural + adaptive

    # A date must not be scored by both detectors.
    keys = set()

    for row in combined:
        key = (row["article"], row["date"])

        if key in keys:
            raise ValueError(f"Duplicate article/date: {key}")

        keys.add(key)

    combined.sort(key=lambda x: (x["article"], x["date"]))

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(combined)

    flags = Counter(
        row["method"]
        for row in combined
        if row["flagged"]
    )

    print("COMBINED DETECTOR RESULTS")
    print("CNN predictions:", len(neural))
    print("Adaptive predictions:", len(adaptive))
    print("Total predictions:", len(combined))

    print("\nCNN flagged days:", flags["neural"])
    print(
        "Adaptive flagged days:",
        flags["history_adaptive"]
    )
    print("Total flagged days:", sum(flags.values()))

    print(
        "Unique articles:",
        len({row["article"] for row in combined})
    )

    print("\nSaved:", OUTPUT)


if __name__ == "__main__":
    main()
