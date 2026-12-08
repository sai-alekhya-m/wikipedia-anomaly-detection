import csv
import statistics
from collections import defaultdict, deque
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

INPUT = ROOT / "results/neural_validation_residuals_full.csv"
OUTPUT = ROOT / "results/neural_validation_scores_full.csv"

HISTORY_DAYS = 56
MIN_HISTORY = 7
THRESHOLD = 3.5
MIN_FOLD = 1.5
SCALE_FLOOR = 0.1


def main():
    articles = defaultdict(list)

    with INPUT.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            articles[row["article"]].append(row)

    results = []

    for article, rows in articles.items():
        rows.sort(key=lambda r: r["date"])
        history = deque()

        for row in rows:
            day = date.fromisoformat(row["date"])
            residual = float(row["residual"])
            actual = float(row["actual_views"])
            predicted = float(row["predicted_views"])

            # Only use past residuals, never future data.
            while history and (day - history[0][0]).days > HISTORY_DAYS:
                history.popleft()

            score = None
            flagged = False

            fold = actual / max(predicted, 1.0)

            if len(history) >= MIN_HISTORY:
                previous = [value for _, value in history]

                center = statistics.median(previous)
                mad = statistics.median(
                    abs(value - center) for value in previous
                )

                score = (
                    0.6745 * (residual - center)
                    / max(mad, SCALE_FLOOR)
                )

                flagged = (
                    residual > 0
                    and score >= THRESHOLD
                    and fold >= MIN_FOLD
                )

            results.append({
                "article": article,
                "date": row["date"],
                "actual_views": actual,
                "predicted_views": round(predicted, 4),
                "residual": round(residual, 4),
                "score": "" if score is None else round(score, 4),
                "fold": round(fold, 4),
                "flagged": flagged
            })

            history.append((day, residual))

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=[
                "article", "date", "actual_views",
                "predicted_views", "residual",
                "score", "fold", "flagged"
            ]
        )
        writer.writeheader()
        writer.writerows(results)

    flagged_rows = [r for r in results if r["flagged"]]
    scored_rows = [r for r in results if r["score"] != ""]

    print("Total predictions:", len(results))
    print("Scored predictions:", len(scored_rows))
    print("Flagged anomaly days:", len(flagged_rows))

    print("\nTop flagged anomaly days:")
    for row in sorted(
        flagged_rows, key=lambda r: r["score"], reverse=True
    )[:5]:
        print(
            row["article"],
            row["date"],
            "Score:", row["score"],
            "Fold:", row["fold"]
        )

    print("\nSaved:", OUTPUT)


if __name__ == "__main__":
    main()
