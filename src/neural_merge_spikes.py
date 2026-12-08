import csv
from collections import defaultdict
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

INPUT = ROOT / "results/neural_validation_scores.csv"
OUTPUT = ROOT / "results/neural_validation_spikes.csv"

FIELDS = [
    "article",
    "method",
    "start_date",
    "end_date",
    "peak_date",
    "peak_views",
    "peak_fold",
    "score",
    "days",
    "spike_type",
    "baseline_kind"
]


def make_spike(article, group):
    peak = max(
        group,
        key=lambda r: float(r["actual_views"])
    )

    start = date.fromisoformat(group[0]["date"])
    end = date.fromisoformat(group[-1]["date"])
    peak_day = date.fromisoformat(peak["date"])

    return {
        "article": article,
        "method": "neural",
        "start_date": start.isoformat(),
        "end_date": end.isoformat(),
        "peak_date": peak_day.isoformat(),
        "peak_views": peak["actual_views"],
        "peak_fold": peak["fold"],
        "score": round(
            max(float(r["score"]) for r in group), 4
        ),
        "days": len(group),
        "spike_type": (
            "sudden"
            if (peak_day - start).days <= 1
            else "slow"
        ),
        "baseline_kind": "cnn_forecast"
    }


def main():
    flagged = defaultdict(list)

    with INPUT.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row["flagged"].strip().lower() == "true":
                flagged[row["article"]].append(row)

    spikes = []
    flagged_count = 0

    for article, rows in sorted(flagged.items()):
        rows.sort(key=lambda r: r["date"])
        flagged_count += len(rows)

        group = [rows[0]]

        for row in rows[1:]:
            current = date.fromisoformat(row["date"])
            previous = date.fromisoformat(group[-1]["date"])

            if (current - previous).days <= 2:
                group.append(row)
            else:
                spikes.append(make_spike(article, group))
                group = [row]

        spikes.append(make_spike(article, group))

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(spikes)

    print("Flagged anomaly days:", flagged_count)
    print("Merged spike episodes:", len(spikes))
    print("Articles with spikes:", len(flagged))

    print("\nTop 5 spike episodes:")
    for spike in sorted(
        spikes,
        key=lambda r: r["score"],
        reverse=True
    )[:5]:
        print(
            spike["article"],
            spike["start_date"],
            "to",
            spike["end_date"],
            "Score:",
            spike["score"]
        )

    print("\nSaved:", OUTPUT)


if __name__ == "__main__":
    main()
