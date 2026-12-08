import csv
from collections import defaultdict, Counter
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

INPUT = ROOT / "results/combined_validation_scores_full.csv"
OUTPUT = ROOT / "results/combined_validation_spikes_full.csv"

FIELDS = [
    "article", "method", "start_date", "end_date",
    "peak_date", "peak_views", "peak_fold", "score",
    "days", "spike_type", "baseline_kind"
]


def make_episode(article, group):
    start = date.fromisoformat(group[0]["date"])
    end = date.fromisoformat(group[-1]["date"])

    peak = max(
        group,
        key=lambda row: float(row["actual_views"])
    )

    peak_day = date.fromisoformat(peak["date"])
    methods = {row["method"] for row in group}

    if methods == {"neural"}:
        baseline = "cnn_forecast"
    elif methods == {"history_adaptive"}:
        baseline = "adaptive_short_history"
    else:
        baseline = "mixed"

    return {
        "article": article,
        "method": "neural_adaptive_hybrid",
        "start_date": start.isoformat(),
        "end_date": end.isoformat(),
        "peak_date": peak_day.isoformat(),
        "peak_views": peak["actual_views"],
        "peak_fold": peak["fold"],
        "score": round(
            max(float(row["score"]) for row in group), 4
        ),
        "days": len(group),
        "spike_type": (
            "sudden"
            if (peak_day - start).days <= 1
            else "slow"
        ),
        "baseline_kind": baseline
    }


def main():
    grouped = defaultdict(list)

    with INPUT.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row["flagged"].strip().lower() == "true":
                grouped[row["article"]].append(row)

    episodes = []

    for article, rows in grouped.items():
        rows.sort(key=lambda r: r["date"])
        current = []

        for row in rows:
            if current:
                previous = date.fromisoformat(
                    current[-1]["date"]
                )
                today = date.fromisoformat(row["date"])

                # To merge flagged days separated by at
                # most one non-flagged calendar day.
                if (today - previous).days > 2:
                    episodes.append(
                        make_episode(article, current)
                    )
                    current = []

            current.append(row)

        if current:
            episodes.append(
                make_episode(article, current)
            )

    episodes.sort(
        key=lambda row: (
            row["article"], row["start_date"]
        )
    )

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(episodes)

    kinds = Counter(
        row["baseline_kind"] for row in episodes
    )

    print("COMBINED SPIKE EPISODES")
    print("Flagged anomaly days:", sum(
        len(rows) for rows in grouped.values()
    ))
    print("Merged episodes:", len(episodes))
    print("Articles with spikes:", len(grouped))

    print("\nEpisodes by source:")
    for kind, count in sorted(kinds.items()):
        print(f"{kind}: {count}")

    print("\nTop 5 episodes by score:")
    for row in sorted(
        episodes,
        key=lambda r: r["score"],
        reverse=True
    )[:5]:
        print(
            row["article"],
            row["start_date"],
            "to",
            row["end_date"],
            "Score:",
            row["score"]
        )

    print("\nSaved:", OUTPUT)


if __name__ == "__main__":
    main()
