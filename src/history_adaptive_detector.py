import math
import statistics
from datetime import date, timedelta

MIN_HISTORY = 7
FULL_HISTORY = 56
LOCAL_WINDOW = 28
WEEKDAY_SMOOTHING = 3
UNCERTAINTY_STRENGTH = 14
THRESHOLD = 3.5
MIN_FOLD = 1.5


def score_short_history(points, use_reliability=True, use_weekday=True):
    """Score days with 7–55 consecutive prior observations."""
    scored = []
    streak = []
    previous_day = None

    for day, views, observed in sorted(points, key=lambda x: x[0]):
        if not observed or not math.isfinite(views) or views < 0:
            streak = []
            previous_day = None
            continue

        if previous_day is not None and day != previous_day + timedelta(days=1):
            streak = []

        n = len(streak)

        if MIN_HISTORY <= n < FULL_HISTORY:
            history = streak[-LOCAL_WINDOW:]
            logs = [math.log1p(v) for _, v in history]
            local_level = statistics.median(logs)

            weekday_logs = [
                math.log1p(v)
                for d, v in history
                if d.weekday() == day.weekday()
            ]

            weekday_weight = (len(weekday_logs) / (len(weekday_logs) + WEEKDAY_SMOOTHING)
                if use_weekday else 0.0)

            weekday_level = (
                statistics.median(weekday_logs)
                if weekday_logs else local_level
            )

            expected_log = (
                (1 - weekday_weight) * local_level
                + weekday_weight * weekday_level
            )

            mad = statistics.median(
                abs(v - local_level) for v in logs
            )

            reliability = n / (n + UNCERTAINTY_STRENGTH)
            residual = math.log1p(views) - expected_log

            reliability_factor = (
                math.sqrt(reliability) if use_reliability else 1.0
            )

            score = (
                0.6745 * residual * reliability_factor
                / max(mad, 0.1)
            )

            predicted_views = math.expm1(expected_log)
            fold = views / max(predicted_views, 1.0)

            weekday_gate = (
                not use_weekday
                or not weekday_logs
                or views / max(math.expm1(weekday_level), 1.0)
                >= MIN_FOLD
            )

            flagged = (
                residual > 0
                and score >= THRESHOLD
                and fold >= MIN_FOLD
                and weekday_gate
            )

            scored.append({
                "date": day.isoformat(),
                "views": views,
                "predicted_views": round(predicted_views, 4),
                "history_days": n,
                "weekday_observations": len(weekday_logs),
                "reliability": round(reliability, 4),
                "score": round(score, 4),
                "flagged": flagged,
            })

        streak.append((day, views))
        previous_day = day

    return scored


def self_test():
    start = date(2023, 1, 1)

    flat = [
        (start + timedelta(days=i), 20.0, True)
        for i in range(31)
    ]

    flat_scores = score_short_history(flat)
    assert not any(row["flagged"] for row in flat_scores)

    with_spike = flat[:-1] + [
        (start + timedelta(days=30), 800.0, True)
    ]

    spike_scores = score_short_history(with_spike)

    assert sum(row["flagged"] for row in spike_scores) == 1
    assert spike_scores[-1]["flagged"]

    seasonal = [
        (
            start + timedelta(days=i),
            180.0 if (start + timedelta(days=i)).weekday() >= 5
            else 100.0,
            True
        )
        for i in range(55)
    ]

    seasonal_scores = score_short_history(seasonal)

    assert not any(row["flagged"] for row in seasonal_scores)

    print("Short-history self-test passed")
    print("Flat series: 0 flagged days")
    print("Planted spike: 1 flagged day")
    print("Normal weekly pattern: 0 flagged days")
    print("Example spike:", spike_scores[-1])


if __name__ == "__main__":
    self_test()
