"""Shared traffic and peak-shape features, independent of the Current Events feed.

The reference population consists of train-split titles only. Each candidate
excludes its own page, including during training. No portal dates, categories
or link graph are used here. This is a retrospective detector.
"""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict

import numpy as np

import archive
from make_split import get_split

METHOD = "context_boost"
PATH = archive.ROOT / "results/context_model.json"
METRICS = archive.ROOT / "results/context_metrics.json"
INDEX = archive.ROOT / "results/context_index.csv"
YEARS = np.array([d.year for d in archive.DATES])
STOP = set("the and for that who with from this international national during over into against after between list".split())
EXTRA = (
    "title_words", "title_year", "matches_year", "is_qualified", "short_title_case",
    "prior_max_60", "future_max_60", "before_share", "after_share", "burst_span",
    "start_lift", "finish_lift", "relative_3day_volume", "relative_7day_volume", "gain_rank",
    "second_day_ratio", "weekly_repeat", "prior_volatility", "future_volatility",
    "rise_2d", "fall_2d", "next_day_share", "prev_day_share", "two_week_ratio",
    "three_day_rank", "max_three_day_gap", "local_share_90", "repeat_count",
    "page_lifespan", "page_density", "total_attention", "has_early_history",
    "peak_width", "years_since_start", "same_calendar_week", "prior_90_baseline",
    "ref_bursts", "ref_front", "ref_bursts_near", "ref_front_near",
    "peer_count", "peer_closeness", "peer_lift", "peer_peak", "peer_support",
    "peer_max", "peer_relative", "peer_surge_rank", "peer_simultaneous",
)


def tokens(title):
    return frozenset(w for w in re.findall(r"[^\W_]+", title.casefold())
                     if len(w) > 2 and not w.isdigit() and w not in STOP)


class Reference:
    """Small inverted index of training titles plus leave-one-page-out counts."""

    def __init__(self, series, *, compact=False):
        self.words = {}
        self.postings = defaultdict(list)
        self.surge = {}
        self.series = series if compact else None
        self.total = np.zeros((2, archive.DAYS), np.int32)
        for title, views in series.items():
            if get_split(title) != "train" or not (views >= 0).any():
                continue
            self.words[title] = tokens(title)
            for word in self.words[title]:
                self.postings[word].append(title)
            if not compact:
                self.surge[title] = self.compute_surge(views)
            self.total += self.flags(title)
        self.weights = {term: math.log((1 + len(self.words)) / len(hits))
                        for term, hits in self.postings.items()}

    @staticmethod
    def compute_surge(views):
        observed = views[views >= 0].astype(float)
        level = np.log1p(observed)
        typical = np.median(level)
        logs = np.log1p(np.maximum(views, 0))
        # Counts close to zero can have large ratios on negligible volume.
        rise = np.maximum(0, logs - typical) * np.minimum(views.clip(0) / 50, 1)
        relative = np.maximum(0, rise / max(1, level.max() - typical))
        return np.array([rise, relative], dtype=np.float32)

    def get_surge(self, title):
        if self.series is not None:
            return self.compute_surge(self.series[title])
        return self.surge[title]

    def flags(self, title):
        rise, relative = self.get_surge(title)
        return np.array([rise >= 1.8, (rise >= 1.2) & (relative >= 0.90)])

    def neighbors(self, title):
        terms = tokens(title)
        candidates = Counter()
        for term in sorted(terms):
            hits = self.postings.get(term, ())
            if 0 < len(hits) <= 500:
                for neighbor in hits:
                    if neighbor != title:
                        candidates[neighbor] += self.weights[term]
        if not candidates:
            return []
        total = sum(self.weights.get(term, 9) for term in sorted(terms))
        scores = []
        for other, shared in candidates.items():
            extra = sum(self.weights[w] for w in sorted(self.words[other] - terms))
            scores.append((shared / (total + extra), other))
        return sorted(scores, reverse=True)[:16]

    def features(self, title, days):
        indices = np.clip(days[:, None] + np.arange(-1, 2), 0, archive.DAYS-1)
        counts = self.total - self.flags(title) if title in self.words else self.total
        common = [*counts[:, days], *counts[:, indices].max(axis=2)]
        peers = self.neighbors(title)
        if not peers:
            return common + [np.zeros(len(days))] * 9
        weights = np.array([w for w, _ in peers])[:, None]
        values = np.stack([self.get_surge(t) for _, t in peers])
        daily, prominence = values[:, 0], values[:, 1]
        nearby = daily[:, indices].max(axis=2)
        support = (daily * weights).sum(axis=0) / weights.sum()
        return common + [
            np.full(len(days), len(peers)), np.full(len(days), weights.max()),
            support[days], (nearby * weights).max(axis=0), (nearby >= 1.6).mean(axis=0),
            nearby.max(axis=0), (prominence[:, indices].max(axis=2) * weights).max(axis=0),
            np.searchsorted(np.sort(support), support[days], side="left") / len(support),
            (daily[:, days] >= 1.6).mean(axis=0),
        ]


def extra_features(title, values, days, reference):
    if not len(days):
        return np.empty((0, len(EXTRA)), dtype=np.float32)
    if len(values) != archive.DAYS:
        raise ValueError("Expected the full study calendar.")
    raw = np.asarray(values, dtype=float)
    available = raw >= 0
    v = np.maximum(raw, 0)
    observed = np.flatnonzero(available)
    logs = np.log1p(v)
    x = logs[days]
    padded = np.pad(v, 370)
    center = days[:, None] + 370

    def window(offsets):
        return padded[center + np.asarray(offsets)]

    def constant(value):
        return np.full(len(days), value)

    def rank(values):
        return len(values) - np.searchsorted(np.sort(values), values, side="right")

    past = window(np.arange(-90, 0))
    future = window(np.arange(1, 91))
    before = past[:, -7:].sum(axis=1)
    after = future[:, :7].sum(axis=1)
    peak = v[days]
    close = window(np.arange(-3, 4))
    three = close[:, 2:5].sum(axis=1)
    seven = close.sum(axis=1)
    total = v.sum()
    words = title.split()
    years = [int(y) for y in re.findall(r"\b(?:19|20)\d\d\b", title)]
    same_week = window(np.r_[np.arange(-369, -361), np.arange(362, 370)])
    diffs = np.log1p(peak) - np.log1p(past[:, -2])
    base = past.sum(axis=1) / np.maximum(1, np.pad(available, 370)[center + np.arange(-90, 0)].sum(axis=1))
    local = [
        constant(len(words)), constant(bool(years)), np.isin(YEARS[days], years),
        constant("(" in title), constant(len(words) in (2, 3) and all(w.istitle() for w in words)),
        x - np.log1p(past[:, -60:-3].max(axis=1)), x - np.log1p(future[:, 3:60].max(axis=1)),
        before / peak, after / peak, seven / peak,
        x - logs[observed[0]], x - logs[observed[-1]], three / total, seven / total,
        rank(peak - base), np.minimum(close[:, 2], close[:, 4]) / peak,
        x - np.log1p(window([-14, -7, 7, 14]).max(axis=1)),
        np.log1p(past[:, -14:]).std(axis=1), np.log1p(future[:, :14]).std(axis=1),
        diffs, x - np.log1p(close[:, 5]), close[:, 4] / three, close[:, 2] / three,
        np.log1p(after) - np.log1p(before), rank(three), np.log(three / three.max()),
        peak / (peak + past.sum(axis=1) + future.sum(axis=1)),
        (v[None, :] >= peak[:, None] * 0.75).sum(axis=1),
        constant(len(observed)), constant(len(observed) / (observed[-1] - observed[0] + 1)),
        constant(np.log1p(total)), (days - observed[0] >= 28).astype(float),
        (window(np.arange(-10, 11)) >= peak[:, None] / 2).sum(axis=1),
        (days - observed[0]) // 365, same_week.max(axis=1) / peak, np.log1p(base),
    ]
    return np.column_stack(local + reference.features(title, days)).astype(np.float32)
