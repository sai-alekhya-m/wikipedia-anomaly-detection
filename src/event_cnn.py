#!/usr/bin/env python3
"""Supervised event CNN.

The original network predicts the next day's log views and flags a large
forecast residual. That tracks the seasonal detector. This one keeps a
next-day head, and adds an event head: the chance that today is the peak of
a Current Events spike.

Each window is 56 days ending today. The channels are the log view count, a
missing-day mask, the residual against the same-weekday median, log fold,
the day-to-day jump, the weekday, and the share of recurring co-mentioned
pages that are also high. Dilated convolutions read that sequence. A day is
flagged only when it is a local peak, the fold clears a floor, and the event
probability clears a threshold. Peaks are not merged, so a long quiet gap
cannot become one spike.

Weights are fit on train articles only. A slice of train (hash % 10 == 2) is
used for early stopping and is not in the gradient. The threshold is chosen
on validation only. Test is scored once, after that choice is frozen.
"""

from __future__ import annotations

import argparse
import json
import math
import threading
import time
import warnings
from collections import defaultdict
from contextlib import nullcontext
from datetime import timedelta

import numpy as np
try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset
except ImportError:
    nn = None  # The web app runs exported weights with NumPy.

import class_models as cm
import detector as det
from make_split import article_number

MODEL_PATH = cm.ROOT / "results" / "event_cnn.pt"
METRICS_PATH = cm.ROOT / "results" / "event_cnn_metrics.json"
SPIKES_PATH = cm.ROOT / "data" / "processed" / "event_cnn_spikes.csv"

WINDOW = 56
CHANNELS = 13
MIN_OBSERVED = 14
MIN_FOLD = det.MIN_FOLD
CANDIDATE_FOLD = 1.35
LABEL_RADIUS = 2
MAX_EPOCHS = 18
PATIENCE = 4
BATCH = 256
MIN_VAL_F1 = 0.28
# Chosen on validation only, after the CNN threshold was frozen.
# A day the network cannot score (fewer than 14 observed days in the window)
# is marked when it is a local peak and a large jump for a young page.
DEBUT_RULE = {"prior_cap": 13, "minimum": 200, "ratio": 4, "early": 1000, "cap": 2}
PROB_GRID = (0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.92)
FOLD_GRID = (1.35, 1.5, 2.0, 2.5, 3.0)
CAP_GRID = (None, 4, 8)

_RUNTIME = None
_LOCK = threading.Lock()


class EventCNN(nn.Module if nn else object):
    """Dilated temporal network with a forecast head and an event head."""

    def __init__(self, channels=CHANNELS):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(channels, 64, kernel_size=5, padding=2),
            nn.GroupNorm(8, 64),
            nn.ReLU(),
        )
        self.mid = nn.Sequential(
            nn.Conv1d(64, 64, kernel_size=5, padding=4, dilation=2),
            nn.GroupNorm(8, 64),
            nn.ReLU(),
            nn.Dropout(0.1),
        )
        self.wide = nn.Sequential(
            nn.Conv1d(64, 64, kernel_size=5, padding=8, dilation=4),
            nn.GroupNorm(8, 64),
            nn.ReLU(),
            nn.Dropout(0.1),
        )
        self.forecast = nn.Linear(192, 1)
        self.event = nn.Sequential(
            nn.Linear(192, 64),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(64, 1),
        )

    def encode(self, series):
        hidden = self.stem(series)
        hidden = hidden + self.mid(hidden)
        hidden = hidden + self.wide(hidden)
        average = hidden.mean(dim=-1)
        peak = hidden.amax(dim=-1)
        today = hidden[:, :, -1]
        return torch.cat((average, peak, today), dim=-1)

    def forward(self, series):
        encoded = self.encode(series)
        forecast = self.forecast(encoded).squeeze(-1)
        event = self.event(encoded).squeeze(-1)
        return forecast, event


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def previous_medians(values, window=8):
    """Median of the previous calendar slots. Strict needs four, loose needs one."""
    values = np.asarray(values, dtype=np.float64)
    length = len(values)
    padded = np.empty(length + window, dtype=np.float64)
    padded[:window] = np.nan
    padded[window:] = values
    view = np.lib.stride_tricks.sliding_window_view(padded, window)[:length]
    count = np.isfinite(view).sum(axis=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        medians = np.nanmedian(view, axis=1)
    strict = np.where(count >= 4, medians, np.nan).astype(np.float32)
    loose = np.where(count >= 1, medians, np.nan).astype(np.float32)
    return strict, loose


def weekday_levels(logv):
    strict = np.full(cm.N_DAYS, np.nan, dtype=np.float32)
    loose = np.full(cm.N_DAYS, np.nan, dtype=np.float32)
    for weekday in range(7):
        idx = np.flatnonzero(cm.WEEKDAY == weekday)
        strict_w, loose_w = previous_medians(logv[idx])
        strict[idx] = strict_w
        loose[idx] = loose_w
    return strict, loose


def _median(values):
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[mid]
    return 0.5 * (ordered[mid - 1] + ordered[mid])


def apply_early_level(logv, views, observed, strict, loose):
    """Fill the first months of a new page with the median of earlier days."""
    level = strict.copy()
    weekday_ok = np.ones(cm.N_DAYS, dtype=bool)
    present = np.flatnonzero(observed)
    if len(present) == 0:
        return level, weekday_ok
    start = int(present[0])
    end = min(cm.N_DAYS, start + 120)
    history = []
    for index in range(start, end):
        if not np.isfinite(level[index]) and len(history) >= 7 and observed[index]:
            level[index] = _median(history[-28:])
            if np.isfinite(loose[index]):
                seasonal = math.expm1(float(loose[index]))
                if seasonal > 1e-6 and float(views[index]) / seasonal < MIN_FOLD:
                    weekday_ok[index] = False
        if observed[index]:
            history.append(float(logv[index]))
    return level, weekday_ok


def history_count(observed):
    cumulative = np.cumsum(observed.astype(np.int32))
    count = np.empty(cm.N_DAYS, dtype=np.int32)
    count[:WINDOW] = cumulative[:WINDOW]
    count[WINDOW:] = cumulative[WINDOW:] - cumulative[:-WINDOW]
    return count


def local_peak_mask(views, observed):
    previous = np.full(cm.N_DAYS, np.nan, dtype=np.float32)
    nxt = np.full(cm.N_DAYS, np.nan, dtype=np.float32)
    previous[1:] = views[:-1]
    nxt[:-1] = views[1:]
    previous_ok = np.isfinite(previous)
    next_ok = np.isfinite(nxt)
    higher = np.where(previous_ok, views > previous, True)
    not_lower = np.where(next_ok, views >= nxt, True)
    return observed & higher & not_lower


def prepare_article(views):
    views = np.asarray(views, dtype=np.float32)
    if views.shape != (cm.N_DAYS,):
        raise ValueError(f"Expected {cm.N_DAYS} days, got {views.shape}.")
    observed = np.isfinite(views)
    logv = np.full(cm.N_DAYS, np.nan, dtype=np.float32)
    logv[observed] = np.log1p(views[observed])
    strict, loose = weekday_levels(logv)
    level, weekday_ok = apply_early_level(logv, views, observed, strict, loose)
    residual = np.zeros(cm.N_DAYS, dtype=np.float32)
    known = observed & np.isfinite(level)
    residual[known] = logv[known] - level[known]
    seasonal = np.expm1(level)
    fold = np.ones(cm.N_DAYS, dtype=np.float32)
    usable = known & (seasonal > 1e-6)
    fold[usable] = np.clip(views[usable] / seasonal[usable], 0, 100)
    fold[known & (seasonal <= 1e-6) & (views > 0)] = 100
    enough = history_count(observed) >= MIN_OBSERVED
    rising = residual > 0
    peak = (
        local_peak_mask(views, observed)
        & rising
        & (fold >= CANDIDATE_FOLD)
        & enough
        & weekday_ok
    )
    return {
        "views": views,
        "level": level,
        "fold": fold,
        "peak": peak,
        "lift": rising & (fold >= MIN_FOLD) & observed & weekday_ok,
        "enough": enough,
        "observed": observed,
    }


def debut_indices(pack):
    """Local peaks on a young page that the event head never sees."""
    views = pack["views"]
    observed = pack["observed"]
    enough = pack["enough"]
    peak = local_peak_mask(views, observed)
    chosen = []
    history = []
    rule = DEBUT_RULE
    for index in range(cm.N_DAYS):
        if not observed[index]:
            continue
        prior = len(history)
        median = float(np.median(history[-28:])) if prior >= 3 else None
        keep = False
        if peak[index] and not enough[index] and prior <= rule["prior_cap"]:
            if prior < 3:
                keep = float(views[index]) >= rule["early"]
            elif median and float(views[index]) >= rule["minimum"] and float(views[index]) >= rule["ratio"] * median:
                keep = True
        if keep:
            chosen.append((float(views[index]), int(index)))
        history.append(float(views[index]))
    chosen.sort(reverse=True)
    return [index for _views, index in chosen[: rule["cap"]]]


def label_near(days):
    mask = np.zeros(cm.N_DAYS, dtype=bool)
    for day in days:
        if day < 0 or day >= cm.N_DAYS:
            continue
        start = max(0, int(day) - LABEL_RADIUS)
        end = min(cm.N_DAYS, int(day) + LABEL_RADIUS + 1)
        mask[start:end] = True
    return mask


def build_windows(pack, rate, indices):
    indices = np.asarray(indices, dtype=np.int32)
    count = len(indices)
    windows = np.zeros((count, CHANNELS, WINDOW), dtype=np.float32)
    if count == 0:
        return windows
    offsets = np.arange(WINDOW, dtype=np.int32)
    days = indices[:, None] - (WINDOW - 1) + offsets[None, :]
    valid = (days >= 0) & (days < cm.N_DAYS)
    safe = np.clip(days, 0, cm.N_DAYS - 1)
    views = pack["views"][safe]
    missing = (~np.isfinite(views)) | (~valid)
    present = ~missing
    logs = np.zeros((count, WINDOW), dtype=np.float32)
    logs[present] = np.log1p(views[present])
    windows[:, 0, :] = logs / 8.0
    windows[:, 1, :] = missing.astype(np.float32)
    level = pack["level"][safe]
    known = np.isfinite(level) & present
    residual = np.zeros((count, WINDOW), dtype=np.float32)
    residual[known] = np.clip(logs[known] - level[known], -2.5, 4.0)
    windows[:, 2, :] = residual
    fold = pack["fold"][safe]
    log_fold = np.zeros((count, WINDOW), dtype=np.float32)
    log_fold[known] = np.clip(np.log(np.maximum(fold[known], 1e-3)), -1.0, 4.0)
    windows[:, 3, :] = log_fold
    jump = np.zeros((count, WINDOW), dtype=np.float32)
    both = present[:, 1:] & present[:, :-1]
    raw = logs[:, 1:] - logs[:, :-1]
    jump[:, 1:] = np.where(both, np.clip(raw, -2.0, 3.0), 0.0)
    windows[:, 4, :] = jump
    weekday = cm.WEEKDAY[safe]
    for slot in range(7):
        windows[:, 5 + slot, :] = ((weekday == slot) & valid).astype(np.float32)
    if rate is not None:
        taken = rate[safe].astype(np.float32, copy=False)
        taken = np.where(valid, taken, 0.0)
        windows[:, 12, :] = taken
    return windows


def neighbor_rate(article, neighbors, lifts):
    linked = neighbors.get(article) or []
    rate = np.zeros(cm.N_DAYS, dtype=np.float32)
    if not linked:
        return rate
    for other in linked:
        mask = lifts.get(other)
        if mask is not None:
            rate += mask
    rate /= len(linked)
    return rate


def take(rows, cap, rng):
    if cap is None or len(rows) <= cap:
        return rows
    picked = rng.choice(len(rows), size=cap, replace=False)
    return [rows[int(index)] for index in picked]


def collect_examples(prepared, split, indexed, rng):
    fit_pos, fit_hard, fit_easy = [], [], []
    monitor_pos, monitor_hard, monitor_easy = [], [], []
    fit_articles = set()
    for article, pack in prepared.items():
        which = split.get(article)
        if which != "train":
            continue
        number = article_number(article)
        if number % 5 == 0 or number % 10 == 1:
            raise RuntimeError(f"{article} is in train and also in a held-out split.")
        monitor = number % 10 == 2
        near = label_near(indexed.get(article, ()))
        peaks = np.flatnonzero(pack["peak"])
        positives = fit_pos if not monitor else monitor_pos
        hard = fit_hard if not monitor else monitor_hard
        easy = fit_easy if not monitor else monitor_easy
        if not monitor:
            fit_articles.add(article)
        for index in peaks:
            fold = float(pack["fold"][index])
            row = (article, int(index), fold)
            if near[index]:
                positives.append(row)
            else:
                hard.append(row)
        easy_idx = np.flatnonzero(
            pack["observed"] & pack["enough"] & ~near & ~pack["peak"] & (pack["fold"] < 1.2)
        )
        if len(easy_idx):
            choice = easy_idx if len(easy_idx) <= 3 else rng.choice(easy_idx, size=3, replace=False)
            for index in np.asarray(choice).tolist():
                easy.append((article, int(index), float(pack["fold"][index])))
    if not fit_pos:
        raise RuntimeError("No positive train peaks.")
    mild = [row for row in fit_hard if row[2] < 3]
    sharp = [row for row in fit_hard if row[2] >= 3]
    kept_hard = take(mild, len(fit_pos) * 2, rng) + take(sharp, len(fit_pos) * 2, rng)
    kept_easy = take(fit_easy, len(fit_pos), rng)
    mon_hard = take(monitor_hard, max(len(monitor_pos) * 4, 1), rng)
    mon_easy = take(monitor_easy, max(len(monitor_pos), 1), rng)
    fit_rows = [(row, 1) for row in fit_pos] + [(row, 0) for row in kept_hard + kept_easy]
    monitor_rows = [(row, 1) for row in monitor_pos] + [(row, 0) for row in mon_hard + mon_easy]
    summary = {
        "fit_positives": len(fit_pos),
        "fit_hard_negatives": len(kept_hard),
        "fit_easy_negatives": len(kept_easy),
        "fit_articles": len(fit_articles),
        "monitor_positives": len(monitor_pos),
        "monitor_rows": len(monitor_rows),
    }
    print(
        f"train peaks {len(fit_pos):,}  hard {len(kept_hard):,}  easy {len(kept_easy):,}  "
        f"monitor rows {len(monitor_rows):,}",
        flush=True,
    )
    return fit_rows, monitor_rows, summary


def stack_examples(rows, prepared, neighbors, lifts, rates):
    if not rows:
        empty = np.zeros((0, CHANNELS, WINDOW), dtype=np.float32)
        return empty, np.zeros(0, np.float32), np.zeros(0, np.float32), np.zeros(0, np.float32)
    grouped = defaultdict(list)
    for (article, index, _fold), label in rows:
        grouped[article].append((index, label))
    windows = []
    labels = []
    nxt = []
    mask = []
    for article, items in grouped.items():
        pack = prepared[article]
        if article not in rates:
            rates[article] = neighbor_rate(article, neighbors, lifts)
        indices = np.asarray([item[0] for item in items], dtype=np.int32)
        windows.append(build_windows(pack, rates[article], indices))
        labels.extend(item[1] for item in items)
        views = pack["views"]
        observed = pack["observed"]
        for index in indices.tolist():
            future = index + 1
            if future < cm.N_DAYS and observed[future]:
                nxt.append(float(np.log1p(views[future]) / 8.0))
                mask.append(1.0)
            else:
                nxt.append(0.0)
                mask.append(0.0)
    return (
        np.concatenate(windows),
        np.asarray(labels, dtype=np.float32),
        np.asarray(nxt, dtype=np.float32),
        np.asarray(mask, dtype=np.float32),
    )


def run_epoch(model, loader, optimizer, pos_weight, device, train):
    model.train(train)
    event_total = 0.0
    forecast_total = 0.0
    seen = 0
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    context = nullcontext() if train else torch.no_grad()
    with context:
        for series, target, future, future_mask in loader:
            series = series.to(device)
            target = target.to(device)
            future = future.to(device)
            future_mask = future_mask.to(device)
            if train:
                series = series.clone()
                series[:, 0, :] = series[:, 0, :] + torch.randn_like(series[:, 0, :]) * 0.02
                optimizer.zero_grad(set_to_none=True)
            forecast, logits = model(series)
            event_loss = criterion(logits, target)
            active = future_mask > 0
            if bool(active.any()):
                forecast_loss = nn.functional.smooth_l1_loss(forecast[active], future[active])
            else:
                forecast_loss = torch.zeros((), device=device)
            if train:
                (event_loss + 0.3 * forecast_loss).backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            batch = len(target)
            event_total += float(event_loss.detach()) * batch
            forecast_total += float(forecast_loss.detach()) * batch
            seen += batch
    if seen == 0:
        return 0.0, 0.0
    return event_total / seen, forecast_total / seen


def train_model(fit, monitor, device):
    fit_x, fit_y, fit_next, fit_mask = fit
    mon_x, mon_y, mon_next, mon_mask = monitor
    positives = max(float(fit_y.sum()), 1.0)
    pos_weight = torch.tensor([(len(fit_y) - positives) / positives], device=device)
    model = EventCNN().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    fit_loader = DataLoader(
        TensorDataset(
            torch.from_numpy(fit_x),
            torch.from_numpy(fit_y),
            torch.from_numpy(fit_next),
            torch.from_numpy(fit_mask),
        ),
        batch_size=BATCH,
        shuffle=True,
        drop_last=len(fit_y) >= BATCH * 2,
    )
    mon_loader = DataLoader(
        TensorDataset(
            torch.from_numpy(mon_x),
            torch.from_numpy(mon_y),
            torch.from_numpy(mon_next),
            torch.from_numpy(mon_mask),
        ),
        batch_size=BATCH,
        shuffle=False,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=MAX_EPOCHS)
    best_loss = math.inf
    best_state = None
    waited = 0
    history = []
    for epoch in range(1, MAX_EPOCHS + 1):
        fit_event, fit_forecast = run_epoch(model, fit_loader, optimizer, pos_weight, device, True)
        mon_event, mon_forecast = run_epoch(model, mon_loader, optimizer, pos_weight, device, False)
        scheduler.step()
        history.append({
            "epoch": epoch,
            "fit_event_loss": round(fit_event, 4),
            "fit_forecast_loss": round(fit_forecast, 4),
            "monitor_event_loss": round(mon_event, 4),
            "monitor_forecast_loss": round(mon_forecast, 4),
        })
        print(
            f"epoch {epoch}  fit event {fit_event:.4f}  forecast {fit_forecast:.4f}  "
            f"monitor event {mon_event:.4f}",
            flush=True,
        )
        if mon_event < best_loss - 1e-4:
            best_loss = mon_event
            best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
            waited = 0
        else:
            waited += 1
            if waited >= PATIENCE:
                break
    if best_state is None:
        raise RuntimeError("Training produced no checkpoint.")
    model.load_state_dict(best_state)
    model.to(device)
    model.eval()
    return model, history, best_loss


def predict_proba(model, device, pack, rate, indices):
    indices = np.asarray(indices, dtype=np.int32)
    if len(indices) == 0:
        return np.zeros(0, dtype=np.float32)
    windows = build_windows(pack, rate, indices)
    pieces = []
    with torch.no_grad():
        for start in range(0, len(windows), 2048):
            batch = torch.from_numpy(windows[start:start + 2048]).to(device)
            _forecast, logits = model(batch)
            pieces.append(torch.sigmoid(logits).detach().cpu().numpy())
    return np.concatenate(pieces).astype(np.float32)


def score_split_articles(model, device, prepared, split, neighbors, lifts, rates, name):
    records = {}
    articles = [article for article, which in split.items() if which == name and article in prepared]
    started = time.time()
    for number, article in enumerate(articles, start=1):
        pack = prepared[article]
        indices = np.flatnonzero(pack["peak"])
        if article not in rates:
            rates[article] = neighbor_rate(article, neighbors, lifts)
        rate = rates[article]
        probabilities = predict_proba(model, device, pack, rate, indices)
        records[article] = {
            "index": indices.astype(np.int32),
            "prob": probabilities,
            "fold": pack["fold"][indices].astype(np.float32, copy=False),
            "views": pack["views"][indices].astype(np.float32, copy=False),
            "neighbor": rate[indices].astype(np.float32, copy=False) if len(indices) else np.zeros(0, np.float32),
        }
        if number % 500 == 0:
            print(f"scored {name} {number:,}/{len(articles):,}", flush=True)
    print(f"scored {name} {len(articles):,} articles in {time.time() - started:.0f}s", flush=True)
    return records


def candidate_rules():
    rules = []
    for fold in FOLD_GRID:
        for probability in PROB_GRID:
            for cap in CAP_GRID:
                rules.append({
                    "kind": "peak",
                    "probability": probability,
                    "fold": fold,
                    "cap": cap,
                })
    for high_fold in (3.0, 4.0, 6.0):
        for low_probability in (0.1, 0.2, 0.35):
            for probability in (0.45, 0.65):
                rules.append({
                    "kind": "peak_or_lift",
                    "probability": probability,
                    "fold": 1.5,
                    "high_fold": high_fold,
                    "low_probability": low_probability,
                    "cap": None,
                })
    for neighbor in (0.2, 0.4):
        for probability in (0.35, 0.55, 0.75):
            rules.append({
                "kind": "neighbor",
                "probability": probability,
                "fold": 1.5,
                "neighbor": neighbor,
                "high_probability": 0.85,
                "cap": None,
            })
    return rules


def chosen_indices(record, rule):
    probability = record["prob"]
    fold = record["fold"]
    neighbor = record["neighbor"]
    kind = rule["kind"]
    if kind == "peak":
        keep = (probability >= rule["probability"]) & (fold >= rule["fold"])
    elif kind == "peak_or_lift":
        keep = ((probability >= rule["probability"]) & (fold >= rule["fold"])) | (
            (fold >= rule["high_fold"]) & (probability >= rule["low_probability"])
        )
    elif kind == "neighbor":
        keep = (
            (probability >= rule["probability"])
            & (fold >= rule["fold"])
            & ((neighbor >= rule["neighbor"]) | (probability >= rule["high_probability"]))
        )
    else:
        raise KeyError(kind)
    chosen = np.flatnonzero(keep)
    cap = rule.get("cap")
    if cap and len(chosen) > cap:
        order = np.argsort(probability[chosen])[::-1][:cap]
        chosen = np.sort(chosen[order])
    return chosen


def spikes_from_records(records, rule):
    spikes = []
    for article, record in records.items():
        chosen = chosen_indices(record, rule)
        for position in chosen.tolist():
            day = cm.EPOCH + timedelta(days=int(record["index"][position]))
            iso = day.isoformat()
            fold = float(record["fold"][position])
            spikes.append({
                "article": article,
                "method": "event_cnn",
                "start_date": iso,
                "end_date": iso,
                "peak_date": iso,
                "peak_views": round(float(record["views"][position]), 2),
                "peak_fold": round(fold, 2),
                "score": round(float(record["prob"][position]), 4),
                "days": 1,
                "spike_type": "sudden",
                "baseline_kind": "event_cnn",
            })
    return spikes


def titles_for(split, indexed, name):
    return {
        article
        for article, which in split.items()
        if which == name and article in indexed
    }


def evaluate_rule(records, labels, titles, rule):
    spikes = spikes_from_records(records, rule)
    metrics = cm.score_split(spikes, labels, titles)
    return metrics


def rule_key(rule):
    cap = "all" if not rule.get("cap") else str(rule["cap"])
    if rule["kind"] == "peak":
        return f"peak_p{rule['probability']:.2f}_f{rule['fold']:.1f}_k{cap}"
    if rule["kind"] == "peak_or_lift":
        return (
            f"or_p{rule['probability']:.2f}_f{rule['fold']:.1f}"
            f"_hp{rule['low_probability']:.2f}_hf{rule['high_fold']:.1f}"
        )
    return (
        f"nbr_p{rule['probability']:.2f}_f{rule['fold']:.1f}"
        f"_n{rule['neighbor']:.2f}_hp{rule['high_probability']:.2f}"
    )


def sweep(records, labels, titles):
    ranked = []
    best = None
    for rule in candidate_rules():
        metrics = evaluate_rule(records, labels, titles, rule)
        row = {"rule": rule, "metrics": metrics}
        ranked.append(row)
        if metrics["max_spike_days"] > 14:
            continue
        if best is None or (metrics["f1"], metrics["precision"]) > (
            best["metrics"]["f1"], best["metrics"]["precision"]
        ):
            best = row
    if best is None:
        best = max(ranked, key=lambda item: item["metrics"]["f1"])
    ranked.sort(key=lambda item: item["metrics"]["f1"], reverse=True)
    print(
        f"validation winner {rule_key(best['rule'])}  "
        f"P {best['metrics']['precision']:.4f}  R {best['metrics']['recall']:.4f}  "
        f"F1 {best['metrics']['f1']:.4f}  spikes {best['metrics']['spikes']}",
        flush=True,
    )
    for row in ranked[:8]:
        metrics = row["metrics"]
        print(
            f"  {rule_key(row['rule'])}  F1 {metrics['f1']:.4f}  "
            f"P {metrics['precision']:.4f}  R {metrics['recall']:.4f}  "
            f"spikes {metrics['spikes']}",
            flush=True,
        )
    table = {
        rule_key(row["rule"]): {
            "precision": row["metrics"]["precision"],
            "recall": row["metrics"]["recall"],
            "f1": row["metrics"]["f1"],
            "spikes": row["metrics"]["spikes"],
            "max_spike_days": row["metrics"]["max_spike_days"],
        }
        for row in ranked
    }
    return best, table


def json_ready(value):
    return cm.json_ready(value)


def prepare_all(series):
    prepared = {}
    started = time.time()
    articles = list(series.items())
    for number, (article, views) in enumerate(articles, start=1):
        prepared[article] = prepare_article(views)
        if number % 2000 == 0:
            print(f"baselines {number:,}/{len(articles):,}", flush=True)
    print(f"baselines for {len(prepared):,} articles in {time.time() - started:.0f}s", flush=True)
    return prepared


def assert_event_count(labels, titles, expected, name):
    metrics = cm.score_split([], labels, titles)
    print(f"{name} labeled events {metrics['labeled_events']}", flush=True)
    if expected is not None and metrics["labeled_events"] != expected:
        raise SystemExit(
            f"{name} has {metrics['labeled_events']} labeled events, expected {expected}."
        )


def run(stage, limit=None):
    torch.manual_seed(7)
    np.random.seed(7)
    device = pick_device()
    print(f"device {device}", flush=True)
    series, split = cm.load_event_views(limit=limit)
    labels, indexed = cm.load_label_index()
    if limit:
        indexed = {article: days for article, days in indexed.items() if article in series or article in split}
    else:
        assert_event_count(labels, titles_for(split, indexed, "validation"), 4366, "validation")
        assert_event_count(labels, titles_for(split, indexed, "test"), 8677, "test")
    prepared = prepare_all(series)
    lifts = {article: pack["lift"] for article, pack in prepared.items()}
    neighbors = cm.build_neighbors(series.keys())
    rng = np.random.default_rng(7)
    fit_rows, monitor_rows, summary = collect_examples(prepared, split, indexed, rng)
    rates = {}
    print("building windows", flush=True)
    fit = stack_examples(fit_rows, prepared, neighbors, lifts, rates)
    monitor = stack_examples(monitor_rows, prepared, neighbors, lifts, rates)
    if len(fit[0]) != len(fit[1]) or len(monitor[0]) != len(monitor[1]):
        raise RuntimeError("Training windows and labels are different lengths.")
    print(f"fit windows {len(fit[1]):,}  monitor windows {len(monitor[1]):,}", flush=True)
    model, history, monitor_loss = train_model(fit, monitor, device)
    del fit, monitor
    val_records = score_split_articles(
        model, device, prepared, split, neighbors, lifts, rates, "validation"
    )
    winner, table = sweep(val_records, labels, titles_for(split, indexed, "validation"))
    rule = winner["rule"]
    payload = {
        "scope": (
            "Event-cohort pages. The event CNN is trained on train articles only. "
            "Its threshold is chosen on validation pages only."
        ),
        "architecture": (
            "Dilated temporal CNN. Channels are log views, missingness, seasonal residual, "
            "log fold, day-to-day jump, weekday, and co-mention rate. "
            "Heads: next-day log views, and the probability that today is an event peak."
        ),
        "device": str(device),
        "train": {**summary, "monitor_event_loss": round(float(monitor_loss), 4), "history": history},
        "chosen_on_validation": {**rule, "metrics": winner["metrics"]},
        "validation_event_pages": {"event_cnn": winner["metrics"]},
        "validation_sweep": table,
    }
    score_test = stage == "all" and not limit and winner["metrics"]["f1"] >= MIN_VAL_F1
    if stage == "all" and not limit and not score_test:
        print(
            f"validation F1 {winner['metrics']['f1']:.4f} is not clearly above 0.264. "
            "Test was not scored.",
            flush=True,
        )
    if score_test:
        test_records = score_split_articles(
            model, device, prepared, split, neighbors, lifts, rates, "test"
        )
        test_metrics = evaluate_rule(test_records, labels, titles_for(split, indexed, "test"), rule)
        payload["test_event_pages"] = {"event_cnn": test_metrics}
        spikes = spikes_from_records(test_records, rule)
        det.write_spikes(SPIKES_PATH, spikes)
        print(
            f"test  P {test_metrics['precision']:.4f}  R {test_metrics['recall']:.4f}  "
            f"F1 {test_metrics['f1']:.4f}  spikes {test_metrics['spikes']}  "
            f"max days {test_metrics['max_spike_days']}",
            flush=True,
        )
        print(f"wrote {SPIKES_PATH}", flush=True)
    if limit:
        print("debug run: official model files were not written", flush=True)
        return payload
    blob = {
        "state": {name: value.detach().cpu() for name, value in model.state_dict().items()},
        "channels": CHANNELS,
        "window": WINDOW,
        "rule": rule,
    }
    torch.save(blob, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(json_ready(payload), indent=2) + "\n", encoding="utf-8")
    print(f"wrote {MODEL_PATH}", flush=True)
    print(f"wrote {METRICS_PATH}", flush=True)
    return payload


def load_runtime():
    global _RUNTIME
    if _RUNTIME is not None:
        return _RUNTIME
    if not MODEL_PATH.is_file():
        raise RuntimeError("The event CNN has not been trained yet.")
    blob = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
    model = EventCNN(blob.get("channels", CHANNELS))
    model.load_state_dict(blob["state"])
    model.eval()
    device = pick_device()
    model.to(device)
    blob["model"] = model
    blob["device"] = device
    _RUNTIME = blob
    return _RUNTIME


def single_day_spikes(article, scored):
    spikes = []
    for row in scored:
        if not row.get("flagged"):
            continue
        iso = row["date"].isoformat()
        fold = row.get("fold")
        spikes.append({
            "article": article,
            "method": "event_cnn",
            "start_date": iso,
            "end_date": iso,
            "peak_date": iso,
            "peak_views": round(float(row["views"]), 2),
            "peak_fold": "" if fold is None or not math.isfinite(fold) else round(float(fold), 2),
            "score": round(float(row["score"]), 4),
            "days": 1,
            "spike_type": "sudden",
            "baseline_kind": row.get("baseline_kind") or "event_cnn",
        })
    return spikes


def score_points(points, neighbor_points, *, web=False):
    """Score one article for the website. Flags are single-day peaks."""
    if web:
        import web_models
        runtime = {"rule": json.loads((METRICS_PATH.parent / "debut_metrics.json").read_text())["cnn_rule"]}
    else:
        runtime = load_runtime()
    with _LOCK:
        pack = prepare_article(cm.points_to_dense(points))
        rate = np.zeros(cm.N_DAYS, dtype=np.float32)
        lifts = []
        for series in neighbor_points:
            other = prepare_article(cm.points_to_dense(series))
            lifts.append(other["lift"].astype(np.float32))
        if lifts:
            rate = np.mean(np.stack(lifts), axis=0).astype(np.float32)
        indices = np.flatnonzero(pack["observed"] & pack["enough"])
        probabilities = np.zeros(cm.N_DAYS, dtype=np.float32)
        if web:
            # Only local candidates enter chosen_indices. Keep warm-up scores absent.
            indices = np.flatnonzero(pack["peak"])
            if len(indices):
                windows = build_windows(pack, rate, indices)
                probabilities[indices] = web_models.batches(web_models.event_probability, windows)
        elif len(indices):
            probabilities[indices] = predict_proba(
                runtime["model"], runtime["device"], pack, rate, indices
            )
        rule = runtime["rule"]
        peak_idx = np.flatnonzero(pack["peak"])
        record = {
            "prob": probabilities[peak_idx],
            "fold": pack["fold"][peak_idx],
            "neighbor": rate[peak_idx],
        }
        flagged = set()
        debut = set(debut_indices(pack))
        if len(peak_idx):
            for position in chosen_indices(record, rule).tolist():
                flagged.add(int(peak_idx[position]))
        flagged.update(debut)
        seasonal = np.expm1(pack["level"])
        output = []
        for index, value in enumerate(pack["views"]):
            if not np.isfinite(value):
                continue
            level = seasonal[index]
            known = np.isfinite(level)
            output.append({
                "date": cm.EPOCH + timedelta(days=index),
                "views": float(value),
                "seasonal_median": None if not known else float(level),
                "baseline": None if not known else float(level),
                "residual": 0.0,
                "score": None if web and not pack["peak"][index] and index not in debut else float(probabilities[index]),
                "fold": None if not known else float(pack["fold"][index]),
                "flagged": index in flagged,
                "baseline_kind": "debut" if index in debut else ("event_cnn" if index in flagged else ""),
            })
        return output


def self_test():
    values = np.array([1, np.nan, 3, 4, 5, 6, 7, 8, 9, 10], dtype=np.float64)
    strict, loose = previous_medians(values)
    if np.isfinite(strict[4]) or abs(float(loose[5]) - 3.5) > 1e-5:
        raise SystemExit(f"median self-test failed: strict {strict[4]} loose {loose[5]}")
    views = np.full(cm.N_DAYS, np.nan, dtype=np.float32)
    views[:200] = 10
    views[100] = 400
    pack = prepare_article(views)
    if not pack["peak"][100] or pack["peak"][99] or pack["fold"][100] < 10:
        raise SystemExit("planted spike was not the only peak")
    if abs(float(pack["level"][100]) - math.log1p(10)) > 0.05:
        raise SystemExit(f"seasonal level {pack['level'][100]}")
    windows = build_windows(pack, None, np.array([100], dtype=np.int32))
    if windows.shape != (1, CHANNELS, WINDOW) or windows[0, 1, -1] != 0:
        raise SystemExit(f"window shape {windows.shape}")
    if float(windows[0, 2, -1]) < 2 or float(windows[0, 4, -1]) < 2:
        raise SystemExit(f"window channels residual {windows[0, 2, -1]} jump {windows[0, 4, -1]}")
    model = EventCNN()
    batch = torch.from_numpy(windows)
    forecast, event = model(batch)
    if forecast.shape != (1,) or event.shape != (1,):
        raise SystemExit("forward shape mismatch")
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([2.0]))
    optimizer.zero_grad()
    loss = criterion(event, torch.tensor([1.0])) + 0.3 * nn.functional.smooth_l1_loss(
        forecast, torch.tensor([0.5])
    )
    loss.backward()
    optimizer.step()
    print("self-test passed", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("validate", "all"), default="all")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    run(args.stage, limit=args.limit or None)


if __name__ == "__main__":
    main()
