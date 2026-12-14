#!/usr/bin/env python3
"""Train the next-day pageview network and score the frozen test split.

Validation is hash % 10 == 1, which is disjoint from test (hash % 5 == 0).
The flagging threshold is chosen on validation event labels only. Test
articles are scored once after that threshold is frozen.

Windows are built with numpy and the network runs on the GPU when CUDA is
available. The model, loss, batch size, and split rules are unchanged.
"""

from __future__ import annotations

import json
import os
from collections import defaultdict
from datetime import date
from pathlib import Path

import numpy as np
try:
    import pandas as pd
    import torch
    from torch.utils.data import DataLoader, TensorDataset
    from neural_detector import PageViewCNN
except ImportError:
    pass  # Web inference only needs NumPy.

import evaluate as ev
from detector import THRESHOLDS, choose_threshold, merge_spikes, robust_z, write_spikes

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAGEVIEWS = os.path.join(ROOT, "data", "processed", "pageviews_v2.csv.gz")
SPLIT = os.path.join(ROOT, "data", "processed", "article_split.csv")
ARTICLES = os.path.join(ROOT, "data", "raw", "articles_v2.csv")
LABELS = os.path.join(ROOT, "data", "processed", "event_page_labels.csv")
MODEL_PATH = os.path.join(ROOT, "results", "neural.pt")
TRAIN_JSON = os.path.join(ROOT, "results", "neural_train.json")
SPIKES = os.path.join(ROOT, "data", "processed", "neural_spikes.csv")
METRICS = os.path.join(ROOT, "results", "neural_metrics.json")
WINDOWS_PER_ARTICLE = 24
MAX_EPOCHS = 20
PATIENCE = 3
UNIX_ORDINAL = date(1970, 1, 1).toordinal()
OFFSETS = np.arange(56, dtype=np.int32)


def load_table(path):
    return pd.read_csv(path, keep_default_na=False)


def load_arrays(titles):
    """Read the gzip in chunks and keep one ordinal/views array per article."""
    wanted = set(titles)
    ords_b = defaultdict(list)
    views_b = defaultdict(list)
    seen = 0
    for chunk in pd.read_csv(
        PAGEVIEWS,
        compression="gzip",
        usecols=["article", "date", "views"],
        chunksize=1_000_000,
    ):
        sub = chunk[chunk["article"].isin(wanted)]
        seen += len(chunk)
        if sub.empty:
            continue
        parsed = pd.to_datetime(sub["date"], format="%Y-%m-%d", errors="coerce")
        good = parsed.notna().to_numpy()
        ords = parsed.values.astype("datetime64[D]").astype(np.int64) + UNIX_ORDINAL
        articles = sub["article"].to_numpy()[good]
        ords = ords[good].astype(np.int32, copy=False)
        views = sub["views"].to_numpy(dtype=np.float32, copy=False)[good]
        if len(articles) == 0:
            continue
        change = np.flatnonzero(articles[1:] != articles[:-1]) + 1
        starts = np.concatenate((np.array([0]), change))
        ends = np.concatenate((change, np.array([len(articles)])))
        for start, end in zip(starts, ends):
            article = articles[start]
            ords_b[article].append(ords[start:end])
            views_b[article].append(views[start:end])
        print(f"read {seen} rows", flush=True)
    series = {}
    for article, parts in ords_b.items():
        series[article] = (np.concatenate(parts), np.concatenate(views_b[article]))
    return series


def fill_arrays(ords, raw_views):
    """Same three-day fill as detector.fill_short_gaps, on day ordinals."""
    order = np.argsort(ords, kind="mergesort")
    ords = np.asarray(ords, dtype=np.int32)[order]
    raw_views = np.asarray(raw_views, dtype=np.float64)[order]
    if len(ords) > 1:
        keep = np.empty(len(ords), dtype=bool)
        keep[:-1] = ords[:-1] != ords[1:]
        keep[-1] = True
        ords = ords[keep]
        raw_views = raw_views[keep]
    filled_ord = []
    filled_views = []
    filled_obs = []
    last = len(ords) - 1
    for index in range(len(ords)):
        filled_ord.append(int(ords[index]))
        filled_views.append(float(raw_views[index]))
        filled_obs.append(True)
        if index == last:
            break
        gap = int(ords[index + 1] - ords[index]) - 1
        if 1 <= gap <= 3:
            left = float(raw_views[index])
            right = float(raw_views[index + 1])
            for step in range(1, gap + 1):
                weight = step / (gap + 1)
                filled_ord.append(int(ords[index]) + step)
                filled_views.append(left + (right - left) * weight)
                filled_obs.append(False)
    return (
        np.asarray(filled_ord, dtype=np.int32),
        np.asarray(filled_views, dtype=np.float32),
        np.asarray(filled_obs, dtype=bool),
    )


def dense_pack(ords, raw_views):
    filled_ord, filled_views, filled_obs = fill_arrays(ords, raw_views)
    if len(filled_ord) == 0:
        return None
    start = int(filled_ord[0])
    length = int(filled_ord[-1]) - start + 1
    logv = np.full(length, np.nan, dtype=np.float32)
    views = np.full(length, np.nan, dtype=np.float32)
    observed = np.zeros(length, dtype=bool)
    slot = filled_ord - start
    logv[slot] = np.log1p(filled_views)
    views[slot] = filled_views
    observed[slot] = filled_obs
    present = np.isfinite(logv)
    cumulative = np.zeros(length + 1, dtype=np.int32)
    cumulative[1:] = np.cumsum(present)
    valid_mask = np.zeros(length, dtype=bool)
    if length > 56:
        # Sum of the 56 days before each target. Short series have no such day.
        prior = cumulative[56:length] - cumulative[:length - 56]
        valid_mask[56:] = observed[56:] & (prior == 56)
    valid = np.flatnonzero(valid_mask)
    if len(valid) == 0:
        return None
    return start, logv, views, valid


def spread(indices):
    if len(indices) <= WINDOWS_PER_ARTICLE:
        return indices
    step = len(indices) / WINDOWS_PER_ARTICLE
    picked = [indices[min(len(indices) - 1, int(index * step))] for index in range(WINDOWS_PER_ARTICLE)]
    return np.asarray(picked, dtype=np.int32)


def make_windows(start, logv, targets):
    inputs = targets[:, None] - 56 + OFFSETS
    logs = logv[inputs]
    weekdays = (start + inputs - 1) % 7
    features = np.zeros((len(targets), 8, 56), dtype=np.float32)
    features[:, 0, :] = logs
    features[np.arange(len(targets))[:, None], weekdays + 1, OFFSETS] = 1.0
    return features, logv[targets].astype(np.float32, copy=False)


def collect_windows(series, articles):
    features = []
    targets = []
    kept = 0
    for index, article in enumerate(articles, start=1):
        arrays = series.get(article)
        if arrays is None:
            continue
        pack = dense_pack(*arrays)
        if pack is None:
            continue
        start, logv, _views, valid = pack
        window, target = make_windows(start, logv, spread(valid))
        features.append(window)
        targets.append(target)
        kept += 1
        if index % 2000 == 0:
            print(f"windows {index}/{len(articles)}", flush=True)
    if not features:
        raise SystemExit("No training windows.")
    return np.concatenate(features), np.concatenate(targets), kept


def train(train_x, train_y, val_x, val_y, device):
    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(train_x), torch.from_numpy(train_y)),
        batch_size=256,
        shuffle=True,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        TensorDataset(torch.from_numpy(val_x), torch.from_numpy(val_y)),
        batch_size=1024,
        pin_memory=device.type == "cuda",
    )
    model = PageViewCNN().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    loss_fn = torch.nn.SmoothL1Loss()
    best = float("inf")
    best_epoch = 0
    idle = 0
    kept = 1
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        total = 0.0
        for features, target in train_loader:
            features = features.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            optimizer.zero_grad()
            loss = loss_fn(model(features), target)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(target)
        model.eval()
        val_total = 0.0
        with torch.no_grad():
            for features, target in val_loader:
                features = features.to(device, non_blocking=True)
                target = target.to(device, non_blocking=True)
                val_total += loss_fn(model(features), target).item() * len(target)
        val_loss = val_total / len(val_y)
        print(f"epoch {epoch} train {total / len(train_y):.4f} val {val_loss:.4f}", flush=True)
        if val_loss < best - 1e-4:
            best = val_loss
            best_epoch = epoch
            idle = 0
            kept = epoch
            torch.save(model.state_dict(), MODEL_PATH)
        else:
            idle += 1
            if idle >= PATIENCE:
                break
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device, weights_only=True))
    model.eval()
    return model, {
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "epoch_kept": kept,
        "best_validation_loss": round(best, 6),
        "best_epoch": best_epoch,
        "article_list": "data/raw/articles_v2.csv",
        "split_path": "data/processed/article_split.csv",
        "pageviews": "data/processed/pageviews_v2.csv.gz",
        "windows_per_article": WINDOWS_PER_ARTICLE,
        "validation_rule": "hash % 10 == 1, disjoint from test hash % 5 == 0",
    }


def predict(model, features, device):
    outputs = []
    holder = torch.from_numpy(features)
    with torch.no_grad():
        for start in range(0, len(holder), 4096):
            batch = holder[start:start + 4096].to(device, non_blocking=True)
            outputs.append(model(batch).detach().float().cpu())
    if not outputs:
        return np.zeros(0, dtype=np.float32)
    return torch.cat(outputs).numpy().astype(np.float32, copy=False)


def score_pack(model, pack, device):
    start, logv, views, valid = pack
    features, actual = make_windows(start, logv, valid)
    if model is None:
        import web_models
        predicted = web_models.batches(web_models.forecast, features)
    else:
        predicted = predict(model, features, device)
    residual = actual - predicted
    scores = np.zeros(len(residual), dtype=np.float32)
    for index in range(1, len(residual)):
        recent = residual[max(0, index - 56):index]
        center = float(np.median(recent))
        mad = float(np.median(np.abs(recent - center)))
        scores[index] = robust_z(float(residual[index] - center), mad, 0.1)
    return {
        "start": start,
        "index": valid,
        "views": views[valid],
        "residual": residual,
        "score": scores,
        "predicted": predicted,
    }


def spikes_from(article, scored, threshold):
    expected = np.expm1(scored["predicted"])
    lift = scored["views"] >= 1.5 * expected
    mask = (scored["score"] >= threshold) & (scored["residual"] > 0) & lift
    rows = []
    for index in np.flatnonzero(mask):
        expected_views = float(expected[index])
        views = float(scored["views"][index])
        rows.append({
            "date": date.fromordinal(int(scored["start"] + scored["index"][index])),
            "views": views,
            "score": float(scored["score"][index]),
            "residual": float(scored["residual"][index]),
            "fold": views / expected_views if expected_views > 1e-9 else np.inf,
            "flagged": True,
            "baseline_kind": "neural",
        })
    return merge_spikes(article, rows, method="neural")


def score_articles(model, series, articles, device, label):
    scored = {}
    ordered = sorted(articles)
    for index, article in enumerate(ordered, start=1):
        arrays = series.get(article)
        if arrays is None:
            continue
        pack = dense_pack(*arrays)
        if pack is None:
            continue
        scored[article] = score_pack(model, pack, device)
        if index % 400 == 0 or index == len(ordered):
            print(f"{label} {index}/{len(ordered)}", flush=True)
    return scored


def event_metrics(spikes, labels, titles):
    events = {article: days for article, days in labels["specific"].items() if article in titles}
    return ev.score_method([row for row in spikes if row["article"] in titles], events, window=2)


def main():
    torch.set_num_threads(os.cpu_count() or 8)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    print("device", device, flush=True)
    check = int(np.datetime64("2024-01-01", "D").astype(np.int64)) + UNIX_ORDINAL
    if check != date(2024, 1, 1).toordinal() or (check - 1) % 7 != date(2024, 1, 1).weekday():
        raise SystemExit("Day ordinal conversion does not match the calendar.")
    split_rows = load_table(SPLIT)
    article_rows = load_table(ARTICLES)
    split = dict(zip(split_rows["article"], split_rows["split"]))
    event = set(article_rows.loc[article_rows["cohort"] == "event", "article"])
    train_articles = [article for article, name in split.items() if name == "train"]
    val_articles = [article for article, name in split.items() if name == "validation"]
    test_articles = {article for article, name in split.items() if name == "test"}
    if set(val_articles) & test_articles:
        raise SystemExit("Validation overlaps test.")
    labels = ev.prepare_labels(LABELS, ARTICLES)
    val_events = [article for article in val_articles if article in event]
    test_events = {article for article in test_articles if article in event}
    needed = set(train_articles) | set(val_articles) | test_events
    print(f"loading {len(needed)} articles", flush=True)
    series = load_arrays(needed)
    print(f"loaded {len(series)} articles", flush=True)
    train_x, train_y, train_kept = collect_windows(series, train_articles)
    val_x, val_y, val_kept = collect_windows(series, val_articles)
    print(f"train windows {len(train_y)} from {train_kept} articles; val windows {len(val_y)}", flush=True)
    model, report = train(train_x, train_y, val_x, val_y, device)
    del train_x, train_y, val_x, val_y
    val_scored = score_articles(model, series, val_events, device, "val")
    if set(val_scored) & test_events:
        raise SystemExit("Validation threshold sweep saw a test article.")
    ranked = []
    by_threshold = {}
    for threshold in THRESHOLDS:
        spikes = []
        for article, scored in val_scored.items():
            spikes.extend(spikes_from(article, scored, threshold))
        metrics = event_metrics(spikes, labels, set(val_events))
        by_threshold[f"{threshold:.1f}"] = metrics
        ranked.append((threshold, metrics))
        print(f"val threshold {threshold:.1f} F1 {metrics['f1']:.4f}", flush=True)
    chosen = choose_threshold(ranked)
    report["chosen_threshold"] = chosen
    report["threshold_fit_on"] = "validation event articles only"
    report["threshold_sweep"] = by_threshold
    with open(TRAIN_JSON, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
        handle.write("\n")
    test_scored = score_articles(model, series, test_events, device, "test")
    test_spikes = []
    for article, scored in test_scored.items():
        test_spikes.extend(spikes_from(article, scored, chosen))
    write_spikes(Path(SPIKES), test_spikes)
    seasonal = []
    seasonal_path = os.path.join(ROOT, "data", "processed", "spikes_v2.csv")
    if os.path.isfile(seasonal_path):
        seasonal = [
            row for row in ev.read_csv(Path(seasonal_path))
            if row["method"] == "seasonal_median" and row["article"] in test_events
        ]
    metrics = {
        "label_meaning": "Event labels are portal associations, not verified anomaly ground truth.",
        "threshold_fit_excludes_test": True,
        "neural": event_metrics(test_spikes, labels, test_events),
        "seasonal_median": event_metrics(seasonal, labels, test_events) if seasonal else {},
    }
    with open(METRICS, "w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)
        handle.write("\n")
    print(json.dumps({"threshold": chosen, "neural_f1": metrics["neural"]["f1"], "device": report["device"]}, indent=2))


if __name__ == "__main__":
    main()
