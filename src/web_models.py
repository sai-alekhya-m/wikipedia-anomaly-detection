"""Small-batch NumPy inference with the same trained convolution weights as PyTorch."""
import functools
import gzip
import json
import os
import threading
from datetime import date
from tempfile import NamedTemporaryFile

import numpy as np
import archive

RESULTS = archive.ROOT / "results"
BASELINES = RESULTS / "baseline_peaks.jsonl.gz"
INDEX_LOCK = threading.Lock()


@functools.lru_cache(maxsize=2)
def weights(name):
    with np.load(RESULTS / (name + ".npz"), allow_pickle=False) as data:
        return dict(data)


def conv(x, w, name, dilation=1):
    kernel = w[name + ".weight"]
    width = kernel.shape[-1]
    pad = dilation * (width // 2)
    # Flatten channels and kernel offsets into a single matrix product.
    padded = np.pad(x, ((0,0), (0,0), (pad,pad)))
    patches = np.lib.stride_tricks.sliding_window_view(padded, 2*pad+1, axis=2)[..., ::dilation]
    patches = patches.transpose(0,2,1,3).reshape(-1, kernel.shape[1]*width)
    result = patches @ kernel.reshape(len(kernel), -1).T + w[name + ".bias"]
    return result.reshape(len(x), x.shape[2], -1).transpose(0,2,1)


def block(x, w, name, dilation):
    h = conv(x, w, name+".0", dilation)
    groups = h.reshape(len(x), 8, -1)
    centered = groups - groups.mean(axis=2, keepdims=True)
    normalized = centered / np.sqrt((centered**2).mean(axis=2, keepdims=True) + 1e-5)
    out = normalized.reshape(h.shape)*w[name+".1.weight"][:,None] + w[name+".1.bias"][:,None]
    return np.maximum(out, 0)


def event_probability(x):
    w = weights("event_cnn")
    h = block(x, w, "stem", 1)
    h += block(h, w, "mid", 2)
    h += block(h, w, "wide", 4)
    pooled = np.concatenate([h.mean(axis=2), h.max(axis=2), h[:,:,-1]], axis=1)
    hidden = np.maximum(pooled @ w["event.0.weight"].T + w["event.0.bias"], 0)
    logits = hidden @ w["event.3.weight"].T + w["event.3.bias"]
    return 1 / (1 + np.exp(-logits[:,0]))


def forecast(x):
    w = weights("neural")
    h = np.maximum(conv(x,w,"network.0"), 0)
    h = np.maximum(conv(h,w,"network.2"), 0)
    return (h.mean(axis=2) @ w["network.7.weight"].T + w["network.7.bias"])[:,0]


def batches(fn, x):
    return np.concatenate([fn(x[i:i+32]) for i in range(0, len(x), 32)])


def neural_scores(points):
    import neural_run as nr
    threshold = json.loads((RESULTS / "neural_train.json").read_text())["chosen_threshold"]
    pack = nr.dense_pack([day.toordinal() for day,v,ok in points if ok], [v for day,v,ok in points if ok])
    if pack is None:
        return [], threshold
    scored = nr.score_pack(None, pack, None)
    rows = []
    for i, expected in enumerate(np.expm1(scored["predicted"])):
        views = float(scored["views"][i])
        score = float(scored["score"][i])
        rows.append(dict(date=date.fromordinal(int(scored["start"] + scored["index"][i])),
                         views=views, score=score, baseline=float(expected),
                         fold=views/float(expected) if expected > 1e-9 else None,
                         flagged=bool(score >= threshold and scored["residual"][i] > 0 and views >= 1.5*expected)))
    return rows, threshold


def index_baselines():
    """Build once at deploy time. Each lookup reads only one article and detector."""
    archive.CACHE.mkdir(exist_ok=True)
    path = archive.CACHE / "baselines.jsonl"
    index = path.with_suffix(".idx")
    if index.exists() and path.exists() and index.stat().st_mtime_ns >= BASELINES.stat().st_mtime_ns:
        return path, json.loads(index.read_text())
    offsets = {}
    with gzip.open(BASELINES, "rb") as src, NamedTemporaryFile(dir=archive.CACHE, delete=False) as dst:
        for line in src:
            key, rows = line.split(b"\t",1)
            article, method = json.loads(key)
            offsets.setdefault(article, {})[method] = dst.tell()
            dst.write(rows)
    os.replace(dst.name, path)
    index.write_text(json.dumps(offsets))
    return path, offsets


@functools.lru_cache(maxsize=1)
def baseline_index():
    with INDEX_LOCK:
        return index_baselines()


def baseline_spikes(article, method):
    path, offsets = baseline_index()
    position = offsets.get(article, {}).get(method)
    if position is None:
        return []
    with path.open("rb") as stream:
        stream.seek(position)
        rows = json.loads(stream.readline())
    return sorted([dict(article=article, method=method, start_date=start, end_date=end,
                        peak_date=day, peak_views=float(views), peak_fold=float(fold) if fold else "",
                        score=float(score), days=int(days), spike_type=kind, baseline_kind=base)
                   for start,end,day,views,fold,score,days,kind,base in rows], key=lambda r:r["peak_date"])
