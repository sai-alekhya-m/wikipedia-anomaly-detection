#!/usr/bin/env python3
"""Explain one spike with OpenAI, using only the sentences we already retrieved.

The detector still decides which days are spikes. This module reads those days
and the Current Events sentences around them, then asks the model to keep the
sentence that is actually about the page. It also names co-mentioned pages
that jumped on the same day.

The website uses evidence.py with this module’s chat client. `--score` ranks
the same candidate sentences as the linear explanation ranker and writes a
top-1 on spikes that have a portal label. `--warm` fills the cache for the
pinned pages through the running site.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import ssl
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CACHE_PATH = ROOT / "results" / "llm_explanation_cache.json"
METRICS_PATH = ROOT / "results" / "llm_explanation_metrics.json"
PORTAL = ROOT / "data" / "processed" / "current_events.csv"
ENV_PATH = ROOT / ".env"
MODEL = "gpt-4o-mini"
CAFILE = "/etc/ssl/cert.pem"

_LOCK = threading.Lock()
_CACHE = None
_DIRTY = 0
_PORTAL = None

SYSTEM = (
    "You explain one Wikipedia page-view spike for a class project. "
    "Use only the numbered sentences and the neighbor list. "
    "Do not name a cause from outside knowledge. "
    "You may cite the view counts you are given, and no other counts. "
    "If no sentence is about this page, set confidence to none and sentence_index to null. "
    "Choose a sentence only when it is about this page or the event that sent readers to it. "
    "Return JSON with keys confidence, reason, sentence_index, ranked_indices, cluster. "
    "confidence is high, low, or none. "
    "reason is one or two sentences. "
    "sentence_index is the trusted sentence number, or null. "
    "ranked_indices lists up to three sentence numbers, best first, and is empty when confidence is none. "
    "cluster is one sentence about the shared story when neighbor pages also jumped, otherwise an empty string."
)


class MissingKey(RuntimeError):
    pass


def api_key():
    value = os.environ.get("OPENAI_API_KEY", "").strip()
    if value:
        return value
    if ENV_PATH.is_file():
        for line in ENV_PATH.read_text(encoding="utf-8").splitlines():
            text = line.strip()
            if not text or text.startswith("#") or "=" not in text:
                continue
            name, raw = text.split("=", 1)
            if name.strip() == "OPENAI_API_KEY":
                key = raw.strip().strip('"').strip("'")
                if key:
                    return key
    raise MissingKey("OPENAI_API_KEY is not set in .env")


def parse_day(value):
    return datetime.strptime(str(value)[:10], "%Y-%m-%d").date()


def load_portal():
    global _PORTAL
    if _PORTAL is None:
        grouped = {}
        with PORTAL.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                grouped.setdefault(row["date"][:10], []).append(row["text"])
        _PORTAL = grouped
    return _PORTAL


def cache():
    global _CACHE
    if _CACHE is None:
        if CACHE_PATH.is_file():
            _CACHE = json.loads(CACHE_PATH.read_text(encoding="utf-8"))
        else:
            _CACHE = {}
    return _CACHE


def flush_cache():
    global _DIRTY
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    temporary = CACHE_PATH.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(cache()), encoding="utf-8")
    temporary.replace(CACHE_PATH)
    _DIRTY = 0


def remember(key, value):
    global _DIRTY
    with _LOCK:
        cache()[key] = value
        _DIRTY += 1
        if _DIRTY >= 8:
            flush_cache()


def lookup(key):
    with _LOCK:
        return cache().get(key)


def tokens(text):
    return {piece.lower() for piece in text.replace("-", " ").split() if len(piece) > 2}


def overlap(article, text):
    left = tokens(article)
    right = tokens(text or "")
    if not left or not right:
        return 0
    return len(left & right)


def live_candidates(article, peak_date, linked):
    """Page labels first, then other portal sentences from the same few days."""
    peak = parse_day(peak_date)
    chosen = []
    seen = set()

    def add(day, text, forced=False):
        cleaned = " ".join((text or "").split())
        if not cleaned:
            return
        stamp = day if isinstance(day, str) else day.isoformat()
        key = (stamp, cleaned)
        if key in seen:
            return
        seen.add(key)
        chosen.append({"date": stamp, "text": cleaned[:500], "forced": forced})

    for event in linked or []:
        if abs((parse_day(event["date"]) - peak).days) <= 2:
            add(event["date"], event.get("text"), forced=True)
    portal = load_portal()
    pool = []
    for offset in range(-2, 3):
        day = peak + timedelta(days=offset)
        for text in portal.get(day.isoformat(), []):
            pool.append((day, text))
    pool.sort(key=lambda item: (-overlap(article, item[1]), abs((item[0] - peak).days)))
    for day, text in pool:
        add(day, text)
        if len(chosen) >= 16:
            break
    forced = [row for row in chosen if row["forced"]]
    rest = [row for row in chosen if not row["forced"]]
    kept = forced + rest
    return [{"date": row["date"], "text": row["text"]} for row in kept[:16]]


def prompt_for(article, spike, candidates, jumps):
    lines = [
        f"Article: {article}",
        f"Peak date: {spike.get('peak_date', '')}",
        f"Peak views: {spike.get('peak_views', '')}",
        f"Fold versus the seasonal level: {spike.get('peak_fold', '')}",
        f"Detector score: {spike.get('score', '')}",
        "",
        "Sentences:",
    ]
    if not candidates:
        lines.append("(none)")
    for number, row in enumerate(candidates, start=1):
        lines.append(f"{number}. [{row['date']}] {row['text']}")
    lines.append("")
    if jumps:
        lines.append("Other study pages at least 2× their usual level that day:")
        for item in jumps:
            lines.append(f"- {item['article']} ({item['fold']}×)")
    else:
        lines.append("No co-mentioned study page was at least 2× its usual level that day.")
    return "\n".join(lines)


def chat(user_text, *, system=SYSTEM, attempts=4, timeout=45):
    key = api_key()
    body = json.dumps({
        "model": MODEL,
        "temperature": 0,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user_text},
        ],
    }).encode("utf-8")
    context = ssl.create_default_context(cafile=CAFILE) if Path(CAFILE).is_file() else ssl.create_default_context()
    delay = 1.5
    last_status = None
    for _attempt in range(attempts):
        request = urllib.request.Request(
            "https://api.openai.com/v1/chat/completions",
            data=body,
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, context=context, timeout=timeout) as response:
                payload = json.loads(response.read().decode("utf-8"))
            return payload["choices"][0]["message"]["content"]
        except urllib.error.HTTPError as exc:
            last_status = exc.code
            if exc.code not in (429, 500, 502, 503):
                raise RuntimeError(f"OpenAI request failed ({exc.code}).") from None
            if _attempt + 1 < attempts:
                time.sleep(delay)
                delay *= 2
        except (urllib.error.URLError, TimeoutError):
            if _attempt + 1 < attempts:
                time.sleep(delay)
                delay *= 2
    raise RuntimeError(f"OpenAI request failed ({last_status or 'network'}).")


def coerce_index(value, count):
    if value is None or value == "":
        return None
    try:
        number = int(value)
    except (TypeError, ValueError):
        return None
    if 1 <= number <= count:
        return number
    return None


def interpret(raw, candidates, jumps):
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        parsed = {}
    confidence = str(parsed.get("confidence") or "none").lower()
    if confidence not in ("high", "low", "none"):
        confidence = "none"
    reason = " ".join(str(parsed.get("reason") or "").split())[:600]
    if not reason:
        reason = "No Current Events sentence in this window is about the page."
        confidence = "none"
    count = len(candidates)
    sentence_index = coerce_index(parsed.get("sentence_index"), count)
    ranked = []
    for item in parsed.get("ranked_indices") or []:
        number = coerce_index(item, count)
        if number and number not in ranked:
            ranked.append(number)
        if len(ranked) == 3:
            break
    cluster = " ".join(str(parsed.get("cluster") or "").split())[:400]
    if not jumps:
        cluster = ""
    if confidence == "none" or sentence_index is None:
        confidence = "none"
        sentence_index = None
        ranked = []
        if "no current events" not in reason.lower() and "not about" not in reason.lower() and "none" not in reason.lower():
            reason = "No Current Events sentence in this window is about the page. " + reason
            reason = reason[:600]
    elif sentence_index not in ranked:
        ranked.insert(0, sentence_index)
        ranked = ranked[:3]
    sentence = None if sentence_index is None else candidates[sentence_index - 1]
    return {
        "confidence": confidence,
        "reason": reason,
        "sentence": None if sentence is None else {"date": sentence["date"], "text": sentence["text"]},
        "ranked": [candidates[number - 1] for number in ranked],
        "cluster": cluster,
    }


def explain_candidates(article, method, spike, candidates, jumps, cache_key):
    saved = lookup(cache_key)
    if saved is not None:
        saved = dict(saved)
        saved["cached"] = True
        return saved
    if not candidates:
        result = {
            "confidence": "none",
            "reason": "No Current Events sentence falls within two days of this spike.",
            "sentence": None,
            "ranked": [],
            "cluster": "",
            "cached": False,
        }
        remember(cache_key, {key: value for key, value in result.items() if key != "cached"})
        return result
    raw = chat(prompt_for(article, spike, candidates, jumps))
    result = interpret(raw, candidates, jumps)
    remember(cache_key, result)
    result = dict(result)
    result["cached"] = False
    return result


def explain_spike(article, method, spike, linked, jumps):
    candidates = live_candidates(article, spike.get("peak_date"), linked)[:13]
    seen = {(row["date"], row["text"]) for row in candidates}
    for row in load_saved_ranker(article, spike.get("peak_date")):
        key = (row["date"], row["text"])
        if key not in seen:
            candidates.append(row)
            seen.add(key)
    key = f"live|{article}|{method}|{spike.get('peak_date')}"
    return explain_candidates(article, method, spike, candidates[:16], jumps, key)


def load_saved_ranker(article, peak_date):
    path = ROOT / "results" / "explanations.csv"
    if not path.is_file() or not peak_date:
        return []
    rows = []
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["article"] == article and row["peak_date"] == peak_date and row.get("event_text"):
                rows.append({"date": row["event_date"], "text": row["event_text"][:500]})
    return rows


def score_ranker():
    """Same date-window top-1 as the linear ranker, plus an exact-sentence top-1."""
    import explain_spikes as baseline

    spikes = list(csv.DictReader(baseline.SPIKES.open(newline="", encoding="utf-8")))
    events = baseline.load_events()
    labels = baseline.load_labels()
    texts = {}
    with baseline.LABELS.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["use_in_main_score"] != "1":
                continue
            texts.setdefault(row["article"], []).append((baseline.parse_day(row["date"]), row["text"]))
    date_hits = 0
    text_hits = 0
    scored = 0
    pending = []
    for spike in spikes:
        options = [{"date": day.isoformat(), "text": text[:500]} for day, text in baseline.candidates(spike, events)]
        marked = [baseline.matched(spike["article"], baseline.parse_day(row["date"]), labels) for row in options]
        if not any(marked):
            continue
        scored += 1
        pending.append((spike, options, marked))
    print(f"labeled spikes {scored:,}", flush=True)
    done = 0

    def one(item):
        spike, options, _marked = item
        key = f"rank|{spike['article']}|{spike['peak_date']}"
        return explain_candidates(spike["article"], "rank", spike, options, [], key)

    from concurrent.futures import ThreadPoolExecutor

    results = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        for result, item in zip(pool.map(one, pending), pending):
            results.append((result, item))
            done += 1
            if done % 50 == 0:
                print(f"ranked {done:,}/{scored:,}", flush=True)
    for result, (spike, _options, _marked) in results:
        sentence = result.get("sentence") or {}
        chosen_day = sentence.get("date")
        chosen_text = sentence.get("text") or ""
        if chosen_day and baseline.matched(spike["article"], baseline.parse_day(chosen_day), labels):
            date_hits += 1
        peak = baseline.parse_day(spike["peak_date"])
        correct = {
            text
            for day, text in texts.get(spike["article"], [])
            if abs((day - peak).days) <= 2
        }
        if chosen_text and any(chosen_text == text or chosen_text == text[:500] for text in correct):
            text_hits += 1
    with _LOCK:
        flush_cache()
    report = {
        "model": MODEL,
        "labeled_spikes": scored,
        "explanation_top1": round(date_hits / scored, 4) if scored else None,
        "explanation_top1_exact_sentence": round(text_hits / scored, 4) if scored else None,
        "definition": (
            "explanation_top1 matches the linear ranker: the chosen sentence's date "
            "is within two days of a portal label. explanation_top1_exact_sentence "
            "requires the chosen text to be that label."
        ),
    }
    METRICS_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


def warm(base):
    overview = json.load(urllib.request.urlopen(base + "/api/overview", timeout=30))
    pins = overview.get("pins") or []
    method = overview["available"][0]
    print(f"pins {len(pins)}", flush=True)
    for article in pins:
        query = urllib.parse.urlencode({"article": article, "method": method})
        detected = json.load(urllib.request.urlopen(f"{base}/api/detect?{query}", timeout=120))
        spikes = detected.get("spikes") or []
        by_score = sorted(spikes, key=lambda row: float(row.get("score") or 0), reverse=True)[:8]
        by_views = sorted(spikes, key=lambda row: float(row.get("peak_views") or 0), reverse=True)[:1]
        spikes = []
        seen = set()
        for spike in by_views + by_score:
            key = spike.get("peak_date")
            if key in seen:
                continue
            seen.add(key)
            spikes.append(spike)
        print(f"{article}: {len(spikes)} spikes", flush=True)
        for spike in spikes:
            body = json.dumps({
                "article": article,
                "method": method,
                "peak_date": spike.get("peak_date"),
                "question": "What might explain the spike?",
            }).encode()
            request = urllib.request.Request(
                base + "/api/insight", data=body, headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(request, timeout=90) as response:
                payload = json.load(response)
            print(f"  {spike['peak_date']} {payload['status']} cached={payload.get('cached')}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--score", action="store_true")
    parser.add_argument("--warm", action="store_true")
    parser.add_argument("--base", default="http://127.0.0.1:8765")
    args = parser.parse_args()
    if args.score:
        score_ranker()
        return
    if args.warm:
        warm(args.base)
        return
    raise SystemExit("Pass --score or --warm.")


if __name__ == "__main__":
    main()
