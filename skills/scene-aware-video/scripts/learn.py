"""Learn a bounded gain correction from paired compare.py reports.

Use an isolated speech reference and an uncorrected baseline rendered from the
same performance. Match timing, edit, gain staging and microphone perspective.
Exclude music, overlapping speakers and changes in vocal effort. Set
aligned_isolated_speech to true only after checking these conditions.

Example pairs.json for two separate takes, with report paths relative to it

{"aligned_isolated_speech": true, "pairs": [
  {"source_id":"take-A","split":"train","report":"a.json","start_s":0,"end_s":1,"room":"room","distance_m":1},
  {"source_id":"take-A","split":"train","report":"a.json","start_s":1,"end_s":2,"room":"room","distance_m":2},
  {"source_id":"take-A","split":"train","report":"a.json","start_s":2,"end_s":3,"room":"room","distance_m":4},
  {"source_id":"take-B","split":"holdout","report":"b.json","start_s":0,"end_s":1,"room":"room","distance_m":3}
]}

Label constant-distance windows in seconds. Group every edit of the same source
under one source_id. Reserve unseen sources for validation before fitting.
Each room (outdoor, room, hall, street) needs two distinct training distances
and at least one held-out distance inside that range. Use three or more training
windows overall. Compare only complete intervals inside each label. The target
is the median reference minus candidate RMS level in dB per labelled window.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


ROOMS = ("outdoor", "room", "hall", "street")
FORMAT = "scene-gain-v1"


def _number(x):
    if type(x) not in (int, float) or not math.isfinite(x):
        raise ValueError(f"Expected a finite number, got {x!r}")
    return float(x)


def _distance(d):
    if _number(d) <= 0:
        raise ValueError("distance_m must be positive")
    return math.log2(max(1.0, d))


def _target(report, start, end):
    if any(report.get(k, {}).get("summary", {}).get("alignment_review")
           for k in ("picture", "audio")):
        raise ValueError("Resolve picture or audio alignment flags before fitting")
    residuals = []
    for row in report["audio"]["intervals"]:
        a, b = _number(row["start_s"]), _number(row["end_s"])
        if a < start - 1e-6 or b > end + 1e-6 or a >= b:
            continue
        streams = (row["reference"], row["candidate"])
        if any(s["rms_dbfs"] is None or s["peak_dbfs"] is None
               or _number(s["rms_dbfs"]) <= -60 or _number(s["peak_dbfs"]) >= -0.1
               for s in streams):
            continue
        delta = _number(row["delta_db"])
        if abs(delta - (streams[1]["rms_dbfs"] - streams[0]["rms_dbfs"])) > 0.1:
            raise ValueError("Inconsistent candidate-minus-reference dB difference")
        residuals.append(-delta)
    if not residuals:
        raise ValueError("No complete, audible, unclipped speech interval in window")
    return float(np.median(residuals))


def _examples(path):
    manifest = json.loads(path.read_text(encoding="utf-8-sig"))
    if manifest.get("aligned_isolated_speech") is not True:
        raise ValueError("Confirm aligned_isolated_speech before fitting")
    data = {"train": [], "holdout": []}
    groups, reports, windows = {}, {}, {}
    for label in manifest["pairs"]:
        split, room = label["split"], label["room"]
        source = label["source_id"].strip().casefold()
        start, end = _number(label["start_s"]), _number(label["end_s"])
        if split not in data or room not in ROOMS or not source or not 0 <= start < end:
            raise ValueError(f"Invalid source, window, room or split for {source!r}")
        file = (path.parent / label["report"]).resolve()
        if file not in reports:
            obj = json.loads(file.read_text(encoding="utf-8-sig"))
            # Also catch copies of a report under a different filename.
            digest = hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).digest()
            reports[file] = obj, digest
        report, digest = reports[file]
        for key in (source, digest):
            if groups.setdefault(key, split) != split:
                raise ValueError("Source or report shared across training and holdout")
        used = windows.setdefault(digest, [])
        if any(start < b and end > a for a, b in used):
            raise ValueError(f"Overlapping labels in {file.name}")
        used.append((start, end))
        target = _target(report, start, end)
        data[split].append((room, _distance(label["distance_m"]), target))
    return data["train"], data["holdout"]


def _predict(model, room, x):
    p = model["rooms"].get(room)
    if p is None:
        return 0.0
    x = max(p["min_x"], min(p["max_x"], x))
    gain = p["bias_db"] + model["slope_db"] * (x - p["center_x"])
    return float(max(-6.0, min(6.0, gain)))


def predict_db(model, room, distance_m):
    """Add once to the original gain. Freeze at range limits, bypass unseen rooms."""
    return _predict(model, room, _distance(distance_m))


def _validate(model):
    if model["format"] != FORMAT or not model["rooms"]:
        raise ValueError("Invalid gain model format")
    _number(model["slope_db"])
    for room, p in model["rooms"].items():
        _number(p["bias_db"])
        lo, mid, hi = (_number(p[k]) for k in ("min_x", "center_x", "max_x"))
        if room not in ROOMS or not 0 <= lo < mid < hi:
            raise ValueError("Invalid room or distance range")
    metrics = model["validation"]
    raw, corrected = _number(metrics["baseline_mae_db"]), _number(metrics["corrected_mae_db"])
    if (metrics["train_windows"] < 3 or metrics["holdout_windows"] < len(model["rooms"])
            or not 0 <= corrected < raw - 0.01):
        raise ValueError("No reliable holdout improvement. Keep the baseline.")
    return model


def load_model(path):
    """Read only a validated JSON model, never pickled executable objects."""
    try:
        return _validate(json.loads(Path(path).read_text(encoding="utf-8-sig")))
    except (TypeError, AttributeError, KeyError) as error:
        raise ValueError("Malformed gain model") from error


def fit(path):
    """Fit a shared dB-per-doubling slope and separate room offsets."""
    train, test = _examples(Path(path))
    names = sorted({room for room, _, _ in train})
    if len(train) < 3 or set(names) != {room for room, _, _ in test}:
        raise ValueError("Need 3+ training windows and holdout coverage of every room")
    rooms = {}
    for room in names:
        xs = [x for r, x, _ in train if r == room]
        if min(xs) == max(xs):
            raise ValueError(f"Need distinct training distances at or above 1 m in {room}")
        if any(not min(xs) <= x <= max(xs) for r, x, _ in test if r == room):
            raise ValueError(f"Holdout distance outside training range in {room}")
        rooms[room] = dict(min_x=min(xs), max_x=max(xs), center_x=float(np.mean(xs)))

    # Center within each room so that location and distance are not confounded.
    features = np.array([[x - rooms[r]["center_x"], *(r == n for n in names)]
                         for r, x, _ in train], dtype=float)
    target = np.clip([y for _, _, y in train], -6, 6)
    weights = np.linalg.solve(features.T @ features + 0.25 * np.eye(len(names) + 1),
                              features.T @ target)
    model = dict(format=FORMAT, rooms=rooms, slope_db=float(weights[0]))
    for room, bias in zip(names, weights[1:]):
        rooms[room]["bias_db"] = float(bias)

    raw = np.array([y for _, _, y in test])
    pred = np.array([_predict(model, r, x) for r, x, _ in test])
    for room in names:
        idx = [r == room for r, _, _ in test]
        if np.mean(abs(raw[idx] - pred[idx])) > np.mean(abs(raw[idx])):
            raise ValueError(f"Holdout error increased in {room}. Keep the baseline.")
    model["validation"] = dict(train_windows=len(train), holdout_windows=len(test),
                               baseline_mae_db=float(np.mean(abs(raw))),
                               corrected_mae_db=float(np.mean(abs(raw - pred))))
    return _validate(model)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("pairs", type=Path)
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    try:
        model = fit(args.pairs)
        with args.model.open("x", encoding="utf-8") as out:
            json.dump(model, out, indent=2, allow_nan=False)
            out.write("\n")
        print(json.dumps(model["validation"]))
    except (KeyError, ValueError, TypeError, AttributeError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
