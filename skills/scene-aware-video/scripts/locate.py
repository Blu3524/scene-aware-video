"""Locate copies of a known dry take in a WAV by normalized cross-correlation."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.signal import correlate, find_peaks

from scene import SR, read_audio


def locate(track, cue, threshold=.65):
    # Use a dominant channel to avoid phase cancellation on wide stereo recordings.
    if track.ndim == 2:
        track = track[:, np.argmax((track ** 2).mean(axis=0))]
    x, y = track.astype(np.float64), cue.astype(np.float64)
    n = len(y)
    if n < SR * .05 or n > len(x):
        raise ValueError("Need a cue at least 50 ms long and no longer than the track")
    y -= y.mean()
    energy = np.linalg.norm(y)
    if energy < 1e-6 or not 0 < threshold <= 1:
        raise ValueError("Use an audible cue and a threshold in (0, 1]")
    def rolling_sum(z):
        total = np.cumsum(np.r_[0., z])
        return total[n:] - total[:-n]
    variance = np.maximum(0, rolling_sum(x*x) - rolling_sum(x)**2/n)
    dots = correlate(x, y / energy, mode="valid", method="fft")
    scores = np.clip(np.abs(dots) / np.maximum(1e-7, np.sqrt(variance)), 0, 1)
    scores[variance / n < 1e-8] = 0
    peaks = find_peaks(np.r_[0, scores, 0], height=threshold, distance=n//2)[0] - 1
    return [dict(at_s=round(int(i) / SR, 6), correlation=round(float(scores[i]), 4)) for i in peaks]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("track", type=Path)
    cli.add_argument("cue", type=Path)
    cli.add_argument("--threshold", type=float, default=.65)
    a = cli.parse_args()
    try:
        mix = read_audio(a.track.parent, a.track.name, True)
        dry = read_audio(a.cue.parent, a.cue.name)
        print(json.dumps(locate(mix, dry, a.threshold), indent=2))
    except (OSError, ValueError) as exc:
        cli.error(str(exc))
