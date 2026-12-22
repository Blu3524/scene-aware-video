"""Compare local footage on its original timeline, then score the sound."""

import argparse
import json
import math
from pathlib import Path
import re
import subprocess
import tempfile
from itertools import zip_longest

import numpy as np
from scipy.signal import welch

from media import executable, local, picture as video_info, source


RATE = 48000
HEIGHT, WIDTH = 96, 128
SILENCE = 10 ** (-75 / 20)


def channel_count(line):
    """Decode mono as mono, anything else as stereo. Some FFmpeg versions print "1 channels"."""
    return 1 if re.search(r" Hz, (?:mono|1 channels)\b", line) else 2


def probe(path):
    cmd = [executable(), "-nostdin", "-hide_banner", "-nostats", "-xerror", *source(path)]
    result = subprocess.run(cmd + ["-t", "0", "-f", "null", "-"],
                            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    log = result.stderr.decode(errors="replace")
    if result.returncode:
        raise ValueError(log[-600:])
    info = log.split("Stream mapping:")[0]
    video = next((line for line in info.splitlines() if "Video:" in line and
                  "attached pic" not in line and "Stream #" in line), "")
    audio = re.search(r"Stream #.*Audio:.*", info)
    dar = re.search(r"DAR (\d+:\d+)", video)
    seconds, offset = None, 0
    if video:
        _, offset, seconds, _ = video_info(path)
    return dict(cmd=cmd, duration=seconds, video=bool(video), audio=bool(audio),
                offset=offset, aspect=dar.group(1) if dar else None,
                channels=channel_count(audio.group()) if audio else 2)


def blocks(src, options, nbytes):
    # Capture FFmpeg diagnostics separately so piped frames cannot deadlock.
    with tempfile.TemporaryFile() as log:
        with subprocess.Popen(src["cmd"] + options + ["pipe:1"],
                              stdout=subprocess.PIPE, stderr=log) as proc:
            try:
                while data := proc.stdout.read(nbytes):
                    yield data
                code = proc.wait()
            finally:
                if proc.poll() is None:
                    proc.kill()
        log.seek(0)
        text = log.read().decode(errors="replace")
        if code:
            raise ValueError(text[-600:])
        values = re.findall(r"\bI:\s*(-?\d+(?:\.\d+)?) LUFS", text)
        if values and float(values[-1]) > -70:
            src["lufs"] = float(values[-1])


def avg(values):
    valid = [float(v) for v in values if v is not None]
    return round(sum(valid) / len(valid), 5) if valid else None


def frames(src, step):
    vf = f"setpts=PTS-STARTPTS,fps=fps=1/{step}:start_time=0:round=up,scale={WIDTH}:{HEIGHT}:flags=area"
    args = ["-map", "0:V:0", "-vf", vf, "-pix_fmt", "rgb24", "-f", "rawvideo"]
    previous = None
    for data in blocks(src, args, HEIGHT * WIDTH * 3):
        rgb = np.frombuffer(data, np.uint8).reshape(HEIGHT, WIDTH, 3) / 255.0
        y = rgb @ [0.2126, 0.7152, 0.0722]
        motion = np.mean(abs(y - previous)) if previous is not None else None
        previous = y
        yield rgb, y, motion


def block_ssim(a, b):
    """Mean SSIM on non-overlapping 8 by 8 luma blocks, range 0..1 inputs."""
    def patches(x):
        return x.reshape(HEIGHT // 8, 8, WIDTH // 8, 8).transpose(0, 2, 1, 3).reshape(-1, 64)
    x, y = patches(a), patches(b)
    u, v = x.mean(1), y.mean(1)
    cov = ((x - u[:, None]) * (y - v[:, None])).mean(1)
    tone = (2 * u * v + .01**2) / (u*u + v*v + .01**2)
    contrast = (2 * cov + .03**2) / (x.var(1) + y.var(1) + .03**2)
    return round(float(np.mean(tone * contrast)), 5)


def lag_hint(pairs, step):
    """Return a coarse clue only, without offsetting the measured frames."""
    if len(pairs) < 5:
        return None
    a, b = np.asarray(pairs).transpose(1, 0, 2)
    scores = {0: np.mean(abs(a - b))}
    for k in range(1, min(4, len(a) // 4 + 1)):
        scores[k] = np.mean(abs(a[:-k] - b[k:]))
        scores[-k] = np.mean(abs(a[k:] - b[:-k]))
    best = min(scores, key=scores.get)
    if scores[0] > .01 and scores[best] < .65 * scores[0]:
        return round(best * step, 5)
    return None


def picture(a, b, step):
    rows, thumbs = [], []
    s = dict(reference_duration_s=a["duration"], candidate_duration_s=b["duration"],
             reference_aspect=a["aspect"], candidate_aspect=b["aspect"],
             alignment_review=False)
    result = dict(status="ok", summary=s, intervals=rows)
    if not (a["video"] and b["video"]):
        s["alignment_review"] = a["video"] != b["video"]
        result["status"] = "missing_picture" if s["alignment_review"] else "audio_only"
        return result
    for i, (x, y) in enumerate(zip_longest(frames(a, step), frames(b, step))):
        if x is None or y is None:
            s["alignment_review"] = True
            continue
        motion = round(float(abs(x[2] - y[2])), 5) if i else None
        rows.append(dict(start_s=round(i*step, 5), luma_ssim=block_ssim(x[1], y[1]),
                         rgb_mae=round(float(abs(x[0] - y[0]).mean()), 5),
                         motion_delta=motion))
        thumbs.append([v[1].reshape(6, 16, 8, 16).mean((1, 3)).ravel() for v in (x, y)])
    if not rows:
        raise ValueError("No common picture samples. Inspect the source streams.")
    lag = lag_hint(thumbs, step)
    s.update(mean_ssim=avg(r["luma_ssim"] for r in rows),
             rgb_mae=avg(r["rgb_mae"] for r in rows),
             motion_mae=avg(r["motion_delta"] for r in rows), candidate_lag_s_hint=lag)
    if (lag or s["mean_ssim"] < .65 or abs(a["duration"] - b["duration"]) > .1
            or (a["aspect"] and b["aspect"] and a["aspect"] != b["aspect"])):
        s["alignment_review"] = True
    return result


def pitch(x):
    """Median F0 from periodic 50 ms windows of a single isolated voice."""
    size, hop = RATE // 20, RATE // 50
    if len(x) < size:
        return None
    frames = np.lib.stride_tricks.sliding_window_view(x, size)[::hop]
    frames = frames - frames.mean(1, keepdims=True)
    power = (frames**2).mean(1)
    frames = frames[power > max(1e-7, power.max() * .01)]
    if not len(frames):
        return None
    # Energy-normalized autocorrelation. Prefer the first strong local peak.
    lags = np.arange(RATE // 450 - 1, RATE // 70 + 2)
    corr = np.fft.irfft(abs(np.fft.rfft(frames, n=2*size))**2)[:, lags]
    energy = np.cumsum(frames**2, axis=1)
    corr *= 2 / (energy[:, -1:] - energy[:, lags-1] + energy[:, size-lags-1] + 1e-15)
    mid = corr[:, 1:-1]
    peaks = (mid >= corr[:, :-2]) & (mid > corr[:, 2:])
    peaks &= mid >= np.maximum(.70, .9 * mid.max(axis=1, keepdims=True))
    voiced = peaks.any(1)
    if voiced.sum() < len(frames) * .25:
        return None
    return round(float(np.median(RATE / lags[1:-1][peaks[voiced].argmax(1)])), 2)


def stats(x, dialogue):
    if not np.isfinite(x).all():
        raise ValueError("Non-finite audio samples.")
    rms = float(np.sqrt(np.mean(x*x)))
    peak = float(abs(x).max())
    active = rms >= SILENCE
    centroid = None
    if active and len(x) > 1:
        hz, power = welch(x, RATE, nperseg=min(2048, len(x)), axis=0)
        power = power.mean(1)
        if power.sum() > 0:
            centroid = round(float(hz @ power / power.sum()), 1)
    values = dict(rms_dbfs=round(20 * math.log10(rms), 3) if active else None,
                  peak_dbfs=round(20 * math.log10(peak), 3) if peak > 0 else None,
                  centroid_hz=centroid, lr_balance=None, lr_correlation=None)
    if active and x.shape[1] == 2:
        left, right = (x*x).mean(0)
        values["lr_balance"] = round(float((right-left) / (left+right)), 4)
        if min(left, right) >= SILENCE**2:
            similarity = (x[:, 0] * x[:, 1]).mean() / math.sqrt(left * right)
            values["lr_correlation"] = round(float(similarity), 4)
    if dialogue:
        values["f0_hz"] = pitch(x[:, np.argmax((x*x).mean(0))]) if active else None
    return values


def audio_blocks(src, size, meter):
    channels = src["channels"]
    af = f"asetpts=PTS-({src['offset']})/TB,aresample={RATE}:first_pts=0"
    if meter:
        af += ",ebur128=framelog=verbose"
    args = ["-map", "0:a:0", "-af", af, "-ac", str(channels), "-f", "f32le"]
    for data in blocks(src, args, size * channels * 4):
        yield np.frombuffer(data, "<f4").reshape(-1, channels).astype(np.float64)


def delta(a, b):
    return round(b-a, 3) if a is not None and b is not None else None


def audio(a, b, step, dialogue):
    rows, counts = [], [0, 0]
    s = dict(alignment_review=False)
    result = dict(status="ok", summary=s, intervals=rows)
    if not a["audio"] or not b["audio"]:
        result["status"] = "missing_audio" if a["audio"] != b["audio"] else "no_audio"
        s["alignment_review"] = True
        return result
    meter = b"ebur128" in subprocess.check_output([executable(), "-hide_banner", "-filters"])
    size = round(RATE * step)
    for i, pair in enumerate(zip_longest(audio_blocks(a, size, meter), audio_blocks(b, size, meter))):
        for j, block in enumerate(pair):
            if block is not None:
                counts[j] += len(block)
        if any(block is None for block in pair):
            continue
        n = min(map(len, pair))
        x, y = [stats(block[:n], dialogue) for block in pair]
        db = delta(x["rms_dbfs"], y["rms_dbfs"])
        st = None
        if x.get("f0_hz") and y.get("f0_hz"):
            st = round(12 * math.log2(y["f0_hz"] / x["f0_hz"]), 3)
        rows.append(dict(start_s=round(i*size/RATE, 6), end_s=round((i*size+n)/RATE, 6),
                         reference=x, candidate=y, delta_db=db, delta_semitones=st,
                         delta_balance=delta(x["lr_balance"], y["lr_balance"])))
    if not rows:
        raise ValueError("No common audio samples.")
    diff = [r["delta_db"] for r in rows if r["delta_db"] is not None]
    unmatched = sum((r["reference"]["rms_dbfs"] is None) !=
                    (r["candidate"]["rms_dbfs"] is None) for r in rows)
    s.update(reference_lufs=a.get("lufs"), candidate_lufs=b.get("lufs"),
             reference_channels=a["channels"], candidate_channels=b["channels"],
             delta_lu=delta(a.get("lufs"), b.get("lufs")),
             reference_duration_s=round(counts[0]/RATE, 5),
             candidate_duration_s=round(counts[1]/RATE, 5),
             rms_mae_db=avg(abs(d) for d in diff), comparable_windows=len(diff),
             silence_mismatches=unmatched,
             alignment_review=abs(counts[0]-counts[1]) > RATE*.05 or bool(unmatched))
    return result


def recommendations(pic, sound):
    actions = []
    if pic["summary"]["alignment_review"]:
        actions.append("Check shot timing, crop and subject position before fitting sound.")
    if sound["status"] != "ok":
        return actions + ["Supply both soundtracks for audio comparison."]
    if sound["summary"]["alignment_review"]:
        actions.append("Check dialogue onset, silences, tails and duration before fitting gain.")
    if (sound["summary"]["rms_mae_db"] or 0) > 2:
        actions.append("Review speaker effort, mic distance and room send in high-error windows.")
    if any(abs(r["delta_semitones"] or 0) > 2 for r in sound["intervals"]):
        actions.append("Check delivery and phoneme timing. Correct performance before changing pitch.")
    if any(abs(r["delta_balance"] or 0) > .3 for r in sound["intervals"]):
        actions.append("Check left/right position and ambience against the listener perspective.")
    if any(p is not None and p >= -.1 for p in
           (r["candidate"]["peak_dbfs"] for r in sound["intervals"])):
        actions.append("Inspect candidate peaks for clipping and leave headroom.")
    return actions + ["Audition transitions, voice identity, intelligibility and room tails in sync."]


def compare(reference, candidate, step=.5, dialogue=False):
    if not .05 <= step <= 10:
        raise ValueError("--step must be between 0.05 and 10 seconds.")
    ref, cand = Path(reference), Path(candidate)
    a, b = probe(ref), probe(cand)
    step = round(step * RATE) / RATE
    pic = picture(a, b, step)
    sound = audio(a, b, step, dialogue)
    return dict(reference=ref.name, candidate=cand.name, step_s=step, dialogue=dialogue,
                picture=pic, audio=sound, actions=recommendations(pic, sound),
                notes=[
                    "Time zero is first picture (or WAV start). Only overlapping intervals. Deltas are candidate minus reference. No gain matching or time warping.",
                    "128x96 RGB sample at each interval start. SSIM uses 8x8 luma blocks. Motion is frame difference. Lag is a coarse hint. Review flags are heuristics.",
                    "48 kHz mono or stereo. RMS below -75 dBFS is null. Sample peaks are not true peaks. Centroid uses spectral power. LUFS requires FFmpeg ebur128 and audible gated material.",
                    "Stereo balance is (right power - left power) / total power. Correlation is zero-lag cosine similarity. Compare like channel layouts.",
                    "F0 is approximate for isolated periodic speech near 70–450 Hz. No physical SPL, distance or room measurement is inferred."
                ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path, help="local video or WAV")
    parser.add_argument("candidate", type=Path, help="local video or WAV")
    parser.add_argument("report", type=Path, help="new JSON report path")
    parser.add_argument("--step", type=float, default=.5, help="seconds per interval (0.05–10)")
    parser.add_argument("--dialogue", action="store_true",
                        help="estimate F0 only when both sources contain isolated solo speech")
    args = parser.parse_args()
    try:
        if local(args.report).exists():
            raise ValueError("Choose a new report path.")
        data = compare(args.reference, args.candidate, args.step, args.dialogue)
        text = json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False)
        args.report.parent.mkdir(parents=True, exist_ok=True)
        with args.report.open("x", encoding="utf-8") as f:
            f.write(text + "\n")
    except (OSError, ValueError, subprocess.CalledProcessError) as e:
        parser.error(str(e))


if __name__ == "__main__":
    main()
