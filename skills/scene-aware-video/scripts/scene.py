"""Compile a shot plan, or render a spatial stereo mix from time-aligned dry lines."""
import argparse
import json
import math
import sys
from pathlib import Path

# decay seconds, first reflection ms, send dB, diffuse high-cut Hz
ROOMS = {"outdoor": (0.15, 33, -32, 6400), "street": (0.52, 38, -19, 6000),
         "room": (0.43, 9, -13, 5200), "hall": (1.85, 27, -10, 4200)}
SR = 48000


def number(x, low, high, name):
    if type(x) not in (float, int) or not low <= x <= high:
        raise ValueError(f"{name} must be in [{low}, {high}]")
    return float(x)


def require_text(data, fields):
    if not isinstance(data, dict):
        raise ValueError("Expected a JSON object")
    for field in fields:
        if not isinstance(data.get(field), str) or not data[field].strip():
            raise ValueError(f"Missing or empty {field}")


def check(plan):
    require_text(plan, ["listener"])
    if not isinstance(plan.get("shots"), list) or not plan["shots"]:
        raise ValueError("Expected at least one shot")
    duration = number(plan.get("duration_s"), 0.1, 300, "duration_s")
    end = 0
    for s in plan["shots"]:
        require_text(s, ["picture", "room", "ambience"])
        if s["room"] not in ROOMS:
            raise ValueError(f"Unknown room {s['room']}")
        if abs(number(s.get("start_s"), 0, duration, "shot start_s") - end) > 1e-5:
            raise ValueError("Shots must be contiguous and start at zero")
        end = number(s.get("end_s"), end + 0.01, duration, "shot end_s")
        if not isinstance(s.get("lines", []), list):
            raise ValueError("lines must be an array")
        for line in s.get("lines", []):
            require_text(line, ["speaker", "text", "delivery"])
            t0 = number(line.get("at_s"), s["start_s"], end, "at_s")
            t1 = number(line.get("until_s"), t0 + .01, end, "until_s")
            keys = line.get("path")
            if not isinstance(keys, list) or not keys:
                raise ValueError("Each line needs path = [[offset_s, metres, pan, obstruction], ...]")
            last = -1
            for k in keys:
                if not isinstance(k, list) or len(k) != 4:
                    raise ValueError(f"Bad point {k}")
                t = number(k[0], 0, t1 - t0 + 1e-6, "path time")
                if (last < 0 and t != 0) or t <= last:
                    raise ValueError("Path offsets must start at zero and increase")
                last = t
                number(k[1], .1, 500, "distance_m")
                number(k[2], -1, 1, "pan")
                number(k[3], 0, 1, "obstruction")
            number(line.get("trim_db", 0), -60, 18, "trim_db")
    if abs(end - duration) > 1e-5:
        raise ValueError("Last shot must end at duration_s")
    number(plan.get("bed_db", 0), -80, 12, "bed_db")
    return plan


def prompts(p):
    result = []
    for s in p["shots"]:
        rt, pre, wet, _ = ROOMS[s["room"]]
        lines = []
        for line in s.get("lines", []):
            movement = " → ".join(
                f"+{t:g}s {m:g} m, pan {x:+g}, occlusion {o:g}" for t, m, x, o in line["path"])
            lines.append(f'{line["at_s"]:g}–{line["until_s"]:g}s | {line["speaker"]} | '
                         f'“{line["text"]}” | {line["delivery"]} | {movement}')
        result.append({"range_s": [s["start_s"], s["end_s"]],
                       "picture": s["picture"], "ambience": s["ambience"],
                       "space": s["room"], "lines": lines,
                       "mix_hint": f"Starting decay {rt:g}s, first return {pre}ms, send {wet}dB. "
                                   "Keep the perspective of each voice as it moves. "
                                   "Keep voice identity and lip timing stable."})
    return {"duration_s": p["duration_s"], "listener": p["listener"],
            "timebase": "Absolute seconds. +offsets are relative to line onset.",
            "shots": result}


def read_audio(folder, name, stereo=False):
    import numpy as np
    from scipy.io import wavfile
    from scipy.signal import resample_poly
    if not isinstance(name, str) or not name:
        raise ValueError("Provide the dry line file as 'wav' before rendering")
    file = (folder / name).resolve()
    if Path(name).is_absolute() or not file.is_relative_to(folder.resolve()):
        raise ValueError("Place WAVs inside the project folder")
    rate, x = wavfile.read(file)
    if x.ndim == 1:
        x = x[:, None]
    if x.ndim != 2 or x.shape[1] not in (1, 2) or not len(x) or rate < 8000:
        raise ValueError(f"{name} must be mono or stereo and >= 8000 Hz")
    if x.dtype.kind == "i":
        x = x.astype(np.float32) / float(1 << (8 * x.dtype.itemsize - 1))
    elif x.dtype == np.uint8:
        x = (x.astype(np.float32) - 128) / 128
    elif x.dtype.kind != "f":
        raise ValueError(f"Unsupported PCM format for {name}")
    if not np.isfinite(x).all():
        raise ValueError("Non-finite WAV samples")
    if not stereo:
        x = x.mean(axis=1)
    if rate != SR:
        g = math.gcd(rate, SR)
        x = resample_poly(x, SR // g, rate // g, axis=0)
    return x.astype(np.float32)


def lowpass(x, hz):
    from scipy.signal import butter, sosfilt
    return sosfilt(butter(2, hz, fs=SR, output="sos"), x)


def impulse(room, channel):
    """Stereo early taps plus a diffuse decaying field. Synthetic, not measured."""
    import numpy as np
    rt, pre, _, cutoff = ROOMS[room]
    rng = np.random.default_rng(800 + channel + 10 * list(ROOMS).index(room))
    t = np.arange(round(SR * rt)) / SR
    diffuse = lowpass(rng.normal(size=len(t)), cutoff) * 10 ** (-3 * t / rt)
    diffuse *= np.minimum(1, t / .018)
    diffuse *= .68 / np.linalg.norm(diffuse)
    for ms, value in [(0, .57), (8.3, -.33), (21, .2)]:
        diffuse[round((ms + channel * (1 + ms / 6)) * .001 * SR)] += value
    return np.pad(diffuse, (round(pre * .001 * SR), 0))


def spatial(x, line, room, model):
    import numpy as np
    from scipy.signal import fftconvolve
    t = np.arange(len(x)) / SR
    keys = np.array(line["path"], dtype=float).T
    d, pan, occ = [np.interp(t, keys[0], y) for y in keys[1:]]
    # The listener is independent of lens magnification. Compress distance for clarity.
    logd = np.log2(np.maximum(1., d))
    loss = np.minimum(18, logd * 4.5)
    gain = line.get("trim_db", 0.)
    if model is not None:
        from learn import predict_db
        knots = np.unique(np.r_[0:len(x):480, len(x)-1])
        gain += np.interp(np.arange(len(x)), knots,
                          [predict_db(model, room, float(d[k])) for k in knots])
    x = x * 10 ** (gain / 20)
    dull = np.minimum(.7, logd * .13)
    direct = (1 - dull) * x + dull * lowpass(x, 4100)
    direct = ((1 - occ) * direct + occ * lowpass(direct, 1250)) * 10 ** ((-loss - 10 * occ) / 20)
    angle = (pan + 1) * (np.pi / 4)
    # Send falls more slowly than the direct path. Keep tails after the line ends.
    send = lowpass(x, ROOMS[room][3]) * 10 ** ((ROOMS[room][2] - .32 * loss - 5 * occ) / 20)
    wet = np.stack([fftconvolve(send, impulse(room, ch)) for ch in (0, 1)], axis=1)
    wet[:len(x)] += direct[:, None] * np.column_stack((np.cos(angle), np.sin(angle)))
    return wet


def speech_band(x):
    """Keep 300-4000 Hz, so bass in the music does not count as masking speech."""
    from scipy.signal import butter, sosfilt
    return sosfilt(butter(2, [300, 4000], btype="bandpass", fs=SR, output="sos"), x, axis=0)


def voice_to_bed(dry, placed, bed):
    """Speech-band level of a placed voice over the bed in dB, while the dry take is speaking."""
    import numpy as np
    def power(x):
        starts = np.arange(0, len(x), 2400)  # 50 ms
        return np.add.reduceat((x.astype(float) ** 2).mean(axis=1), starts)
    d, v, b = power(dry[:, None]), power(speech_band(placed)), power(bed)
    active = d >= d.max() * 1e-3  # Judged on the dry take, so room tails do not fill pauses.
    v, b = v[active].sum(), b[active].sum()
    if b / (2400 * active.sum()) < 10 ** (-75 / 10):
        return None
    return round(10 * math.log10(max(v, 1e-12) / b), 1)


def render(p, root, output, model=None):
    import numpy as np
    from scipy.io import wavfile
    n = round(p["duration_s"] * SR)
    mix = np.zeros((n, 2), dtype=np.float32)
    if p.get("bed"):
        bed = read_audio(root, p["bed"], True)
        if len(bed) < n:
            raise ValueError("Supply a continuous bed at least as long as the edit")
        bed = bed[:n] * 10 ** (p.get("bed_db", 0) / 20)
        mix += bed
        under = speech_band(bed)
    balance = []
    for s in p["shots"]:
        for line in s.get("lines", []):
            x = read_audio(root, line.get("wav"))
            i = round(line["at_s"] * SR)
            space = round(line["until_s"] * SR) - i
            if len(x) > space + round(.002 * SR):
                raise ValueError(f"{line['wav']} overruns its cue. Retime the performance or edit the plan.")
            x = x[:space]
            k = min(len(x) // 2, 144)
            if k:
                fade = np.linspace(0, 1, k)
                x[:k] *= fade
                x[-k:] *= fade[::-1]
            y = spatial(x, line, s["room"], model)
            m = min(n - i, len(y))
            mix[i:i+m] += y[:m]
            m = min(m, len(x))
            balance.append({"speaker": line["speaker"], "at_s": line["at_s"],
                            "voice_to_bed_db": voice_to_bed(x[:m], y[:m], under[i:i+m])
                            if p.get("bed") else None})
    if not balance and not p.get("bed"):
        raise ValueError("Nothing to mix")
    mix[-480:] *= np.linspace(1, 0, 480)[:, None]
    peak = float(np.max(np.abs(mix)))
    if not np.isfinite(peak) or peak < 1e-7:
        raise ValueError("Silent or invalid mix")
    scale = min(1., .89 / peak)
    with output.open("xb") as f:
        wavfile.write(f, SR, np.rint(mix * (32767 * scale)).astype("<i2"))
    return {"lines": len(balance), "seconds": n / SR, "global_trim_db": round(20 * math.log10(scale), 3),
            "sample_peak_dbfs": round(20 * math.log10(scale * peak), 3), "balance": balance}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=["prompt", "render"])
    ap.add_argument("plan", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--model", type=Path, help="Validated residual model from learn.py")
    ap.add_argument("--voice-margin", type=float, default=3, metavar="DB",
                    help="Warn when a line is less than this far above the bed in the speech band (default 3)")
    args = ap.parse_args()
    if args.output.exists():
        ap.error("Choose a new output path")
    plan = check(json.loads(args.plan.read_text(encoding="utf-8-sig")))
    if args.action == "prompt":
        if args.model:
            ap.error("--model is only for render")
        with args.output.open("x", encoding="utf-8") as f:
            json.dump(prompts(plan), f, ensure_ascii=False, indent=2)
    else:
        margin = number(args.voice_margin, -60, 60, "--voice-margin")
        model = None
        if args.model:
            from learn import load_model
            model = load_model(args.model)
        result = render(plan, args.plan.parent, args.output, model)
        print(json.dumps(result))
        for row in result["balance"]:
            ratio = row["voice_to_bed_db"]
            if ratio is not None and ratio < margin:
                print(f"Warning: {row['speaker']} at {row['at_s']:g} s is {ratio:+.1f} dB against the bed "
                      f"(margin {margin:g} dB). Check that the words are clear.", file=sys.stderr)


if __name__ == "__main__":
    try:
        main()
    except (OSError, TypeError, ValueError, KeyError, ImportError) as exc:
        sys.exit(f"scene: {exc}")
