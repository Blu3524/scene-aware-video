"""Build a reproducible A/B clip with synthetic tones or one short local voice recording."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy.io import wavfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "skills/scene-aware-video/scripts"))
from scene import SR, check, read_audio, render
from media import executable
from compare import compare


def stimulus():
    t = np.arange(round(1.45 * SR)) / SR
    f0 = 182 + 47 * np.sin(4 * t) - 12 * t
    phase = 2 * np.pi * f0.cumsum() / SR
    env = sum(np.exp(-((t-k)/.087)**2) for k in [.15, .4, .77, 1.07])
    return env * sum(.26 * np.sin(i * phase) / i for i in range(1, 14))


def save(obj, file):
    file.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="A new output folder")
    parser.add_argument("--voice", type=Path, help="Optional mono dry phrase, 0.2 to 2 s")
    args = parser.parse_args()
    dst = args.folder.resolve()
    dry = read_audio(args.voice.resolve().parent, args.voice.name) if args.voice else stimulus()
    if not .2 * SR <= len(dry) <= 2 * SR or not np.any(dry):
        parser.error("Expected a short non-silent phrase, 0.2 to 2 s")
    dst.mkdir(parents=True, exist_ok=False)
    dry = dry * (.55 / abs(dry).max())
    wavfile.write(dst / "cue.wav", SR, np.rint(32767 * dry).astype("<i2"))
    plan = dict(duration_s=7.5, listener="Fixed microphone at the bottom of the diagram.", shots=[])
    flat = np.zeros((round(SR * plan["duration_s"]), 2))
    for i, (room, d) in enumerate([("outdoor", 1), ("outdoor", 8), ("hall", 8)]):
        start = i * 2.5
        at = start + .25
        line = dict(at_s=at, until_s=at+2, speaker="A", text="Test signal",
                    wav="cue.wav", delivery="Same recording throughout", path=[[0, d, 0, 0]])
        plan["shots"].append(dict(start_s=start, end_s=start+2.5, room=room,
                                  picture=f"Microphone and source {d} m apart, {room}",
                                  ambience="No background, controlled test", lines=[line]))
        j = round(SR * at)
        flat[j:j+len(dry)] = dry[:, None] / np.sqrt(2)
    save(check(plan), dst / "scene.json")
    wavfile.write(dst / "flat.wav", SR, np.rint(32767 * flat).astype("<i2"))
    render(plan, dst, dst / "spatial.wav")
    # A deterministic overhead plan. This A/B test deliberately fixes all pixels.
    cmd = [executable(), "-nostdin", "-v", "error", "-n"]
    vf = []
    for i, y in enumerate([303, 72, 72]):
        gate = f"enable='gte(t,{i*2.5})*lt(t,{(i+1)*2.5})'"
        vf.append(f"drawbox=x=309:y={y}:w=22:h=22:color=0xff9268:t=fill:{gate}")
    vf += ["drawbox=x=310:y=336:w=20:h=20:color=0x76f7ce:t=fill",
           "drawbox=x=135:y=35:w=370:h=341:color=0x7695ad:t=5:enable='gte(t,5)'"]
    subprocess.run(cmd + ["-f", "lavfi", "-i", "color=c=0x101d2a:s=640x400:r=24:d=7.5",
                          "-vf", ",".join(vf), "-c:v", "libx264", "picture.mp4"], cwd=dst, check=True)
    from media import mux
    for mode in ("flat", "spatial"):
        mux(argparse.Namespace(input=dst/"picture.mp4", mix=dst/(mode+".wav"), output=dst/(mode+".mp4")))
    report = compare(dst/"spatial.mp4", dst/"flat.mp4", step=.5, dialogue=bool(args.voice))
    save(report, dst / "ab.json")
    print("Same image, different acoustics. Comparison of flat candidate against spatial target")
    print(json.dumps([report["picture"]["summary"], report["audio"]["summary"]], indent=2))


if __name__ == "__main__":
    main()
