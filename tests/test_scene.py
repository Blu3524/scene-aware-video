"""Functional tests of mix, motion and a complete learn/re-render loop."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from scipy.io import wavfile

SKILL = Path(__file__).resolve().parents[1] / "skills" / "scene-aware-video"
sys.path.insert(0, str(SKILL / "scripts"))
import scene
import learn
import compare
from locate import locate


def rms(x):
    return np.sqrt(np.mean(np.square(x.astype(float))))


class RenderTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.t = np.arange(scene.SR) / scene.SR
        self.x = np.sin(2 * np.pi * 240 * self.t) * .2

    def block(self, d=1, room="outdoor", points=None, x=None):
        return scene.spatial(self.x if x is None else x,
                             {"path": points or [[0, d, 0, 0]]}, room, None)

    def test_level_pan_and_movement(self):
        self.assertGreater(rms(self.block(1)), 3.6 * rms(self.block(8)))
        y = self.block(points=[[0, 1, -.85, 0], [1, 7, .85, 0]])
        self.assertGreater(rms(y[:4800, 0]), 3*rms(y[:4800, 1]))
        self.assertLess(3*rms(y[43200:48000, 0]), rms(y[43200:48000, 1]))
        self.assertGreater(rms(y[:4800]), 3*rms(y[43200:48000]))

    def test_known_take_at_both_edges(self):
        cue = np.random.default_rng(9).normal(size=8000)
        track = np.r_[cue, np.zeros(16000), cue * .3]
        self.assertEqual([p["at_s"] for p in locate(track, cue)], [0, .5])
        self.assertFalse(locate(np.zeros(len(track)), cue))

    def test_hall_tail_and_occlusion(self):
        tail = self.block(8, "hall")[scene.SR+12000:]
        self.assertGreater(rms(tail), .0001)
        self.assertLess(len(self.block(8)), scene.SR+12000)
        high = .2 * np.sin(2 * np.pi * 7900 * self.t)
        self.assertGreater(rms(self.block(x=high)), 10*rms(
            self.block(points=[[0, 1, 0, 1]], x=high)))

    def test_plan_guards_and_example(self):
        p = scene.check(json.loads((SKILL / "references/example.json").read_text(encoding="utf-8")))
        self.assertEqual(len(scene.prompts(p)["shots"]), 2)
        p["shots"][0]["lines"][0]["path"].append([0, 4, .5, 0])
        with self.assertRaises(ValueError):
            scene.check(p)
        with self.assertRaises(ValueError):
            scene.read_audio(self.root, "../outside.wav")

    def test_overlap_and_headroom(self):
        wavfile.write(self.root / "tone.wav", 48000, np.int16(self.x * 32767))
        line = dict(speaker="A", text="A", delivery="even", path=[[0, 1, 0, 0]],
                    wav="tone.wav", at_s=0, until_s=1, trim_db=18)
        plan = scene.check(dict(listener="stationary", duration_s=2, shots=[dict(
            start_s=0, end_s=2, room="room", picture="mic", ambience="dry", lines=[line]*2)]))
        out = self.root / "out.wav"
        self.assertLess(scene.render(plan, self.root, out)["global_trim_db"], 0)
        sr, audio = wavfile.read(out)
        self.assertEqual(audio.shape, (2*sr, 2))
        self.assertLess(np.max(abs(audio)), 29200)
        with self.assertRaises(FileExistsError):
            scene.render(plan, self.root, out)
        line["until_s"] = .3
        with self.assertRaises(ValueError):
            scene.render(plan, self.root, self.root / "bad.wav")

    def test_holdout_rerender(self):
        # Controlled synthetic signals stand in for aligned isolated performances.
        records = []
        for split, distances, f in [("train", [1, 2, 4, 8], 162), ("holdout", [3, 6], 211)]:
            tone = .18 * np.sin(2 * np.pi * (f * self.t + 26 * self.t**2))
            wavfile.write(self.root / "dry.wav", scene.SR, np.int16(tone * 32767))
            shots = []
            for i, d in enumerate(distances):
                shots.append(dict(start_s=i, end_s=i+1, room="outdoor", picture="test",
                                  ambience="quiet", lines=[dict(speaker="A", text="cue",
                                  delivery="even", at_s=i, until_s=i+1, wav="dry.wav",
                                  path=[[0, d, 0, 0]])]))
            p = scene.check(dict(duration_s=len(shots), listener="fixed", shots=shots))
            baseline = self.root / f"{split}.wav"
            target = self.root / f"{split}-target.wav"
            scene.render(p, self.root, baseline)
            for s, d in zip(shots, distances):
                s["lines"][0]["trim_db"] = float(1.0 + np.log2(d))
            scene.render(p, self.root, target)
            for s in shots:
                s["lines"][0].pop("trim_db")
            report = compare.compare(target, baseline, .25)
            name = f"{split}.json"
            (self.root / name).write_text(json.dumps(report))
            records.extend(dict(source_id=split, split=split, room="outdoor", distance_m=d,
                                start_s=i, end_s=i+1, report=name) for i, d in enumerate(distances))
        path = self.root / "pairs.json"
        path.write_text(json.dumps(dict(aligned_isolated_speech=True, pairs=records)))
        model = learn.fit(path)
        corrected = self.root / "corrected.wav"
        scene.render(p, self.root, corrected, model)
        final = compare.compare(target, corrected, .25)
        a = report["audio"]["summary"]["rms_mae_db"]
        b = final["audio"]["summary"]["rms_mae_db"]
        print(f"Synthetic held-out RMS MAE {a:.4f} -> {b:.4f} dB")
        self.assertLess(b, .2 * a)


if __name__ == "__main__":
    unittest.main()
