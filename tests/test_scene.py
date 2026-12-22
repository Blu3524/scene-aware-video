"""Functional tests of mix, motion and a complete learn/re-render loop."""
import json
from pathlib import Path
import subprocess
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


class BalanceTests(unittest.TestCase):
    """Voice against bed, measured per line in the speech band."""

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.wav("voice.wav", self.tone(1000, .2))

    def tone(self, hz, amplitude, seconds=1):
        t = np.arange(round(scene.SR * seconds)) / scene.SR
        return amplitude * np.sin(2 * np.pi * hz * t)

    def wav(self, name, x):
        wavfile.write(self.root / name, scene.SR, x.astype(np.float32))

    def plan(self, *cues, **extra):
        lines = [dict(speaker=who, text="cue", delivery="even", wav=wav, at_s=at, until_s=at+1,
                      path=[[0, 1, 0, 0]]) for who, wav, at in cues or [("A", "voice.wav", 0)]]
        return scene.check(dict(duration_s=2, listener="fixed", shots=[dict(
            start_s=0, end_s=2, room="outdoor", picture="test", ambience="test",
            lines=lines)], **extra))

    def ratios(self, plan):
        result = scene.render(plan, self.root, self.root / "mix.wav")
        return [row["voice_to_bed_db"] for row in result["balance"]]

    def test_ratio_follows_bed_gain(self):
        # Center pan puts a .2 tone at .141 per channel, 3 dB above a .1 bed.
        self.wav("bed.wav", self.tone(1000, .1, 2))
        self.assertAlmostEqual(self.ratios(self.plan(bed="bed.wav"))[0], 3, delta=.4)
        (self.root / "mix.wav").unlink()
        self.assertAlmostEqual(self.ratios(self.plan(bed="bed.wav", bed_db=-6))[0], 9, delta=.4)

    def test_low_rumble_does_not_count_as_masking(self):
        self.wav("bed.wav", self.tone(50, .4, 2))
        self.assertGreater(self.ratios(self.plan(bed="bed.wav"))[0], 15)

    def test_pause_inside_a_line_does_not_lower_its_ratio(self):
        self.wav("bed.wav", self.tone(1000, .1, 2))
        voice = self.tone(1000, .2)
        voice[12000:] = 0
        self.wav("paused.wav", voice)
        self.assertAlmostEqual(self.ratios(self.plan(("A", "paused.wav", 0), bed="bed.wav"))[0],
                               3, delta=.5)

    def test_hall_tail_in_a_pause_is_not_counted_as_speech(self):
        bed = self.tone(1000, .1, 2)
        bed[14400:] *= 10  # The music swells only while the actor is silent.
        self.wav("bed.wav", bed)
        voice = self.tone(1000, .2)
        voice[12000:] = 0
        self.wav("paused.wav", voice)
        plan = self.plan(("A", "paused.wav", 0), bed="bed.wav")
        plan["shots"][0]["room"] = "hall"
        self.assertGreater(self.ratios(plan)[0], 2)

    def test_bed_is_measured_only_under_each_line(self):
        bed = self.tone(1000, .1, 2)
        bed[scene.SR:] *= 10 ** (-20 / 20)
        self.wav("bed.wav", bed)
        first, second = self.ratios(self.plan(("A", "voice.wav", 0), ("B", "voice.wav", 1),
                                              bed="bed.wav"))
        self.assertAlmostEqual(second - first, 20, delta=.5)

    def test_overlapping_speaker_is_not_bed(self):
        self.wav("bed.wav", self.tone(1000, .1, 2))
        for value in self.ratios(self.plan(("A", "voice.wav", 0), ("B", "voice.wav", 0),
                                           bed="bed.wav")):
            self.assertAlmostEqual(value, 3, delta=.4)

    def test_no_ratio_without_an_audible_bed(self):
        self.assertEqual(self.ratios(self.plan()), [None])
        (self.root / "mix.wav").unlink()
        self.wav("bed.wav", np.zeros(2 * scene.SR))
        self.assertEqual(self.ratios(self.plan(bed="bed.wav")), [None])

    def cli(self, *extra):
        (self.root / "mix.wav").unlink(missing_ok=True)
        return subprocess.run([sys.executable, str(SKILL / "scripts/scene.py"), "render",
                               str(self.root / "plan.json"), str(self.root / "mix.wav"), *extra],
                              capture_output=True, encoding="utf-8")

    def test_cli_warns_about_the_buried_line_and_still_renders(self):
        bed = self.tone(1000, .4, 2)
        bed[scene.SR:] *= .1
        self.wav("bed.wav", bed)
        plan = self.plan(("Lin", "voice.wav", 0), ("Mo", "voice.wav", 1), bed="bed.wav")
        (self.root / "plan.json").write_text(json.dumps(plan))
        done = self.cli()
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(len(json.loads(done.stdout)["balance"]), 2)
        self.assertTrue((self.root / "mix.wav").exists())
        self.assertIn("Lin", done.stderr)
        self.assertNotIn("Mo", done.stderr)

    def test_cli_margin_can_be_changed(self):
        self.wav("bed.wav", self.tone(1000, .05, 2))  # voice sits about 9 dB above
        (self.root / "plan.json").write_text(json.dumps(self.plan(bed="bed.wav")))
        self.assertEqual(self.cli().stderr, "")
        self.assertIn("at 0 s", self.cli("--voice-margin", "12").stderr)
        self.assertNotEqual(self.cli("--voice-margin", "nan").returncode, 0)


if __name__ == "__main__":
    unittest.main()
