"""Exercise the paired-report trainer and its safety checks without media files."""
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

SCRIPTS = Path(__file__).resolve().parents[1] / "skills" / "scene-aware-video" / "scripts"
sys.path.insert(0, str(SCRIPTS))
import learn


def interval(t, residual):
    return dict(start_s=t, end_s=t + 1, delta_db=-residual,
                reference=dict(rms_dbfs=-23 + residual, peak_dbfs=-12 + residual),
                candidate=dict(rms_dbfs=-23, peak_dbfs=-12))


class GainTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / "pairs.json"
        self.out = self.root / "model.json"
        self.pairs = []
        self.add("first", "train", [1, 2, 4], [1, 2, 3])
        self.add("second", "holdout", [3], [1 + math.log2(3)])

    def save(self):
        self.path.write_text(json.dumps(dict(aligned_isolated_speech=True, pairs=self.pairs)))

    def add(self, source, split, distances, residuals, room="hall"):
        name = source + ".json"
        rows = [interval(i, db) for i, db in enumerate(residuals)]
        (self.root / name).write_text(json.dumps(dict(audio=dict(intervals=rows))))
        for i, d in enumerate(distances):
            self.pairs.append(dict(report=name, source_id=source, split=split, room=room,
                                   start_s=i, end_s=i + 1, distance_m=d))
        self.save()

    def test_fit_and_validate_two_rooms(self):
        self.add("three", "train", [1, 2, 4], [-3, -2, -1], "outdoor")
        self.add("four", "holdout", [2], [-2], "outdoor")
        model = learn.fit(self.path)
        self.assertLess(model["validation"]["corrected_mae_db"], 0.3)
        p = lambda r, d: learn.predict_db(model, r, d)
        self.assertLess(p("outdoor", 2), -1)
        self.assertGreater(p("hall", 2), 1)
        self.assertGreater(p("hall", 4), p("hall", 1))
        self.assertEqual(p("hall", 100), p("hall", 4))
        self.assertEqual(p("street", 1), 0)
        model["rooms"]["hall"]["bias_db"] = 100
        self.assertEqual(p("hall", 1), 6)
        with self.assertRaises(ValueError):
            p("hall", float("nan"))

    def test_reject_leakage_and_bad_validation(self):
        self.pairs[-1]["source_id"] = "First"
        self.save()
        with self.assertRaisesRegex(ValueError, "shared"):
            learn.fit(self.path)
        self.pairs[-1]["source_id"] = "distinct"
        self.save()
        second = self.root / "second.json"
        second.write_bytes((self.root / "first.json").read_bytes())
        with self.assertRaisesRegex(ValueError, "shared"):
            learn.fit(self.path)
        second.write_text(json.dumps(dict(audio=dict(intervals=[interval(0, -2)]))))
        with self.assertRaisesRegex(ValueError, "Holdout error"):
            learn.fit(self.path)

    def test_reject_bad_windows(self):
        for key, value in (("rms_dbfs", None), ("rms_dbfs", -70), ("peak_dbfs", 0)):
            row = interval(0, 3)
            row["candidate"][key] = value
            (self.root / "second.json").write_text(json.dumps(dict(audio=dict(intervals=[row]))))
            with self.assertRaisesRegex(ValueError, "unclipped"):
                learn.fit(self.path)

    def test_require_alignment_and_covered_nonoverlapping_windows(self):
        self.pairs[1]["start_s"] = 0.7
        self.save()
        with self.assertRaisesRegex(ValueError, "Overlapping"):
            learn.fit(self.path)
        self.pairs[1]["start_s"] = 1
        self.pairs[-1]["distance_m"] = 8
        self.save()
        with self.assertRaisesRegex(ValueError, "outside"):
            learn.fit(self.path)
        self.path.write_text(json.dumps({"pairs": self.pairs}))
        with self.assertRaisesRegex(ValueError, "aligned_isolated_speech"):
            learn.fit(self.path)

    def test_cli_writes_once_and_load_checks_metrics(self):
        command = [sys.executable, str(SCRIPTS / "learn.py"), str(self.path), str(self.out)]
        subprocess.run(command, check=True, capture_output=True)
        model = learn.load_model(self.out)
        self.assertNotEqual(subprocess.run(command, capture_output=True).returncode, 0)
        self.assertEqual(learn.load_model(self.out), model)
        model["validation"]["corrected_mae_db"] = 99
        self.out.write_text(json.dumps(model))
        with self.assertRaises(ValueError):
            learn.load_model(self.out)


if __name__ == "__main__":
    unittest.main()
