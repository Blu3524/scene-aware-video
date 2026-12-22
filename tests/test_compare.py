"""Regression fixtures synthesized locally. No stock clips or voice samples."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from scipy.io import wavfile

SCRIPTS = Path(__file__).resolve().parents[1] / "skills" / "scene-aware-video" / "scripts"
sys.path.insert(0, str(SCRIPTS))
import compare


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def tone(self, name, freq, amplitude):
        path = self.root / name
        time = np.arange(16000) / 16000
        wave = amplitude * np.sin(2 * np.pi * freq * time)
        wavfile.write(path, 16000, np.int16(np.r_[wave, np.zeros(8000)] * 32767))
        return path

    def test_levels_pitch_and_silence(self):
        ref = self.tone("speech.wav", 180, .4)
        take = self.tone("read.wav", 270, .2)
        report = compare.compare(ref, take, dialogue=True)
        json.dumps(report, allow_nan=False)
        self.assertEqual(report["picture"]["status"], "audio_only")
        first, second, last = report["audio"]["intervals"]
        self.assertAlmostEqual(first["delta_db"], -6.02, delta=.05)
        self.assertAlmostEqual(first["reference"]["peak_dbfs"], -7.96, delta=.05)
        self.assertAlmostEqual(second["delta_semitones"], 7.02, delta=.12)
        self.assertAlmostEqual(second["candidate"]["centroid_hz"], 270, delta=1)
        self.assertIsNone(last["delta_db"])
        self.assertIsNone(last["reference"]["f0_hz"])

    def test_mono_is_recognized_in_every_ffmpeg_wording(self):
        # FFmpeg names a WAV without a channel layout "mono" or "1 channels", depending on its version.
        line = "Stream #0:0: Audio: pcm_s16le ([1][0][0][0] / 0x0001), 16000 Hz, {}, s16, 256 kb/s"
        for layout, expected in [("mono", 1), ("1 channels", 1), ("stereo", 2), ("2 channels", 2),
                                 ("5.1(side)", 2), ("11 channels", 2)]:
            with self.subTest(layout=layout):
                self.assertEqual(compare.channel_count(line.format(layout)), expected)

    def test_noise_and_brief_frames(self):
        noise = np.random.default_rng(7).normal(0, .1, (24000, 1))
        self.assertIsNone(compare.stats(noise, True)["f0_hz"])
        self.assertNotIn("f0_hz", compare.stats(noise[:1], False))
        self.assertIsNone(compare.stats(noise[:2], True)["f0_hz"])

    def test_stereo_reveals_balance_and_polarity(self):
        wave = np.sin(2 * np.pi * 200 * np.arange(24000) / 48000)
        stats = compare.stats(np.column_stack((wave, -.5 * wave)), False)
        self.assertAlmostEqual(stats["lr_balance"], -.6)
        self.assertAlmostEqual(stats["lr_correlation"], -1)

    def test_picture_alignment_and_absent_audio(self):
        ref, shifted = self.root / "ref.mp4", self.root / "shift.mp4"
        # One unique solid brightness per sample. Delay the candidate by one frame.
        levels = [16, 200, 100, 60, 170, 20]
        for path, values in [(ref, levels), (shifted, [16] + levels[:-1])]:
            raw = b"".join(bytes([n]) * 128 * 96 for n in values)
            subprocess.run([compare.executable(), "-v", "error", "-nostdin", "-f", "rawvideo",
                            "-pix_fmt", "gray", "-s", "128x96", "-r", "2", "-i", "pipe:0",
                            "-c:v", "mpeg4", str(path)], input=raw, check=True)
        identical = compare.compare(ref, ref)
        self.assertEqual(identical["picture"]["summary"]["mean_ssim"], 1)
        self.assertFalse(identical["picture"]["summary"]["alignment_review"])
        self.assertEqual(identical["audio"]["status"], "no_audio")
        different = compare.compare(ref, shifted)
        summary = different["picture"]["summary"]
        self.assertTrue(summary["alignment_review"])
        self.assertEqual(summary["candidate_lag_s_hint"], .5)
        self.assertGreater(summary["rgb_mae"], .1)
        self.assertGreater(summary["motion_mae"], .01)


if __name__ == "__main__":
    unittest.main()
