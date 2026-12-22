"""Inspection of local fixtures. The soundtrack must keep the level of its source."""
import argparse
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from scipy.io import wavfile

SCRIPTS = Path(__file__).resolve().parents[1] / "skills" / "scene-aware-video" / "scripts"
sys.path.insert(0, str(SCRIPTS))
import media


class InspectTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def inspect(self, *gains):
        """Inspect a one-second clip with one channel of 200 Hz tone per gain."""
        tone = np.sin(2 * np.pi * 200 * np.arange(48000) / 48000)
        wavfile.write(self.root / "in.wav", 48000, np.int16(32767 * np.outer(tone, gains)))
        clip = self.root / "clip.mov"
        media.run("-f", "lavfi", "-i", "color=c=gray:s=64x64:d=1:r=10", "-i", str(self.root / "in.wav"),
                  "-c:v", "mpeg4", "-c:a", "pcm_s16le", str(clip))
        out = self.root / "samples"
        with contextlib.redirect_stdout(io.StringIO()):
            media.inspect(argparse.Namespace(input=clip, outdir=out, step=1, max_frames=5))
        report = json.loads((out / "report.json").read_text(encoding="utf-8"))
        return report["levels"][0]["peak_dbfs"], wavfile.read(out / "reference.wav")[1]

    def test_mono_keeps_its_level(self):
        peak, audio = self.inspect(.4)
        self.assertAlmostEqual(peak, -7.96, delta=.05)
        self.assertEqual(audio.ndim, 1)

    def test_stereo_keeps_level_and_sides(self):
        peak, audio = self.inspect(.4, .1)
        self.assertAlmostEqual(peak, -7.96, delta=.05)
        self.assertAlmostEqual(abs(audio[:, 0]).max() / abs(audio[:, 1]).max(), 4, delta=.05)

    def test_surround_becomes_stereo(self):
        self.assertEqual(self.inspect(.1, .1, .2, 0, .1, .1)[1].shape[1], 2)


if __name__ == "__main__":
    unittest.main()
