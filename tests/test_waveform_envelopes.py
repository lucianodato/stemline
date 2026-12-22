#!/usr/bin/env python3
"""Fast checks for the compact live waveform-envelope encoding."""

from __future__ import annotations

import base64
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
import stemline_worker as worker  # noqa: E402


def decode(lane: dict, bins: int) -> np.ndarray:
    raw = np.frombuffer(base64.b64decode(lane["data"]), dtype=np.int8)
    return raw.reshape(bins, 2).astype(np.int16)


class WaveformEnvelopeTests(unittest.TestCase):
    def test_interleaved_min_max_and_peak_normalization(self) -> None:
        x = np.zeros((2, 1000), dtype=np.float32)
        x[0, 250:500] = 1.0
        x[1, 250:500] = -0.5
        x[0, 900:] = -0.25
        lanes = worker._peak_envelope_lanes({"vocals": x}, 10, 1000)
        self.assertEqual(lanes[0]["id"], "vocals")
        pairs = decode(lanes[0], 10)
        self.assertEqual(pairs.shape, (10, 2))
        self.assertEqual(pairs[2, 0], -64)   # -0.5 / 1.0 * 127
        self.assertEqual(pairs[2, 1], 127)   # +1.0
        self.assertEqual(pairs[9, 0], -32)   # -0.25
        self.assertEqual(pairs[9, 1], 0)
        self.assertTrue(np.all(pairs[:2] == 0))
        self.assertTrue(np.all(pairs[5:9] == 0))

    def test_partial_coverage_never_paints_unprocessed_bins(self) -> None:
        x = np.ones((2, 1000), dtype=np.float32)
        bins = 10
        lanes = worker._peak_envelope_lanes({"drums": x}, bins, 1000, covered_samples=425)
        pairs = decode(lanes[0], bins)
        self.assertTrue(np.all(pairs[:4] == 127))  # bins ending at 400 are complete
        self.assertEqual(tuple(pairs[4]), (0, 0))  # partially covered bin is held back
        self.assertTrue(np.all(pairs[5:] == 0))

    def test_silence_and_multichannel_extrema(self) -> None:
        silence = worker._peak_envelope_lanes({"bass": np.zeros((2, 480), dtype=np.float32)}, 8, 480)
        self.assertTrue(np.all(decode(silence[0], 8) == 0))
        stereo = np.zeros((2, 480), dtype=np.float32)
        stereo[0] = np.linspace(-1.0, 1.0, 480, dtype=np.float32)
        stereo[1] = np.linspace(-0.2, 0.3, 480, dtype=np.float32)
        pairs = decode(worker._peak_envelope_lanes({"other": stereo}, 8, 480)[0], 8)
        self.assertEqual(int(pairs[:, 0].min()), -127)
        self.assertEqual(int(pairs[:, 1].max()), 127)
        self.assertTrue(np.all(pairs[:, 0] <= pairs[:, 1]))

    def test_all_catalog_stems_have_distinct_waveform_colours(self) -> None:
        # Mirrors the wrapper mapping in StemlineEditor.cpp: source is neutral,
        # every canonical predicted stem uses its channel-strip colour.
        ui_source = (ROOT / "Source" / "UI" / "StemlineEditor.cpp").read_text()
        self.assertIn('if (id == "mix")', ui_source)
        self.assertIn("return stemColour (id);", ui_source)
        for color in ("0xffdd7c76", "0xffd6ab62", "0xff62b89d", "0xff8d9bd1",
                      "0xffe28b5b", "0xffe8c66a", "0xffb48bd8", "0xff5fc7c0", "0xffa7c46b", "0xff6caee8",
                      "0xff74c9b5", "0xffb893d9", "0xff9ed07e", "0xffa594ab"):
            self.assertIn(color, ui_source)


if __name__ == "__main__":
    unittest.main()
