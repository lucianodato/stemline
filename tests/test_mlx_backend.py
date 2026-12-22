#!/usr/bin/env python3
"""Opt-in end-to-end Metal/MLX tests using the installed curated weights.

Run with:
    STEMLINE_RUN_MLX_TESTS=1 .venv/bin/python -m unittest tests.test_mlx_backend -v

By default checks the same data location as the plug-in
(~/Library/Application Support/Stemline/models) and skips missing models.
Use STEMLINE_TEST_DATA_DIR or STEMLINE_DATA_DIR to point elsewhere.
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WORKER = ROOT / "backend" / "stemline_worker.py"
PREFIX = "STEMLINE_EVENT "
CATALOG = json.loads((ROOT / "resources" / "models.json").read_text())
CONFIG_FILES = {
    "htdemucs_4_yaml": "htdemucs_4.yaml",
    "scnet_small_yaml": "scnet_small.yaml",
    "bs_roformer_vocals_yaml": "bs_roformer_vocals.yaml",
    "bs_roformer_4_yaml": "bs_roformer_4.yaml",
    "mdx23c_drumsep_yaml": "mdx23c_drumsep.yaml",
}
EXPECTED_STEMS = {
    "htdemucs-4": {"vocals", "drums", "bass", "other"},
    "scnet-small": {"vocals", "drums", "bass", "other"},
    "bs-roformer-vocals": {"vocals", "other"},
    "bs-roformer-4": {"vocals", "drums", "bass", "other"},
    "mdx23c-drumsep": {"kick", "snare", "toms", "hh", "ride", "crash"},
}
PYTHON_REFERENCE_ARCHITECTURES = {"htdemucs", "scnet", "bs_roformer"}


def candidate_data_roots() -> list[Path]:
    roots: list[Path] = []
    for variable in ("STEMLINE_TEST_DATA_DIR", "STEMLINE_DATA_DIR"):
        value = os.environ.get(variable)
        if value:
            roots.append(Path(value).expanduser())
    roots.append(Path.home() / "Library" / "Application Support" / "Stemline")
    roots.append(ROOT / ".test-data")
    return roots


@unittest.skipUnless(os.environ.get("STEMLINE_RUN_MLX_TESTS") == "1", "set STEMLINE_RUN_MLX_TESTS=1 for real Metal inference")
@unittest.skipUnless(platform.system() == "Darwin" and platform.machine() == "arm64", "Apple Silicon MLX target only")
class NativeMLXBackendTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        import numpy  # noqa: F401
        import soundfile  # noqa: F401

    def make_clip(self, directory: Path, frames: int = 44100) -> Path:
        import numpy as np
        import soundfile as sf

        sr = 44100
        t = np.arange(frames, dtype=np.float32) / sr
        left = 0.16 * np.sin(2 * np.pi * 110 * t) + 0.09 * np.sin(2 * np.pi * 440 * t)
        right = 0.16 * np.sin(2 * np.pi * 110 * t + 0.2) + 0.08 * np.sin(2 * np.pi * 660 * t)
        rng = np.random.default_rng(7)
        for i in range(4):
            start = int((0.12 + i * 0.23) * sr)
            length = int(0.035 * sr)
            if start + length < frames:
                hit = rng.normal(0, 1, length) * np.exp(-np.arange(length) / (0.009 * sr)) * 0.3
                left[start:start + length] += hit
                right[start:start + length] += hit
        path = directory / "synthetic.wav"
        sf.write(str(path), np.stack([left, right], axis=1), sr, subtype="FLOAT")
        return path

    def weight_file(self, model: dict) -> Path | None:
        # Also accept the workspace test cache used during development.
        for root in candidate_data_roots():
            path = root / "models" / model["id"] / model["weightFilename"]
            if path.is_file():
                return path
        return None

    def test_all_catalog_models_run_native_metal(self) -> None:
        fork = Path(os.environ.get("STEMLINE_MSST_PATH", ROOT / "vendor" / "Music-Source-Separation-Training"))
        self.assertTrue((fork / "utils" / "mlx_engine.py").is_file(), "MSST fork not bootstrapped")
        for model in CATALOG["models"]:
            with self.subTest(model=model["id"]):
                if model["architecture"] not in PYTHON_REFERENCE_ARCHITECTURES:
                    continue  # native-only architecture; covered by tests.test_native_mlx
                weights = self.weight_file(model)
                if weights is None:
                    self.skipTest(f"{model['id']} weights are not installed; download them in Stemline first")
                config = ROOT / "resources" / "configs" / CONFIG_FILES[model["configAsset"]]
                with tempfile.TemporaryDirectory(prefix=f"stemline-{model['id']}-") as temp:
                    job_dir = Path(temp) / "job"
                    job_dir.mkdir()
                    source_frames = 44100
                    target_sr = 48000
                    target_frames = round(source_frames * target_sr / 44100)
                    request = {
                        "jobId": f"test-{model['id']}",
                        "jobDir": str(job_dir),
                        "inputPath": str(self.make_clip(Path(temp), source_frames)),
                        "forkPath": str(fork),
                        "configPath": str(config),
                        "checkpointPath": str(weights),
                        "modelId": model["id"],
                        "modelName": model["name"],
                        "modelType": model["architecture"],
                        "outputSampleRate": target_sr,
                        "frameCount": target_frames,
                        "sourceFrameCount": source_frames,
                        "bigshifts": model["bigshifts"],
                    }
                    request_path = Path(temp) / "request.json"
                    request_path.write_text(json.dumps(request), encoding="utf-8")
                    started = time.monotonic()
                    completed = subprocess.run(
                        [sys.executable, str(WORKER), "--request", str(request_path)],
                        text=True,
                        capture_output=True,
                        timeout=300,
                        check=False,
                    )
                    elapsed = time.monotonic() - started
                    self.assertEqual(completed.returncode, 0, completed.stderr[-3000:])
                    events = [
                        json.loads(line[len(PREFIX):])
                        for line in completed.stdout.splitlines()
                        if line.startswith(PREFIX)
                    ]
                    self.assertTrue(any(event["type"] == "environment" and event.get("device") == "mlx-metal" for event in events))
                    self.assertTrue(any(event["type"] == "model_loaded" for event in events))
                    error_events = [event for event in events if event["type"] == "error"]
                    self.assertEqual(error_events, [])
                    waveform_events = [event for event in events if event["type"] == "waveform"]
                    source_events = [event for event in waveform_events if event["phase"] == "source"]
                    partial_events = [event for event in waveform_events if event["phase"] == "partial"]
                    self.assertEqual(len(source_events), 1)
                    self.assertGreaterEqual(len(partial_events), 1)
                    self.assertEqual(source_events[0]["bins"], 480)
                    self.assertEqual([lane["id"] for lane in source_events[0]["lanes"]], ["mix"])
                    # A single-target model (BS-RoFormer Vocals) predicts only
                    # 'vocals' during the forward pass; its complementary
                    # 'other' lane is computed from the final waveform later.
                    partial_lane_ids = {lane["id"] for lane in partial_events[-1]["lanes"]}
                    self.assertGreaterEqual(len(partial_lane_ids), 1)
                    self.assertLessEqual(partial_lane_ids, EXPECTED_STEMS[model["id"]])
                    self.assertAlmostEqual(float(partial_events[-1]["coveredFraction"]), 1.0, places=4)
                    for event in waveform_events:
                        for lane in event["lanes"]:
                            import base64

                            raw = np.frombuffer(base64.b64decode(lane["data"]), dtype=np.int8)
                            self.assertEqual(raw.size, event["bins"] * 2)
                            self.assertTrue(np.any(raw != 0), f"{model['id']} {lane['id']} waveform was empty")
                    fractions = [float(event["coveredFraction"]) for event in partial_events]
                    self.assertEqual(fractions, sorted(fractions), "waveform coverage should not move backwards")
                    progress = [float(event["progress"]) for event in events if event["type"] == "progress"]
                    self.assertGreaterEqual(len(progress), 4)
                    self.assertEqual(progress, sorted(progress), "progress should not move backwards")
                    self.assertTrue(any(event["type"] == "complete" and event["progress"] == 1.0 for event in events))
                    manifest_path = job_dir / "manifest.json"
                    self.assertTrue(manifest_path.is_file())
                    self.assertFalse((job_dir / "error.json").exists())
                    manifest = json.loads(manifest_path.read_text())
                    self.assertEqual(manifest["device"], "mlx-metal")
                    self.assertEqual(manifest["modelId"], model["id"])
                    self.assertEqual(manifest["modelType"], model["architecture"])
                    self.assertEqual(manifest["sampleRate"], target_sr)
                    self.assertEqual(manifest["frameCount"], target_frames)
                    self.assertEqual(manifest["sourceFrameCount"], source_frames)
                    self.assertTrue(manifest["resampledOutput"])
                    self.assertGreater(manifest["elapsedSeconds"], 0)
                    stem_ids = {stem["id"] for stem in manifest["stems"]}
                    self.assertEqual(stem_ids, EXPECTED_STEMS[model["id"]])
                    self.assertGreater(max(stem["peak"] for stem in manifest["stems"]), 1e-4, "all stems were silent")
                    import soundfile as sf

                    for stem in manifest["stems"]:
                        path = job_dir / stem["file"]
                        self.assertTrue(path.is_file())
                        info = sf.info(str(path))
                        self.assertEqual(info.format, "WAV")
                        self.assertEqual(info.subtype, "FLOAT")
                        self.assertEqual(info.samplerate, target_sr)
                        self.assertEqual(info.frames, target_frames)
                        self.assertEqual(info.channels, 2)
                    print(f"  {model['name']}: {elapsed:.1f}s wall, {manifest['elapsedSeconds']:.1f}s worker, stems={sorted(stem_ids)}")


if __name__ == "__main__":
    unittest.main()
