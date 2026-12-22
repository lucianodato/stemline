#!/usr/bin/env python3
"""Opt-in native C++ MLX parity check (no Python/Torch in the inference path)."""
from __future__ import annotations

import os
import base64
import hashlib
import json
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf
import librosa

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / ".test-data" / "native"
RUN = os.environ.get("STEMLINE_RUN_NATIVE_MLX_TESTS") == "1"


@unittest.skipUnless(RUN and (DATA / "bs-roformer.safetensors").exists(), "native weights/reference fixture not prepared")
class NativeMlxBsRoformerTests(unittest.TestCase):
    def test_bs_roformer_matches_reference_without_python_worker(self) -> None:
        binary = ROOT / "build" / "native" / "bin" / "stemline-mlx-native"
        output = DATA / "bs-real-native-test.f32"
        result = subprocess.run([
            str(binary), "--bs-forward", str(DATA / "bs-roformer.safetensors"),
            str(DATA / "bs-real-input.f32"), "44100", str(output),
        ], capture_output=True, text=True, timeout=90)
        self.assertEqual(result.returncode, 0, result.stderr)
        ref = np.fromfile(DATA / "bs-real-ref.f32", dtype=np.float32)
        native = np.fromfile(output, dtype=np.float32)
        self.assertEqual(ref.shape, native.shape)
        self.assertEqual(ref.shape, (2 * 44100,))
        self.assertTrue(np.isfinite(native).all())
        relative_rms = float(np.sqrt(np.mean((ref - native) ** 2)) / np.sqrt(np.mean(ref ** 2)))
        correlation = float(np.corrcoef(ref, native)[0, 1])
        self.assertLess(relative_rms, 1e-4)
        self.assertGreater(correlation, 0.99999)

    @unittest.skipUnless((DATA / "bs-separate-ref.f32").exists(), "chunked separation reference fixture not prepared")
    def test_padded_chunk_and_overlap_orchestration(self) -> None:
        binary = ROOT / "build" / "native" / "bin" / "stemline-mlx-native"
        output = DATA / "bs-separate-native-test.f32"
        result = subprocess.run([
            str(binary), "--bs-separate", str(DATA / "bs-roformer.safetensors"),
            str(DATA / "bs-real-input.f32"), "44100", str(output),
        ], capture_output=True, text=True, timeout=120)
        self.assertEqual(result.returncode, 0, result.stderr)
        ref = np.fromfile(DATA / "bs-separate-ref.f32", dtype=np.float32)
        native = np.fromfile(output, dtype=np.float32)
        self.assertEqual(ref.shape, native.shape)
        self.assertEqual(ref.shape, (2 * 44100,))
        self.assertTrue(np.isfinite(native).all())
        relative_rms = float(np.sqrt(np.mean((ref - native) ** 2)) / np.sqrt(np.mean(ref ** 2)))
        correlation = float(np.corrcoef(ref, native)[0, 1])
        self.assertLess(relative_rms, 5e-3)
        self.assertGreater(correlation, 0.9999)

    def test_native_job_events_manifest_and_stems(self) -> None:
        binary = ROOT / "build" / "native" / "bin" / "stemline-mlx-native"
        with tempfile.TemporaryDirectory() as temporary:
            job = Path(temporary) / "job"
            result = subprocess.run([
                str(binary), "--bs-job", str(DATA / "bs-roformer.safetensors"),
                str(DATA / "bs-real-input.wav"), str(job), "48000", "48000", "BS-RoFormer Vocals",
            ], capture_output=True, text=True, timeout=120)
            self.assertEqual(result.returncode, 0, result.stderr)
            manifest = json.loads((job / "manifest.json").read_text())
            self.assertTrue(manifest["nativeHelper"])
            self.assertEqual(manifest["workerVersion"], "0.4.0-native")
            self.assertEqual(manifest["modelType"], "bs_roformer")
            self.assertEqual(manifest["device"], "mlx-metal")
            self.assertEqual((manifest["sourceSampleRate"], manifest["sourceFrameCount"]), (44100, 44100))
            self.assertEqual((manifest["modelSampleRate"], manifest["sampleRate"], manifest["frameCount"]), (44100, 48000, 48000))
            self.assertTrue(manifest["resampledOutput"])
            self.assertEqual([stem["id"] for stem in manifest["stems"]], ["vocals", "other"])
            for stem in manifest["stems"]:
                audio, rate = sf.read(job / stem["file"], dtype="float32", always_2d=True)
                self.assertEqual((audio.shape, rate), ((48000, 2), 48000))
                self.assertTrue(np.isfinite(audio).all())
                self.assertAlmostEqual(float(np.max(np.abs(audio))), float(stem["peak"]), places=6)
            events = [json.loads(line[len("STEMLINE_EVENT "):]) for line in result.stdout.splitlines() if line.startswith("STEMLINE_EVENT ")]
            self.assertEqual(events[0]["type"], "environment")
            waveforms = [event for event in events if event["type"] == "waveform"]
            self.assertEqual([event["phase"] for event in waveforms], ["source", "partial"])
            self.assertEqual(waveforms[0]["lanes"][0]["id"], "mix")
            self.assertEqual(waveforms[1]["lanes"][0]["id"], "vocals")
            for event in waveforms:
                raw = np.frombuffer(base64.b64decode(event["lanes"][0]["data"]), dtype=np.int8).reshape(480, 2)
                self.assertTrue((raw[:, 0] <= raw[:, 1]).all())
                self.assertTrue(np.any(raw != 0))
            progress = [float(event["progress"]) for event in events if event["type"] == "progress"]
            self.assertEqual(progress, sorted(progress))
            self.assertEqual((progress[0], progress[-1]), (0.12, 0.92))
            self.assertTrue(any("chunk 1 of 1" in event["message"] for event in events if event["type"] == "progress"))
            self.assertEqual([event["type"] for event in events if event["type"] in ("stem", "complete")], ["stem", "stem", "complete"])

    def test_native_job_converts_non_model_rate_source(self) -> None:
        binary = ROOT / "build" / "native" / "bin" / "stemline-mlx-native"
        source, rate = sf.read(DATA / "bs-real-input.wav", dtype="float32", always_2d=True)
        self.assertEqual(rate, 44100)
        converted = librosa.resample(source.T, orig_sr=44100, target_sr=48000, res_type="soxr_hq")[:, :48000].astype(np.float32).T
        with tempfile.TemporaryDirectory() as temporary:
            source48 = Path(temporary) / "source48.wav"
            job = Path(temporary) / "job"
            sf.write(source48, converted, 48000, subtype="FLOAT", format="WAV")
            result = subprocess.run([
                str(binary), "--bs-job", str(DATA / "bs-roformer.safetensors"),
                str(source48), str(job), "48000", "48000", "BS-RoFormer Vocals",
            ], capture_output=True, text=True, timeout=120)
            self.assertEqual(result.returncode, 0, result.stderr)
            manifest = json.loads((job / "manifest.json").read_text())
            self.assertEqual((manifest["sourceSampleRate"], manifest["sourceFrameCount"]), (48000, 48000))
            self.assertEqual((manifest["modelSampleRate"], manifest["sampleRate"], manifest["frameCount"]), (44100, 48000, 48000))
            self.assertTrue(manifest["resampledOutput"])
            events = [json.loads(line[len("STEMLINE_EVENT "):]) for line in result.stdout.splitlines() if line.startswith("STEMLINE_EVENT ")]
            loading = [event for event in events if event["type"] == "progress" and event["stage"] == "loading_audio"]
            self.assertEqual(len(loading), 1)
            self.assertEqual(loading[0]["progress"], 0.03)
            self.assertIn("44.1 kHz", loading[0]["message"])
            self.assertEqual([event["phase"] for event in events if event["type"] == "waveform"], ["source", "partial"])
            for stem in manifest["stems"]:
                audio, outputRate = sf.read(job / stem["file"], dtype="float32", always_2d=True)
                self.assertEqual((audio.shape, outputRate), ((48000, 2), 48000))
                self.assertTrue(np.isfinite(audio).all())


@unittest.skipUnless(RUN and (DATA / "bs-roformer-4.safetensors").exists(), "four-stem BS-RoFormer weights not prepared")
class NativeMlxBsRoformerFourStemTests(unittest.TestCase):
    """The shared BS-RoFormer graph parameterised for the MUSDB four-stem checkpoint."""

    BINARY = ROOT / "build" / "native" / "bin" / "stemline-mlx-native"
    WEIGHTS = DATA / "bs-roformer-4.safetensors"
    MASK_ORDER = ["drums", "bass", "other", "vocals"]
    CANONICAL_ORDER = ["vocals", "drums", "bass", "other"]

    @staticmethod
    def relative_rms(reference: np.ndarray, actual: np.ndarray) -> float:
        difference = reference.astype(np.float64) - actual.astype(np.float64)
        return float(np.sqrt(np.mean(difference ** 2)) / np.sqrt(np.mean(reference.astype(np.float64) ** 2)))

    @unittest.skipUnless((DATA / "bs4-forward-ref.f32").exists(), "four-stem forward reference not prepared")
    def test_four_stem_forward_matches_python_mlx(self) -> None:
        output = DATA / "bs4-native-forward-test.f32"
        result = subprocess.run([
            str(self.BINARY), "--bs-forward", str(self.WEIGHTS),
            str(DATA / "bs-real-input.f32"), "44100", str(output),
        ], capture_output=True, text=True, timeout=180)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("[4,2,44100]", result.stdout)
        reference = np.fromfile(DATA / "bs4-forward-ref.f32", dtype=np.float32).reshape(4, 2, 44100)
        native = np.fromfile(output, dtype=np.float32).reshape(reference.shape)
        self.assertTrue(np.isfinite(native).all())
        # Native MLX and the fork's Python MLX graph both use float16 weights;
        # small differences come from kernel accumulation order.
        self.assertLess(self.relative_rms(reference, native), 5e-4)
        self.assertLess(float(np.max(np.abs(reference - native))), 5e-4)
        for index, name in enumerate(self.MASK_ORDER):
            with self.subTest(stem=name):
                correlation = float(np.corrcoef(reference[index].ravel(), native[index].ravel())[0, 1])
                self.assertGreater(correlation, 0.99999)
                self.assertGreater(float(np.sqrt(np.mean(native[index] ** 2))), 1e-5)

    @unittest.skipUnless((DATA / "bs4-separate-ref.f32").exists(), "four-stem separation reference not prepared")
    def test_four_stem_separation_matches_python_demix(self) -> None:
        output = DATA / "bs4-native-separate-test.f32"
        result = subprocess.run([
            str(self.BINARY), "--bs-separate", str(self.WEIGHTS),
            str(DATA / "bs-real-input.f32"), "44100", str(output),
        ], capture_output=True, text=True, timeout=180)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("[4,2,44100]", result.stdout)
        reference = np.fromfile(DATA / "bs4-separate-ref.f32", dtype=np.float32).reshape(4, 2, 44100)
        native = np.fromfile(output, dtype=np.float32).reshape(reference.shape)
        self.assertTrue(np.isfinite(native).all())
        self.assertLess(self.relative_rms(reference, native), 1e-3)
        self.assertLess(float(np.max(np.abs(reference - native))), 5e-4)
        for index, name in enumerate(self.MASK_ORDER):
            with self.subTest(stem=name):
                correlation = float(np.corrcoef(reference[index].ravel(), native[index].ravel())[0, 1])
                self.assertGreater(correlation, 0.99999)

    @unittest.skipUnless((DATA / "bs4-overlap-ref.f32").exists() and (DATA / "bs4-overlap-input.f32").exists(),
                         "four-stem multi-chunk overlap reference not prepared")
    def test_four_stem_overlap_chunks_match_python_demix(self) -> None:
        frames = 661500
        output = DATA / "bs4-native-overlap-test.f32"
        result = subprocess.run([
            str(self.BINARY), "--bs-separate", str(self.WEIGHTS),
            str(DATA / "bs4-overlap-input.f32"), str(frames), str(output),
        ], capture_output=True, text=True, timeout=300)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("[native] completed chunk 4", result.stderr)
        reference = np.fromfile(DATA / "bs4-overlap-ref.f32", dtype=np.float32).reshape(4, 2, frames)
        native = np.fromfile(output, dtype=np.float32).reshape(reference.shape)
        self.assertTrue(np.isfinite(native).all())
        self.assertLess(self.relative_rms(reference, native), 2e-3)
        for index, name in enumerate(self.MASK_ORDER):
            with self.subTest(stem=name):
                correlation = float(np.corrcoef(reference[index].ravel(), native[index].ravel())[0, 1])
                self.assertGreater(correlation, 0.9999)

    def test_four_stem_job_events_manifest_and_stems(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            job = Path(temporary) / "job"
            result = subprocess.run([
                str(self.BINARY), "--bs-job", str(self.WEIGHTS),
                str(DATA / "bs-real-input.wav"), str(job), "48000", "48000", "BS-RoFormer 4-Stem", "bs-roformer-4",
            ], capture_output=True, text=True, timeout=180)
            self.assertEqual(result.returncode, 0, result.stderr)
            manifest = json.loads((job / "manifest.json").read_text())
            self.assertTrue(manifest["nativeHelper"])
            self.assertEqual(manifest["workerVersion"], "0.4.0-native")
            self.assertEqual(manifest["modelId"], "bs-roformer-4")
            self.assertEqual(manifest["modelName"], "BS-RoFormer 4-Stem")
            self.assertEqual(manifest["modelType"], "bs_roformer")
            self.assertEqual(manifest["device"], "mlx-metal")
            self.assertEqual((manifest["sourceSampleRate"], manifest["sourceFrameCount"]), (44100, 44100))
            self.assertEqual((manifest["modelSampleRate"], manifest["sampleRate"], manifest["frameCount"]), (44100, 48000, 48000))
            self.assertTrue(manifest["resampledOutput"])
            self.assertEqual([stem["id"] for stem in manifest["stems"]], self.CANONICAL_ORDER)
            self.assertEqual([stem["label"] for stem in manifest["stems"]], ["Vocals", "Drums", "Bass", "Other"])
            for stem in manifest["stems"]:
                audio, rate = sf.read(job / stem["file"], dtype="float32", always_2d=True)
                self.assertEqual((audio.shape, rate), ((48000, 2), 48000))
                self.assertTrue(np.isfinite(audio).all())
                self.assertAlmostEqual(float(np.max(np.abs(audio))), float(stem["peak"]), places=6)
            events = [json.loads(line[len("STEMLINE_EVENT "):]) for line in result.stdout.splitlines() if line.startswith("STEMLINE_EVENT ")]
            self.assertEqual(events[0]["type"], "environment")
            waveforms = [event for event in events if event["type"] == "waveform"]
            self.assertEqual([event["phase"] for event in waveforms], ["source", "partial"])
            self.assertEqual([lane["id"] for lane in waveforms[0]["lanes"]], ["mix"])
            self.assertEqual([lane["id"] for lane in waveforms[1]["lanes"]], self.MASK_ORDER)
            for event in waveforms:
                for lane in event["lanes"]:
                    raw = np.frombuffer(base64.b64decode(lane["data"]), dtype=np.int8).reshape(480, 2)
                    self.assertTrue((raw[:, 0] <= raw[:, 1]).all())
                    self.assertTrue(np.any(raw != 0), lane["id"])
            progress = [float(event["progress"]) for event in events if event["type"] == "progress"]
            self.assertEqual(progress, sorted(progress))
            self.assertEqual((progress[0], progress[-1]), (0.12, 0.92))
            self.assertTrue(any("chunk 1 of 1" in event["message"] for event in events if event["type"] == "progress"))
            self.assertEqual([event["type"] for event in events if event["type"] in ("stem", "complete")],
                             ["stem", "stem", "stem", "stem", "complete"])
            self.assertEqual([event["id"] for event in events if event["type"] == "stem"], self.CANONICAL_ORDER)
            self.assertEqual(events[-1]["stems"], 4)

    @unittest.skipUnless((DATA / "bs4-separate-ref.f32").exists(), "four-stem separation reference not prepared")
    def test_four_stem_job_preserves_named_stem_identity(self) -> None:
        # At model rate no resampling is involved, so each named WAV must match
        # the corresponding Python MLX mask-estimator output (order: drums,
        # bass, other, vocals).
        reference = np.fromfile(DATA / "bs4-separate-ref.f32", dtype=np.float32).reshape(4, 2, 44100)
        with tempfile.TemporaryDirectory() as temporary:
            job = Path(temporary) / "job"
            result = subprocess.run([
                str(self.BINARY), "--bs-job", str(self.WEIGHTS),
                str(DATA / "bs-real-input.wav"), str(job), "44100", "44100", "BS-RoFormer 4-Stem", "bs-roformer-4",
            ], capture_output=True, text=True, timeout=180)
            self.assertEqual(result.returncode, 0, result.stderr)
            manifest = json.loads((job / "manifest.json").read_text())
            self.assertEqual([stem["id"] for stem in manifest["stems"]], self.CANONICAL_ORDER)
            self.assertFalse(manifest["resampledOutput"])
            for stem in manifest["stems"]:
                audio, rate = sf.read(job / stem["file"], dtype="float32", always_2d=True)
                self.assertEqual((audio.shape, rate), ((44100, 2), 44100))
                expected = reference[self.MASK_ORDER.index(stem["id"])].T
                # The synthetic clip's vocal stem is almost silent, so judge
                # it by absolute error and correlation as well as relative RMS.
                self.assertLess(self.relative_rms(expected, audio), 3e-3, stem["id"])
                self.assertLess(float(np.max(np.abs(expected - audio))), 5e-4, stem["id"])
                self.assertGreater(float(np.corrcoef(expected.ravel(), audio.ravel())[0, 1]), 0.9999, stem["id"])


@unittest.skipUnless(RUN and (DATA / "mdx23c-drumsep.safetensors").exists(), "MDX23C DrumSep native weights not prepared")
class NativeMlxMdx23cTests(unittest.TestCase):
    """Native C++ MLX TFC_TDF_net v3 (MDX23C) parity for the six-stem DrumSep model."""

    BINARY = ROOT / "build" / "native" / "bin" / "stemline-mlx-mdx23c"
    WEIGHTS = DATA / "mdx23c-drumsep.safetensors"
    STEMS = ["kick", "snare", "toms", "hh", "ride", "crash"]
    LABELS = ["Kick", "Snare", "Toms", "Hi-Hat", "Ride", "Crash"]

    @staticmethod
    def relative_rms(reference: np.ndarray, actual: np.ndarray) -> float:
        difference = reference.astype(np.float64) - actual.astype(np.float64)
        return float(np.sqrt(np.mean(difference ** 2)) / np.sqrt(np.mean(reference.astype(np.float64) ** 2)))

    def assert_stem_parity(self, reference: np.ndarray, native: np.ndarray) -> None:
        self.assertEqual(reference.shape, native.shape)
        self.assertTrue(np.isfinite(native).all())
        self.assertLess(self.relative_rms(reference, native), 1e-5)
        self.assertLess(float(np.max(np.abs(reference.astype(np.float64) - native.astype(np.float64)))), 1e-5)
        for index, name in enumerate(self.STEMS):
            with self.subTest(stem=name):
                correlation = float(np.corrcoef(reference[index].ravel(), native[index].ravel())[0, 1])
                self.assertGreater(correlation, 0.999999)
                self.assertGreater(float(np.sqrt(np.mean(native[index].astype(np.float64) ** 2))), 1e-5)

    @unittest.skipUnless((DATA / "mdx23c-chunk-ref.f32").exists() and (DATA / "mdx23c-chunk-input.f32").exists(),
                         "MDX23C one-chunk reference not prepared")
    def test_mdx23c_forward_matches_pytorch_reference(self) -> None:
        output = DATA / "mdx23c-native-forward-test.f32"
        result = subprocess.run([
            str(self.BINARY), "--mdx-forward", str(self.WEIGHTS),
            str(DATA / "mdx23c-chunk-input.f32"), "130560", str(output),
        ], capture_output=True, text=True, timeout=180)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("[1,6,2,130560]", result.stdout)
        reference = np.fromfile(DATA / "mdx23c-chunk-ref.f32", dtype=np.float32).reshape(6, 2, 130560)
        native = np.fromfile(output, dtype=np.float32).reshape(reference.shape)
        self.assert_stem_parity(reference, native)

    @unittest.skipUnless((DATA / "mdx23c-separate-1s-ref.f32").exists(), "MDX23C short-clip reference not prepared")
    def test_mdx23c_short_clip_separation_matches_pytorch_demix(self) -> None:
        output = DATA / "mdx23c-native-separate-1s-test.f32"
        result = subprocess.run([
            str(self.BINARY), "--mdx-separate", str(self.WEIGHTS),
            str(DATA / "bs-real-input.f32"), "44100", str(output),
        ], capture_output=True, text=True, timeout=180)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("[6,2,44100]", result.stdout)
        self.assertIn("[native] completed chunk 1 at 32640", result.stderr)
        self.assertNotIn("completed chunk 2", result.stderr)
        reference = np.fromfile(DATA / "mdx23c-separate-1s-ref.f32", dtype=np.float32).reshape(6, 2, 44100)
        native = np.fromfile(output, dtype=np.float32).reshape(reference.shape)
        self.assert_stem_parity(reference, native)

    @unittest.skipUnless((DATA / "mdx23c-mix-5s-ref.f32").exists() and (DATA / "mdx23c-mix-5s-input.f32").exists(),
                         "MDX23C five-second overlap-add reference not prepared")
    def test_mdx23c_reflected_mix_overlap_add_matches_pytorch_demix(self) -> None:
        output = DATA / "mdx23c-native-mix-5s-test.f32"
        result = subprocess.run([
            str(self.BINARY), "--mdx-separate", str(self.WEIGHTS),
            str(DATA / "mdx23c-mix-5s-input.f32"), "220500", str(output),
        ], capture_output=True, text=True, timeout=300)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("[6,2,220500]", result.stdout)
        completed = [line for line in result.stderr.splitlines() if "completed chunk" in line]
        self.assertEqual(len(completed), 13)
        self.assertIn("[native] completed chunk 12 at 391680", result.stderr)
        reference = np.fromfile(DATA / "mdx23c-mix-5s-ref.f32", dtype=np.float32).reshape(6, 2, 220500)
        native = np.fromfile(output, dtype=np.float32).reshape(reference.shape)
        self.assert_stem_parity(reference, native)

    def test_mdx23c_job_events_manifest_and_six_stems(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            job = Path(temporary) / "job"
            result = subprocess.run([
                str(self.BINARY), "--mdx-job", str(self.WEIGHTS),
                str(DATA / "bs-real-input.wav"), str(job), "48000", "48000", "MDX23C DrumSep", "mdx23c-drumsep",
            ], capture_output=True, text=True, timeout=180)
            self.assertEqual(result.returncode, 0, result.stderr)
            manifest = json.loads((job / "manifest.json").read_text())
            self.assertTrue(manifest["nativeHelper"])
            self.assertEqual(manifest["workerVersion"], "0.4.0-native")
            self.assertEqual(manifest["modelId"], "mdx23c-drumsep")
            self.assertEqual(manifest["modelName"], "MDX23C DrumSep")
            self.assertEqual(manifest["modelType"], "mdx23c")
            self.assertEqual(manifest["device"], "mlx-metal")
            self.assertEqual((manifest["sourceSampleRate"], manifest["sourceFrameCount"]), (44100, 44100))
            self.assertEqual((manifest["modelSampleRate"], manifest["sampleRate"], manifest["frameCount"]), (44100, 48000, 48000))
            self.assertTrue(manifest["resampledOutput"])
            self.assertEqual([stem["id"] for stem in manifest["stems"]], self.STEMS)
            self.assertEqual([stem["label"] for stem in manifest["stems"]], self.LABELS)
            for stem in manifest["stems"]:
                audio, rate = sf.read(job / stem["file"], dtype="float32", always_2d=True)
                self.assertEqual((audio.shape, rate), ((48000, 2), 48000))
                self.assertTrue(np.isfinite(audio).all())
                self.assertAlmostEqual(float(np.max(np.abs(audio))), float(stem["peak"]), places=6)
            events = [json.loads(line[len("STEMLINE_EVENT "):]) for line in result.stdout.splitlines() if line.startswith("STEMLINE_EVENT ")]
            self.assertEqual(events[0]["type"], "environment")
            waveforms = [event for event in events if event["type"] == "waveform"]
            self.assertEqual([event["phase"] for event in waveforms], ["source", "partial", "partial"])
            self.assertEqual([lane["id"] for lane in waveforms[0]["lanes"]], ["mix"])
            for event in waveforms[1:]:
                self.assertEqual([lane["id"] for lane in event["lanes"]], self.STEMS)
                for lane in event["lanes"]:
                    raw = np.frombuffer(base64.b64decode(lane["data"]), dtype=np.int8).reshape(480, 2)
                    self.assertTrue((raw[:, 0] <= raw[:, 1]).all())
                    self.assertTrue(np.any(raw != 0), lane["id"])
            fractions = [float(event["coveredFraction"]) for event in waveforms[1:]]
            self.assertEqual(fractions, sorted(fractions))
            self.assertAlmostEqual(fractions[-1], 1.0, places=4)
            progress = [float(event["progress"]) for event in events if event["type"] == "progress"]
            self.assertEqual(progress, sorted(progress))
            self.assertEqual((progress[0], progress[-1]), (0.12, 0.92))
            self.assertTrue(any("chunk 1 of 2" in event["message"] for event in events if event["type"] == "progress"))
            self.assertTrue(any("chunk 2 of 2" in event["message"] for event in events if event["type"] == "progress"))
            self.assertEqual([event["type"] for event in events if event["type"] in ("stem", "complete")],
                             ["stem"] * 6 + ["complete"])
            self.assertEqual([event["id"] for event in events if event["type"] == "stem"], self.STEMS)
            self.assertEqual(events[-1]["stems"], 6)

    @unittest.skipUnless((DATA / "mdx23c-mix-5s-ref.f32").exists(), "MDX23C five-second reference not prepared")
    def test_mdx23c_job_model_rate_stems_match_named_pytorch_outputs(self) -> None:
        reference = np.fromfile(DATA / "mdx23c-mix-5s-ref.f32", dtype=np.float32).reshape(6, 2, 220500)
        with tempfile.TemporaryDirectory() as temporary:
            job = Path(temporary) / "job"
            result = subprocess.run([
                str(self.BINARY), "--mdx-job", str(self.WEIGHTS),
                str(ROOT / ".test-data" / "audio" / "synthetic-mix.wav"), str(job), "44100", "220500",
                "MDX23C DrumSep", "mdx23c-drumsep",
            ], capture_output=True, text=True, timeout=300)
            self.assertEqual(result.returncode, 0, result.stderr)
            manifest = json.loads((job / "manifest.json").read_text())
            self.assertEqual([stem["id"] for stem in manifest["stems"]], self.STEMS)
            self.assertEqual([stem["label"] for stem in manifest["stems"]], self.LABELS)
            self.assertFalse(manifest["resampledOutput"])
            for index, stem in enumerate(manifest["stems"]):
                audio, rate = sf.read(job / stem["file"], dtype="float32", always_2d=True)
                self.assertEqual((audio.shape, rate), ((220500, 2), 44100))
                expected = reference[index].T
                self.assertLess(self.relative_rms(expected, audio), 1e-5, stem["id"])
                self.assertLess(float(np.max(np.abs(expected.astype(np.float64) - audio.astype(np.float64)))), 1e-5, stem["id"])
                self.assertGreater(float(np.corrcoef(expected.ravel(), audio.ravel())[0, 1]), 0.999999, stem["id"])


@unittest.skipUnless(RUN and (DATA / "bs-real-input.f32").exists(), "native fixture not prepared")
class NativeMlxScnetPrimitiveTests(unittest.TestCase):
    def test_normalized_stft_istft_roundtrip(self) -> None:
        binary = ROOT / "build" / "native" / "bin" / "stemline-mlx-scnet"
        output = DATA / "scnet-roundtrip-test.f32"
        result = subprocess.run([str(binary), "--roundtrip", str(DATA / "bs-real-input.f32"), "44100", "2", str(output)], capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)
        original = np.fromfile(DATA / "bs-real-input.f32", dtype=np.float32).reshape(2, -1)
        reconstructed = np.fromfile(output, dtype=np.float32).reshape(-1, 2).T
        relative = float(np.sqrt(np.mean((original - reconstructed) ** 2)) / np.sqrt(np.mean(original ** 2)))
        self.assertLess(relative, 1e-5)

    def test_orthogonal_fft_feature_roundtrip(self) -> None:
        binary = ROOT / "build" / "native" / "bin" / "stemline-mlx-scnet"
        output = DATA / "scnet-features-test.f32"
        result = subprocess.run([str(binary), "--features", str(DATA / "bs-real-input.f32"), "44100", "2", str(output)], capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)
        original = np.fromfile(DATA / "bs-real-input.f32", dtype=np.float32).reshape(2, -1)
        reconstructed = np.fromfile(output, dtype=np.float32).reshape(-1, 2).T
        relative = float(np.sqrt(np.mean((original - reconstructed) ** 2)) / np.sqrt(np.mean(original ** 2)))
        self.assertLess(relative, 1e-5)


@unittest.skipUnless(RUN and (DATA / "scnet-small.safetensors").exists(), "converted SCNet weights not prepared")
class NativeScnetWeightFixtureTests(unittest.TestCase):
    def test_converted_weights_include_all_float16_parameter_groups(self) -> None:
        path = DATA / "scnet-small.safetensors"
        with path.open("rb") as handle:
            length = struct.unpack("<Q", handle.read(8))[0]
            header = json.loads(handle.read(length))
        header.pop("__metadata__", None)
        self.assertEqual(len(header), 348)
        self.assertEqual({value["dtype"] for value in header.values()}, {"F16", "F32"})
        self.assertEqual(sum(value["dtype"] == "F16" for value in header.values()), 324)
        self.assertEqual(sum(value["dtype"] == "F32" for value in header.values()), 24)
        prefixes = {name.split(".")[0] for name in header}
        self.assertEqual(prefixes, {"encoder", "decoder", "separation_net"})
        self.assertEqual(sum(name.startswith("decoder.") for name in header), 24)
        self.assertEqual(max(value["data_offsets"][1] for value in header.values()) + 8 + length, path.stat().st_size)
        binary = ROOT / "build" / "native" / "bin" / "stemline-mlx-scnet"
        loaded = subprocess.run([str(binary), "--inspect-weights", str(path)], capture_output=True, text=True, timeout=60)
        self.assertEqual(loaded.returncode, 0, loaded.stderr)
        self.assertIn("scnet native weights 348 tensors", loaded.stdout)
        self.assertIn("LSTM Wx shape", loaded.stdout)

    @unittest.skipUnless((DATA / "scnet-conv-ref.f32").exists(), "SCNet convolution reference not prepared")
    def test_convolution_module_matches_python_mlx(self) -> None:
        binary = ROOT / "build" / "native" / "bin" / "stemline-mlx-scnet"
        output = DATA / "scnet-conv-native-test.f32"
        result = subprocess.run([
            str(binary), "--conv-module0", str(DATA / "scnet-small.safetensors"),
            str(DATA / "scnet-conv-input.f32"), "2", "17", str(output),
        ], capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)
        ref = np.fromfile(DATA / "scnet-conv-ref.f32", dtype=np.float32)
        native = np.fromfile(output, dtype=np.float32)
        self.assertEqual(ref.shape, native.shape)
        self.assertEqual(ref.size, 2 * 17 * 32)
        relative = float(np.sqrt(np.mean((ref - native) ** 2)) / np.sqrt(np.mean(ref ** 2)))
        self.assertLess(relative, 1e-4)

    @unittest.skipUnless((DATA / "scnet-sd-out-ref.f32").exists(), "SCNet SD block reference not prepared")
    def test_first_encoder_block_matches_python_mlx(self) -> None:
        binary = ROOT / "build" / "native" / "bin" / "stemline-mlx-scnet"
        skip_out = DATA / "scnet-sd-skip-native-test.f32"
        out_out = DATA / "scnet-sd-out-native-test.f32"
        result = subprocess.run([
            str(binary), "--encoder-block", str(DATA / "scnet-small.safetensors"), "0",
            str(DATA / "scnet-sd-input.f32"), "1", "2049", "5", "4", str(skip_out), str(out_out),
        ], capture_output=True, text=True, timeout=120)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("lengths 359 201 56 originals 359 803 887", result.stdout)
        for name, output in (("skip", skip_out), ("out", out_out)):
            ref = np.fromfile(DATA / f"scnet-sd-{name}-ref.f32", dtype=np.float32)
            native = np.fromfile(output, dtype=np.float32)
            self.assertEqual(ref.shape, native.shape)
            self.assertEqual(ref.size, 616 * 5 * 32)
            self.assertTrue(np.isfinite(native).all())
            relative = float(np.sqrt(np.mean((ref - native) ** 2)) / np.sqrt(np.mean(ref ** 2)))
            self.assertLess(relative, 1e-4)

    @unittest.skipUnless((DATA / "scnet-enc2-out-ref.f32").exists(), "remaining SCNet encoder references not prepared")
    def test_remaining_encoder_blocks_match_python_mlx(self) -> None:
        binary = ROOT / "build" / "native" / "bin" / "stemline-mlx-scnet"
        # block, input frames, input channels, output frames, output channels, band lengths, originals
        specs = [(1, 616, 32, 186, 64, "108 61 17", "108 242 266"),
                 (2, 186, 64, 57, 128, "33 19 5", "33 73 80")]
        for block, fr, cin, fout, cout, lengths, originals in specs:
            skip_out = DATA / f"scnet-enc{block}-skip-native-test.f32"
            out_out = DATA / f"scnet-enc{block}-out-native-test.f32"
            result = subprocess.run([
                str(binary), "--encoder-block", str(DATA / "scnet-small.safetensors"), str(block),
                str(DATA / f"scnet-enc{block}-input.f32"), "1", str(fr), "5", str(cin), str(skip_out), str(out_out),
            ], capture_output=True, text=True, timeout=120)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn(f"lengths {lengths} originals {originals}", result.stdout)
            self.assertIn(f"output 1 {fout} 5 {cout}", result.stdout)
            for name, output in (("skip", skip_out), ("out", out_out)):
                ref = np.fromfile(DATA / f"scnet-enc{block}-{name}-ref.f32", dtype=np.float32)
                native = np.fromfile(output, dtype=np.float32)
                self.assertEqual(ref.shape, native.shape)
                self.assertEqual(ref.size, fout * 5 * cout)
                self.assertTrue(np.isfinite(native).all())
                relative = float(np.sqrt(np.mean((ref - native) ** 2)) / np.sqrt(np.mean(ref ** 2)))
                self.assertLess(relative, 1e-4)

    @unittest.skipUnless((DATA / "scnet-dp-ref.f32").exists(), "SCNet dual-path reference not prepared")
    def test_dual_path_bilstm_matches_python_mlx(self) -> None:
        binary = ROOT / "build" / "native" / "bin" / "stemline-mlx-scnet"
        output = DATA / "scnet-dp-native-test.f32"
        result = subprocess.run([
            str(binary), "--dualpath0", str(DATA / "scnet-small.safetensors"),
            str(DATA / "scnet-dp-input.f32"), "1", "7", "5", str(output),
        ], capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)
        ref = np.fromfile(DATA / "scnet-dp-ref.f32", dtype=np.float32)
        native = np.fromfile(output, dtype=np.float32)
        self.assertEqual(ref.shape, native.shape)
        self.assertEqual(ref.size, 7 * 5 * 128)
        self.assertTrue(np.isfinite(native).all())
        relative = float(np.sqrt(np.mean((ref - native) ** 2)) / np.sqrt(np.mean(ref ** 2)))
        self.assertLess(relative, 1e-4)

    @unittest.skipUnless((DATA / "scnet-sep-ref.f32").exists(), "SCNet separation-net reference not prepared")
    def test_complete_separation_network_matches_python_mlx(self) -> None:
        binary = ROOT / "build" / "native" / "bin" / "stemline-mlx-scnet"
        output = DATA / "scnet-sep-native-test.f32"
        result = subprocess.run([
            str(binary), "--separation-net", str(DATA / "scnet-small.safetensors"),
            str(DATA / "scnet-sep-input.f32"), "1", "7", "5", "128", str(output),
        ], capture_output=True, text=True, timeout=120)
        self.assertEqual(result.returncode, 0, result.stderr)
        ref = np.fromfile(DATA / "scnet-sep-ref.f32", dtype=np.float32)
        native = np.fromfile(output, dtype=np.float32)
        self.assertEqual(ref.shape, native.shape)
        self.assertEqual(ref.size, 7 * 4 * 128)
        self.assertTrue(np.isfinite(native).all())
        relative = float(np.sqrt(np.mean((ref - native) ** 2)) / np.sqrt(np.mean(ref ** 2)))
        self.assertLess(relative, 1e-4)

    @unittest.skipUnless((DATA / "scnet-full-ref.f32").exists(), "SCNet full-forward reference not prepared")
    def test_full_audio_forward_matches_python_mlx(self) -> None:
        binary = ROOT / "build" / "native" / "bin" / "stemline-mlx-scnet"
        output = DATA / "scnet-full-native-test.f32"
        result = subprocess.run([
            str(binary), "--scnet-forward", str(DATA / "scnet-small.safetensors"),
            str(DATA / "bs-real-input.f32"), "44100", str(output),
        ], capture_output=True, text=True, timeout=120)
        self.assertEqual(result.returncode, 0, result.stderr)
        ref = np.fromfile(DATA / "scnet-worker-model-ref.f32", dtype=np.float32)
        native = np.fromfile(output, dtype=np.float32)
        self.assertEqual(ref.shape, native.shape)
        self.assertEqual(ref.size, 4 * 2 * 44100)
        self.assertTrue(np.isfinite(native).all())
        relative = float(np.sqrt(np.mean((ref - native) ** 2)) / np.sqrt(np.mean(ref ** 2)))
        correlation = float(np.corrcoef(ref, native)[0, 1])
        self.assertLess(relative, 1e-4)
        self.assertGreater(correlation, 0.9999)

    def test_scnet_native_job_contract(self) -> None:
        binary = ROOT / "build" / "native" / "bin" / "stemline-mlx-scnet"
        with tempfile.TemporaryDirectory() as temporary:
            job = Path(temporary) / "job"
            result = subprocess.run([
                str(binary), "--scnet-job", str(DATA / "scnet-small.safetensors"),
                str(DATA / "bs-real-input.wav"), str(job), "48000", "48000", "SCNet Small",
            ], capture_output=True, text=True, timeout=120)
            self.assertEqual(result.returncode, 0, result.stderr)
            manifest = json.loads((job / "manifest.json").read_text())
            self.assertTrue(manifest["nativeHelper"])
            self.assertEqual((manifest["modelId"], manifest["modelType"], manifest["workerVersion"]), ("scnet-small", "scnet", "0.4.0-native"))
            self.assertEqual((manifest["sourceSampleRate"], manifest["modelSampleRate"], manifest["sampleRate"], manifest["frameCount"]), (44100, 44100, 48000, 48000))
            self.assertEqual([stem["id"] for stem in manifest["stems"]], ["drums", "bass", "other", "vocals"])
            for stem in manifest["stems"]:
                audio, rate = sf.read(job / stem["file"], dtype="float32", always_2d=True)
                self.assertEqual((audio.shape, rate), ((48000, 2), 48000))
                self.assertTrue(np.isfinite(audio).all())
                self.assertGreater(float(np.sqrt(np.mean(audio ** 2))), 1e-3)
                self.assertAlmostEqual(float(np.max(np.abs(audio))), float(stem["peak"]), places=6)
            events = [json.loads(line[len("STEMLINE_EVENT "):]) for line in result.stdout.splitlines() if line.startswith("STEMLINE_EVENT ")]
            self.assertEqual([event["type"] for event in events if event["type"] in ("stem", "complete")], ["stem", "stem", "stem", "stem", "complete"])
            self.assertEqual(events[-1]["stems"], 4)
            progress = [float(event["progress"]) for event in events if event["type"] == "progress"]
            self.assertEqual(progress, sorted(progress))
            self.assertEqual((progress[0], progress[-1]), (0.12, 0.88))
            waveforms = [event for event in events if event["type"] == "waveform"]
            self.assertEqual([event["phase"] for event in waveforms], ["source", "partial"])
            self.assertEqual([lane["id"] for lane in waveforms[1]["lanes"]], ["drums", "bass", "other", "vocals"])
            self.assertEqual(waveforms[1]["coveredFraction"], 1.0)
            for lane in waveforms[1]["lanes"]:
                bins = np.frombuffer(base64.b64decode(lane["data"]), dtype=np.int8).reshape(480, 2)
                self.assertTrue((bins[:, 0] <= bins[:, 1]).all())

    @unittest.skipUnless((DATA / "scnet-python-mr" / "manifest.json").exists() and (DATA / "scnet-input-5s.wav").exists(), "SCNet model-rate reference job not prepared")
    def test_scnet_model_rate_job_matches_python_worker(self) -> None:
        binary = ROOT / "build" / "native" / "bin" / "stemline-mlx-scnet"
        with tempfile.TemporaryDirectory() as temporary:
            job = Path(temporary) / "job"
            result = subprocess.run([
                str(binary), "--scnet-job", str(DATA / "scnet-small.safetensors"),
                str(DATA / "scnet-input-5s.wav"), str(job), "44100", "220500", "SCNet Small",
            ], capture_output=True, text=True, timeout=120)
            self.assertEqual(result.returncode, 0, result.stderr)
            for stem in json.loads((job / "manifest.json").read_text())["stems"]:
                native, rate = sf.read(job / stem["file"], dtype="float32", always_2d=True)
                ref, ref_rate = sf.read(DATA / "scnet-python-mr" / stem["file"], dtype="float32", always_2d=True)
                self.assertEqual((rate, ref_rate), (44100, 44100))
                self.assertEqual(native.shape, (220500, 2))
                relative = float(np.sqrt(np.mean((native - ref) ** 2)) / np.sqrt(np.mean(ref ** 2)))
                self.assertLess(relative, 1e-5, stem["id"])

    @unittest.skipUnless((DATA / "scnet-python-job" / "manifest.json").exists() and (DATA / "scnet-input-5s.wav").exists(), "SCNet 48 kHz reference job not prepared")
    def test_scnet_48k_job_matches_python_worker_within_resampler_tolerance(self) -> None:
        binary = ROOT / "build" / "native" / "bin" / "stemline-mlx-scnet"
        tolerances = {"drums": 0.011, "bass": 0.0002, "other": 0.0002, "vocals": 0.001}
        with tempfile.TemporaryDirectory() as temporary:
            job = Path(temporary) / "job"
            result = subprocess.run([
                str(binary), "--scnet-job", str(DATA / "scnet-small.safetensors"),
                str(DATA / "scnet-input-5s.wav"), str(job), "48000", "240000", "SCNet Small",
            ], capture_output=True, text=True, timeout=120)
            self.assertEqual(result.returncode, 0, result.stderr)
            for stem in json.loads((job / "manifest.json").read_text())["stems"]:
                native, rate = sf.read(job / stem["file"], dtype="float32", always_2d=True)
                ref, ref_rate = sf.read(DATA / "scnet-python-job" / stem["file"], dtype="float32", always_2d=True)
                self.assertEqual((native.shape, rate, ref_rate), ((240000, 2), 48000, 48000))
                relative = float(np.sqrt(np.mean((native - ref) ** 2)) / np.sqrt(np.mean(ref ** 2)))
                self.assertLess(relative, tolerances[stem["id"]], stem["id"])

@unittest.skipUnless(RUN and (DATA / "htdemucs-4.safetensors").exists(), "converted HTDemucs weights not prepared")
class NativeHtdemucsWeightFixtureTests(unittest.TestCase):
    def test_converted_weights_and_native_loader(self) -> None:
        path = DATA / "htdemucs-4.safetensors"
        with path.open("rb") as handle:
            length = struct.unpack("<Q", handle.read(8))[0]
            header = json.loads(handle.read(length))
        header.pop("__metadata__", None)
        self.assertEqual(len(header), 549)
        self.assertEqual({value["dtype"] for value in header.values()}, {"F16"})
        self.assertEqual(header["encoder.0.conv.weight"]["shape"], [48, 8, 1, 4])
        for prefix, count in (("encoder.", 88), ("decoder.", 88), ("tencoder.", 88), ("tdecoder.", 88), ("crosstransformer.", 188)):
            self.assertEqual(sum(name.startswith(prefix) for name in header), count, prefix)
        self.assertEqual(max(value["data_offsets"][1] for value in header.values()) + 8 + length, path.stat().st_size)
        binary = ROOT / "build" / "native" / "bin" / "stemline-mlx-htdemucs"
        loaded = subprocess.run([str(binary), "--inspect-weights", str(path)], capture_output=True, text=True, timeout=60)
        self.assertEqual(loaded.returncode, 0, loaded.stderr)
        self.assertIn("htdemucs native weights 549 tensors; encoder.0.conv 48 8 1 4", loaded.stdout)

    @unittest.skipUnless((DATA / "bs-real-input.f32").exists(), "HTDemucs audio fixture not prepared")
    def test_hann_spectrogram_roundtrip(self) -> None:
        binary = ROOT / "build" / "native" / "bin" / "stemline-mlx-htdemucs"
        output = DATA / "ht-roundtrip-test.f32"
        result = subprocess.run([
            str(binary), "--roundtrip", str(DATA / "bs-real-input.f32"), "2", "44100", str(output),
        ], capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)
        original = np.fromfile(DATA / "bs-real-input.f32", dtype=np.float32)
        reconstructed = np.fromfile(output, dtype=np.float32)
        self.assertEqual(original.shape, reconstructed.shape)
        self.assertEqual(original.size, 2 * 44100)
        relative = float(np.sqrt(np.mean((original - reconstructed) ** 2)) / np.sqrt(np.mean(original ** 2)))
        self.assertLess(relative, 1e-5)

    @unittest.skipUnless((DATA / "ht-emb-ref.f32").exists(), "HTDemucs embedding fixture not prepared")
    def test_sinusoidal_embeddings_match_python_mlx(self) -> None:
        binary = ROOT / "build" / "native" / "bin" / "stemline-mlx-htdemucs"
        output = DATA / "ht-emb-native-test.f32"
        result = subprocess.run([str(binary), "--embeddings", "7", "32", "5", str(output)], capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)
        ref = np.fromfile(DATA / "ht-emb-ref.f32", dtype=np.float32)
        native = np.fromfile(output, dtype=np.float32)
        self.assertEqual(ref.shape, native.shape)
        self.assertEqual(native.size, 7 * 32 + 5 * 17 * 32)
        self.assertTrue(np.isfinite(native).all())
        relative = float(np.sqrt(np.mean((ref - native) ** 2)) / np.sqrt(np.mean(ref ** 2)))
        self.assertLess(relative, 1e-6)

    @unittest.skipUnless((DATA / "ht-dconv-ref.f32").exists(), "HTDemucs DConv fixture not prepared")
    def test_encoder_dconv_matches_python_mlx(self) -> None:
        binary = ROOT / "build" / "native" / "bin" / "stemline-mlx-htdemucs"
        output = DATA / "ht-dconv-native-test.f32"
        result = subprocess.run([
            str(binary), "--dconv-encoder0", str(DATA / "htdemucs-4.safetensors"),
            str(DATA / "ht-dconv-input.f32"), "2", "9", str(output),
        ], capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)
        ref = np.fromfile(DATA / "ht-dconv-ref.f32", dtype=np.float32)
        native = np.fromfile(output, dtype=np.float32)
        self.assertEqual(ref.shape, native.shape)
        self.assertEqual(native.size, 2 * 9 * 48)
        self.assertTrue(np.isfinite(native).all())
        relative = float(np.sqrt(np.mean((ref - native) ** 2)) / np.sqrt(np.mean(ref ** 2)))
        self.assertLess(relative, 1e-5)

    @unittest.skipUnless((DATA / "ht-tenc3-ref.f32").exists(), "HTDemucs time encoder fixtures not prepared")
    def test_time_encoder_layers_match_python_mlx(self) -> None:
        binary = ROOT / "build" / "native" / "bin" / "stemline-mlx-htdemucs"
        specs = [(0, "ht-tenc-input.f32", "1024", "2"), (1, "ht-tenc0-ref.f32", "256", "48"),
                 (2, "ht-tenc1-ref.f32", "64", "96"), (3, "ht-tenc2-ref.f32", "16", "192")]
        for index, input_name, frames, channels in specs:
            output = DATA / f"ht-tenc{index}-native-test.f32"
            result = subprocess.run([
                str(binary), "--encoder-time", str(index), str(DATA / "htdemucs-4.safetensors"),
                str(DATA / input_name), "1", frames, channels, str(output),
            ], capture_output=True, text=True, timeout=60)
            self.assertEqual(result.returncode, 0, result.stderr)
            ref = np.fromfile(DATA / f"ht-tenc{index}-ref.f32", dtype=np.float32)
            native = np.fromfile(output, dtype=np.float32)
            self.assertEqual(ref.shape, native.shape)
            self.check_ht_close(ref, native)

    @unittest.skipUnless((DATA / "ht-dec0-ref.f32").exists(), "HTDemucs decoder fixture not prepared")
    def test_frequency_decoder_layer_zero_matches_python_mlx(self) -> None:
        binary = ROOT / "build" / "native" / "bin" / "stemline-mlx-htdemucs"
        output = DATA / "ht-dec0-native-test.f32"
        result = subprocess.run([
            str(binary), "--decoder-freq", "0", str(DATA / "htdemucs-4.safetensors"),
            str(DATA / "ht-dec0-input.f32"), "1", "8", "5", "384",
            str(DATA / "ht-enc3-ref.f32"), str(output),
        ], capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)
        ref = np.fromfile(DATA / "ht-dec0-ref.f32", dtype=np.float32)
        native = np.fromfile(output, dtype=np.float32)
        self.assertEqual(native.shape, ref.shape)
        self.assertEqual(native.size, 1 * 32 * 5 * 192)
        self.check_ht_close(ref, native)

    @unittest.skipUnless((DATA / "ht-dec3-ref.f32").exists(), "HTDemucs later decoder fixtures not prepared")
    def test_remaining_frequency_decoder_layers_match_python_mlx(self) -> None:
        binary = ROOT / "build" / "native" / "bin" / "stemline-mlx-htdemucs"
        specs = [(1, "ht-dec0-ref.f32", "ht-enc2-ref.f32", "32", "192"),
                 (2, "ht-dec1-ref.f32", "ht-enc1-ref.f32", "128", "96"),
                 (3, "ht-dec2-ref.f32", "ht-enc0-ref.f32", "512", "48")]
        for index, input_name, skip_name, fr, channels in specs:
            output = DATA / f"ht-dec{index}-native-test.f32"
            result = subprocess.run([
                str(binary), "--decoder-freq", str(index), str(DATA / "htdemucs-4.safetensors"),
                str(DATA / input_name), "1", fr, "5", channels, str(DATA / skip_name), str(output),
            ], capture_output=True, text=True, timeout=60)
            self.assertEqual(result.returncode, 0, result.stderr)
            ref = np.fromfile(DATA / f"ht-dec{index}-ref.f32", dtype=np.float32)
            native = np.fromfile(output, dtype=np.float32)
            self.assertEqual(ref.shape, native.shape)
            self.check_ht_close(ref, native)

    @unittest.skipUnless((DATA / "ht-enc0-ref.f32").exists(), "HTDemucs encoder0 fixture not prepared")
    def test_frequency_encoder_layer_zero_matches_python_mlx(self) -> None:
        binary = ROOT / "build" / "native" / "bin" / "stemline-mlx-htdemucs"
        output = DATA / "ht-enc0-native-test.f32"
        result = subprocess.run([
            str(binary), "--encoder0-freq", str(DATA / "htdemucs-4.safetensors"),
            str(DATA / "ht-enc0-input.f32"), "1", "2049", "5", str(output),
        ], capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)
        ref = np.fromfile(DATA / "ht-enc0-ref.f32", dtype=np.float32)
        native = np.fromfile(output, dtype=np.float32)
        self.assertEqual(ref.shape, native.shape)
        self.assertEqual(native.size, 1 * 512 * 5 * 48)
        self.assertTrue(np.isfinite(native).all())
        relative = float(np.sqrt(np.mean((ref - native) ** 2)) / np.sqrt(np.mean(ref ** 2)))
        self.assertLess(relative, 1e-5)

    @unittest.skipUnless((DATA / "ht-enc1-ref.f32").exists(), "HTDemucs encoder1 fixture not prepared")
    def test_frequency_encoder_layer_one_matches_python_mlx(self) -> None:
        binary = ROOT / "build" / "native" / "bin" / "stemline-mlx-htdemucs"
        output = DATA / "ht-enc1-native-test.f32"
        result = subprocess.run([
            str(binary), "--encoder-freq", "1", str(DATA / "htdemucs-4.safetensors"),
            str(DATA / "ht-enc0-ref.f32"), "1", "512", "5", "48", str(output),
        ], capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)
        ref = np.fromfile(DATA / "ht-enc1-ref.f32", dtype=np.float32)
        native = np.fromfile(output, dtype=np.float32)
        self.assertEqual(ref.shape, native.shape)
        self.assertEqual(native.size, 1 * 128 * 5 * 96)
        self.assertTrue(np.isfinite(native).all())
        relative = float(np.sqrt(np.mean((ref - native) ** 2)) / np.sqrt(np.mean(ref ** 2)))
        self.assertLess(relative, 1e-5)

    @unittest.skipUnless((DATA / "ht-enc3-ref.f32").exists(), "HTDemucs later encoder fixtures not prepared")
    def test_frequency_encoder_layers_two_and_three_match_python_mlx(self) -> None:
        binary = ROOT / "build" / "native" / "bin" / "stemline-mlx-htdemucs"
        specs = [(2, "ht-enc1-ref.f32", "128", "96"), (3, "ht-enc2-ref.f32", "32", "192")]
        for index, input_name, fr, channels in specs:
            output = DATA / f"ht-enc{index}-native-test.f32"
            result = subprocess.run([
                str(binary), "--encoder-freq", str(index), str(DATA / "htdemucs-4.safetensors"),
                str(DATA / input_name), "1", fr, "5", channels, str(output),
            ], capture_output=True, text=True, timeout=60)
            self.assertEqual(result.returncode, 0, result.stderr)
            ref = np.fromfile(DATA / f"ht-enc{index}-ref.f32", dtype=np.float32)
            native = np.fromfile(output, dtype=np.float32)
            self.assertEqual(ref.shape, native.shape)
            self.assertGreater(native.size, 0)
            self.check_ht_close(ref, native)

    @unittest.skipUnless((DATA / "ht-tdec3-ref.f32").exists(), "HTDemucs time decoder fixtures not prepared")
    def test_time_decoder_layers_match_python_mlx(self) -> None:
        binary = ROOT / "build" / "native" / "bin" / "stemline-mlx-htdemucs"
        specs = [(0, 173, 384, 192, 690), (1, 690, 192, 96, 2757), (2, 2757, 96, 48, 11025), (3, 11025, 48, 8, 44100)]
        with tempfile.TemporaryDirectory() as temporary:
            for index, frames, channels, output_channels, length in specs:
                output = Path(temporary) / f"ht-tdec{index}-native.f32"
                result = subprocess.run([
                    str(binary), "--decoder-time", str(index), str(DATA / "htdemucs-4.safetensors"),
                    str(DATA / f"ht-tdec{index}-in.f32"), "1", str(frames), str(channels), str(length),
                    str(DATA / f"ht-tdec{index}-skip.f32"), str(output),
                ], capture_output=True, text=True, timeout=120)
                self.assertEqual(result.returncode, 0, result.stderr)
                ref = np.fromfile(DATA / f"ht-tdec{index}-ref.f32", dtype=np.float32)
                native = np.fromfile(output, dtype=np.float32)
                self.assertEqual(native.shape, ref.shape)
                self.assertEqual(native.size, length * output_channels)
                self.check_ht_close(ref, native)

    @unittest.skipUnless((DATA / "ht-cross-ref-x.f32").exists(), "HTDemucs cross-transformer fixtures not prepared")
    def test_cross_transformer_matches_python_mlx(self) -> None:
        binary = ROOT / "build" / "native" / "bin" / "stemline-mlx-htdemucs"
        with tempfile.TemporaryDirectory() as temporary:
            prefix = Path(temporary) / "ht-cross-native"
            result = subprocess.run([
                str(binary), "--cross-transformer", str(DATA / "htdemucs-4.safetensors"),
                str(DATA / "ht-cross-input.f32"), "1", "8", "44", "512",
                str(DATA / "ht-cross-time-input.f32"), str(prefix),
            ], capture_output=True, text=True, timeout=180)
            self.assertEqual(result.returncode, 0, result.stderr)
            for suffix in ("x", "t"):
                ref = np.fromfile(DATA / f"ht-cross-ref-{suffix}.f32", dtype=np.float32)
                native = np.fromfile(Path(str(prefix) + f".{suffix}.f32"), dtype=np.float32)
                self.assertEqual(native.shape, ref.shape)
                self.check_ht_close(ref, native)
                self.assertLess(float(np.max(np.abs(native - ref))), 1e-5)

    @unittest.skipUnless((DATA / "ht-full-ref.f32").exists() and (DATA / "bs-real-input.f32").exists(), "HTDemucs full-forward fixture not prepared")
    def test_complete_hybrid_forward_matches_python_mlx(self) -> None:
        binary = ROOT / "build" / "native" / "bin" / "stemline-mlx-htdemucs"
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "ht-full-native.f32"
            result = subprocess.run([
                str(binary), "--forward", str(DATA / "htdemucs-4.safetensors"),
                str(DATA / "bs-real-input.f32"), "1", "2", str(output),
            ], capture_output=True, text=True, timeout=180)
            self.assertEqual(result.returncode, 0, result.stderr)
            ref = np.fromfile(DATA / "ht-full-ref.f32", dtype=np.float32).reshape(1, 4, 2, 44100)
            native = np.fromfile(output, dtype=np.float32).reshape(ref.shape)
            self.assertTrue(np.isfinite(native).all())
            difference = native - ref
            overall = float(np.sqrt(np.mean(difference ** 2)) / np.sqrt(np.mean(ref ** 2)))
            self.assertLess(overall, 1e-5)
            self.assertLess(float(np.max(np.abs(difference))), 1e-5)
            for index, name in enumerate(("drums", "bass", "other", "vocals")):
                stem = native[0, index]
                reference = ref[0, index]
                relative = float(np.sqrt(np.mean((stem - reference) ** 2)) / np.sqrt(np.mean(reference ** 2)))
                self.assertLess(relative, 5e-5, name)
                self.assertGreater(float(np.sqrt(np.mean(stem ** 2))), 1e-4, name)
                self.assertGreater(float(np.corrcoef(stem.ravel(), reference.ravel())[0, 1]), 0.99999, name)

    @unittest.skipUnless((DATA / "bs-real-input.wav").exists(), "HTDemucs WAV input not prepared")
    def test_htdemucs_native_mlx_job_contract(self) -> None:
        binary = ROOT / "build" / "native" / "bin" / "stemline-mlx-scnet"
        with tempfile.TemporaryDirectory() as temporary:
            job = Path(temporary) / "job"
            result = subprocess.run([
                str(binary), "--ht-job", str(DATA / "htdemucs-4.safetensors"),
                str(DATA / "bs-real-input.wav"), str(job), "48000", "48000", "HTDemucs 4",
            ], capture_output=True, text=True, timeout=180)
            self.assertEqual(result.returncode, 0, result.stderr)
            manifest = json.loads((job / "manifest.json").read_text())
            self.assertTrue(manifest["nativeHelper"])
            self.assertEqual((manifest["modelId"], manifest["modelType"], manifest["workerVersion"]), ("htdemucs-4", "htdemucs", "0.4.0-native"))
            self.assertEqual((manifest["device"], manifest["mlxVersion"], manifest["chunks"]), ("mlx-metal", "0.33.0", 1))
            self.assertEqual((manifest["sourceSampleRate"], manifest["modelSampleRate"], manifest["sampleRate"], manifest["frameCount"]), (44100, 44100, 48000, 48000))
            self.assertEqual([stem["id"] for stem in manifest["stems"]], ["drums", "bass", "other", "vocals"])
            for stem in manifest["stems"]:
                audio, rate = sf.read(job / stem["file"], dtype="float32", always_2d=True)
                self.assertEqual((audio.shape, rate), ((48000, 2), 48000))
                self.assertTrue(np.isfinite(audio).all())
                self.assertGreater(float(np.sqrt(np.mean(audio ** 2))), 1e-3)
                self.assertAlmostEqual(float(np.max(np.abs(audio))), float(stem["peak"]), places=6)
            events = [json.loads(line[len("STEMLINE_EVENT "):]) for line in result.stdout.splitlines() if line.startswith("STEMLINE_EVENT ")]
            environment = [event for event in events if event["type"] == "environment"]
            self.assertEqual(len(environment), 1)
            self.assertEqual((environment[0]["device"], environment[0]["mlxVersion"]), ("mlx-metal", "0.33.0"))
            self.assertEqual([event["type"] for event in events if event["type"] in ("stem", "complete")], ["stem", "stem", "stem", "stem", "complete"])
            self.assertEqual((events[-1]["stems"], events[-1]["device"]), (4, "mlx-metal"))
            progress = [event for event in events if event["type"] == "progress"]
            values = [float(event["progress"]) for event in progress]
            self.assertEqual(values, sorted(values))
            self.assertEqual((values[0], values[-1]), (0.06, 0.98))
            self.assertTrue(any("chunk 1 of 1" in event["message"] for event in progress))
            waveforms = [event for event in events if event["type"] == "waveform"]
            self.assertEqual([event["phase"] for event in waveforms], ["source", "partial", "partial"])
            self.assertEqual([lane["id"] for lane in waveforms[1]["lanes"]], ["drums", "bass", "other", "vocals"])
            self.assertEqual((waveforms[1]["coveredFraction"], waveforms[2]["coveredFraction"]), (1.0, 1.0))
            for event in waveforms[1:]:
                for lane in event["lanes"]:
                    bins = np.frombuffer(base64.b64decode(lane["data"]), dtype=np.int8).reshape(480, 2)
                    self.assertTrue((bins[:, 0] <= bins[:, 1]).all())
                    self.assertGreater(int(np.abs(bins.astype(np.int16)).max()), 0)

    @unittest.skipUnless((DATA / "ht-python-job" / "stems" / "drums.wav").exists() and (DATA / "bs-real-input.wav").exists(), "HTDemucs Python MLX reference job not prepared")
    def test_htdemucs_model_rate_job_matches_python_mlx_worker(self) -> None:
        binary = ROOT / "build" / "native" / "bin" / "stemline-mlx-scnet"
        with tempfile.TemporaryDirectory() as temporary:
            job = Path(temporary) / "job"
            result = subprocess.run([
                str(binary), "--ht-job", str(DATA / "htdemucs-4.safetensors"),
                str(DATA / "bs-real-input.wav"), str(job), "44100", "44100", "HTDemucs 4",
            ], capture_output=True, text=True, timeout=180)
            self.assertEqual(result.returncode, 0, result.stderr)
            manifest = json.loads((job / "manifest.json").read_text())
            self.assertFalse(manifest["resampledOutput"])
            for stem in manifest["stems"]:
                native, rate = sf.read(job / stem["file"], dtype="float32", always_2d=True)
                ref, ref_rate = sf.read(DATA / "ht-python-job" / "stems" / (stem["id"] + ".wav"), dtype="float32", always_2d=True)
                self.assertEqual((native.shape, rate, ref_rate), ((44100, 2), 44100, 44100))
                relative = float(np.sqrt(np.mean((native - ref) ** 2)) / np.sqrt(np.mean(ref ** 2)))
                self.assertLess(relative, 2e-5, stem["id"])
                self.assertGreater(float(np.corrcoef(native.ravel(), ref.ravel())[0, 1]), 0.999999, stem["id"])

    def check_ht_close(self, ref, native) -> None:
        self.assertTrue(np.isfinite(native).all())
        relative = float(np.sqrt(np.mean((ref - native) ** 2)) / np.sqrt(np.mean(ref ** 2)))
        self.assertLess(relative, 1e-5)


@unittest.skipUnless(
    RUN and all((DATA / name).exists() for name in (
        "melband-dereverb.safetensors", "melband-denoise.safetensors",
        "melband-dereverb-forward-ref.f32", "melband-dereverb-separate-1s-ref.f32",
        "melband-dereverb-separate-5s-ref.f32", "melband-denoise-forward-ref.f32",
        "melband-denoise-separate-1s-ref.f32", "melband-denoise-separate-5s-ref.f32",
    )),
    "MelBand RoFormer native weights/reference fixtures not prepared",
)
class NativeMlxMelBandTests(unittest.TestCase):
    """Native C++ MLX MelBand RoFormer restoration parity for de-reverb and de-noise."""

    BINARY = ROOT / "build" / "native" / "bin" / "stemline-mlx-melband"
    CASES = {
        "melband-dereverb": {
            "weights": "melband-dereverb.safetensors",
            "prefix": "melband-dereverb",
            "name": "De-Reverb",
            "stems": ["noreverb", "reverb"],
            "labels": ["Dry", "Reverb"],
            "overlap": 2,
        },
        "melband-denoise": {
            "weights": "melband-denoise.safetensors",
            "prefix": "melband-denoise",
            "name": "De-Noise",
            "stems": ["dry", "noise"],
            "labels": ["Dry", "Noise"],
            "overlap": 4,
        },
    }

    @staticmethod
    def relative_rms(reference: np.ndarray, actual: np.ndarray) -> float:
        difference = reference.astype(np.float64) - actual.astype(np.float64)
        return float(np.sqrt(np.mean(difference ** 2)) / np.sqrt(np.mean(reference.astype(np.float64) ** 2)))

    def test_melband_forward_matches_pytorch_reference(self) -> None:
        input_path = DATA / "bs-real-input.f32"
        for model_id, case in self.CASES.items():
            with self.subTest(model=model_id):
                output = DATA / f"{case['prefix']}-forward-native-test.f32"
                result = subprocess.run([
                    str(self.BINARY), "--mb-forward", str(DATA / case["weights"]),
                    str(input_path), "44100", str(output), model_id,
                ], capture_output=True, text=True, timeout=120)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("melband-roformer native output: [1,2,44100]", result.stdout)
                reference = np.fromfile(DATA / f"{case['prefix']}-forward-ref.f32", dtype=np.float32).reshape(2, 44100)
                native = np.fromfile(output, dtype=np.float32).reshape(reference.shape)
                self.assertTrue(np.isfinite(native).all())
                self.assertLess(self.relative_rms(reference, native), 1e-3)
                self.assertLess(float(np.max(np.abs(reference - native))), 1e-3)
                self.assertGreater(float(np.corrcoef(reference.ravel(), native.ravel())[0, 1]), 0.99999)
                self.assertGreater(float(np.sqrt(np.mean(native ** 2))), 1e-4)

    def test_melband_chunked_separation_matches_pytorch_reference(self) -> None:
        for model_id, case in self.CASES.items():
            for label, input_name, frames, expected_chunks in (
                ("1s", "bs-real-input.f32", 44100, None),
                ("5s", "mdx23c-mix-5s-input.f32", 220500, (2 if case["overlap"] == 2 else 3)),
            ):
                with self.subTest(model=model_id, clip=label):
                    output = DATA / f"{case['prefix']}-sep-{label}-native-test.f32"
                    result = subprocess.run([
                        str(self.BINARY), "--mb-separate", str(DATA / case["weights"]),
                        str(DATA / input_name), str(frames), str(output), model_id,
                    ], capture_output=True, text=True, timeout=180)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertIn(f"melband-roformer native separated: [1,2,{frames}]", result.stdout)
                    completed = [line for line in result.stderr.splitlines() if "completed chunk" in line]
                    self.assertGreaterEqual(len(completed), 1)
                    if expected_chunks is not None:
                        self.assertEqual(len(completed), expected_chunks)
                    reference = np.fromfile(DATA / f"{case['prefix']}-separate-{label}-ref.f32", dtype=np.float32).reshape(2, frames)
                    native = np.fromfile(output, dtype=np.float32).reshape(reference.shape)
                    self.assertTrue(np.isfinite(native).all())
                    self.assertLess(self.relative_rms(reference, native), 3e-3)
                    self.assertLess(float(np.max(np.abs(reference - native))), 5e-3)
                    self.assertGreater(float(np.corrcoef(reference.ravel(), native.ravel())[0, 1]), 0.9999)

    def test_melband_job_events_manifest_and_restoration_stems(self) -> None:
        for model_id, case in self.CASES.items():
            with self.subTest(model=model_id):
                with tempfile.TemporaryDirectory() as temporary:
                    job = Path(temporary) / "job"
                    result = subprocess.run([
                        str(self.BINARY), "--mb-job", str(DATA / case["weights"]),
                        str(DATA / "bs-real-input.wav"), str(job), "48000", "48000",
                        case["name"], model_id,
                    ], capture_output=True, text=True, timeout=180)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    manifest = json.loads((job / "manifest.json").read_text())
                    self.assertTrue(manifest["nativeHelper"])
                    self.assertEqual(manifest["workerVersion"], "0.4.0-native")
                    self.assertEqual(manifest["modelId"], model_id)
                    self.assertEqual(manifest["modelName"], case["name"])
                    self.assertEqual(manifest["modelType"], "mel_band_roformer")
                    self.assertEqual(manifest["device"], "mlx-metal")
                    self.assertEqual((manifest["sourceSampleRate"], manifest["sourceFrameCount"]), (44100, 44100))
                    self.assertEqual((manifest["modelSampleRate"], manifest["sampleRate"], manifest["frameCount"]), (44100, 48000, 48000))
                    self.assertTrue(manifest["resampledOutput"])
                    self.assertEqual([stem["id"] for stem in manifest["stems"]], case["stems"])
                    self.assertEqual([stem["label"] for stem in manifest["stems"]], case["labels"])
                    for stem in manifest["stems"]:
                        audio, rate = sf.read(job / stem["file"], dtype="float32", always_2d=True)
                        self.assertEqual((audio.shape, rate), ((48000, 2), 48000))
                        self.assertTrue(np.isfinite(audio).all())
                        self.assertAlmostEqual(float(np.max(np.abs(audio))), float(stem["peak"]), places=6)
                        self.assertGreater(float(np.sqrt(np.mean(audio ** 2))), 1e-5)
                    events = [json.loads(line[len("STEMLINE_EVENT "):]) for line in result.stdout.splitlines() if line.startswith("STEMLINE_EVENT ")]
                    self.assertEqual(events[0]["type"], "environment")
                    waveforms = [event for event in events if event["type"] == "waveform"]
                    self.assertEqual([event["phase"] for event in waveforms], ["source", "partial"])
                    self.assertEqual([lane["id"] for lane in waveforms[0]["lanes"]], ["mix"])
                    self.assertEqual([lane["id"] for lane in waveforms[1]["lanes"]], [case["stems"][0]])
                    for event in waveforms:
                        for lane in event["lanes"]:
                            raw = np.frombuffer(base64.b64decode(lane["data"]), dtype=np.int8).reshape(480, 2)
                            self.assertTrue((raw[:, 0] <= raw[:, 1]).all())
                            self.assertTrue(np.any(raw != 0), lane["id"])
                    progress = [float(event["progress"]) for event in events if event["type"] == "progress"]
                    self.assertEqual(progress, sorted(progress))
                    self.assertEqual((progress[0], progress[-1]), (0.12, 0.92))
                    self.assertTrue(any("chunk 1 of 1" in event["message"] for event in events if event["type"] == "progress"))
                    self.assertEqual([event["type"] for event in events if event["type"] in ("stem", "complete")],
                                     ["stem", "stem", "complete"])
                    self.assertEqual([event["id"] for event in events if event["type"] == "stem"], case["stems"])
                    self.assertEqual(events[-1]["stems"], 2)

    def test_melband_model_rate_job_writes_target_and_residual_summing_to_input(self) -> None:
        for model_id, case in self.CASES.items():
            with self.subTest(model=model_id):
                with tempfile.TemporaryDirectory() as temporary:
                    job = Path(temporary) / "job"
                    result = subprocess.run([
                        str(self.BINARY), "--mb-job", str(DATA / case["weights"]),
                        str(DATA / "bs-real-input.wav"), str(job), "44100", "44100",
                        case["name"], model_id,
                    ], capture_output=True, text=True, timeout=180)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    manifest = json.loads((job / "manifest.json").read_text())
                    self.assertFalse(manifest["resampledOutput"])
                    self.assertEqual([stem["id"] for stem in manifest["stems"]], case["stems"])
                    source, _ = sf.read(DATA / "bs-real-input.wav", dtype="float32", always_2d=True)
                    target, _ = sf.read(job / manifest["stems"][0]["file"], dtype="float32", always_2d=True)
                    residual, _ = sf.read(job / manifest["stems"][1]["file"], dtype="float32", always_2d=True)
                    self.assertEqual(target.shape, (44100, 2))
                    self.assertEqual(residual.shape, (44100, 2))
                    np.testing.assert_allclose(target + residual, source, atol=2e-5, rtol=0.0)

INSTALLED_MODELS = Path.home() / "Library" / "Application Support" / "Stemline" / "models"
MODEL_CONVERTER = ROOT / "build" / "native" / "bin" / "stemline-model-convert"


@unittest.skipUnless(RUN and MODEL_CONVERTER.exists(), "native model converter or downloaded originals not prepared")
class NativeModelConverterTests(unittest.TestCase):
    """The pure C++ converter must reproduce the Python reference safetensors byte-for-byte."""

    def test_native_converter_reproduces_reference_weights(self) -> None:
        cases = [
            ("htdemucs", "htdemucs-4/955717e8-8726e21a.th", "htdemucs-4.safetensors", 549),
            ("scnet", "scnet-small/scnet_checkpoint_musdb18.ckpt", "scnet-small.safetensors", 348),
            ("bs-roformer", "bs-roformer-vocals/model_bs_roformer_ep_317_sdr_12.9755.ckpt", "bs-roformer.safetensors", 675),
        ]
        with tempfile.TemporaryDirectory() as temporary:
            for arch, relative_original, reference_name, expected_tensors in cases:
                with self.subTest(arch=arch):
                    original = INSTALLED_MODELS / relative_original
                    reference = DATA / reference_name
                    if not original.exists() or not reference.exists():
                        self.skipTest(f"{arch} original/reference fixture not present")
                    output = Path(temporary) / f"{arch}.safetensors"
                    result = subprocess.run([
                        str(MODEL_CONVERTER), "--arch", arch, "--input", str(original), "--output", str(output),
                    ], capture_output=True, text=True, timeout=180)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertNotIn("error", result.stderr.lower())
                    progress = []
                    complete = None
                    for line in result.stdout.splitlines():
                        if line.startswith("PROGRESS "):
                            progress.append(float(line.split()[1]))
                        elif line.startswith("COMPLETE "):
                            complete = json.loads(line[len("COMPLETE "):])
                    self.assertGreater(len(progress), 4)
                    self.assertEqual(progress, sorted(progress))
                    self.assertEqual((progress[0], progress[-1]), (0.02, 1.0))
                    def digest(path: Path) -> str:
                        with path.open("rb") as handle:
                            return hashlib.file_digest(handle, "sha256").hexdigest()
                    with reference.open("rb") as handle:
                        header_bytes = struct.unpack("<Q", handle.read(8))[0]
                    self.assertEqual(complete, {"arch": arch, "tensors": expected_tensors, "payloadBytes": reference.stat().st_size - 8 - header_bytes})
                    self.assertEqual(output.stat().st_size, reference.stat().st_size)
                    self.assertEqual(digest(output), digest(reference))
                    self.assertFalse(Path(str(output) + ".partial").exists())

    def test_native_converter_handles_four_stem_bs_roformer(self) -> None:
        filename = "model_bs_roformer_ep_17_sdr_9.6568.ckpt"
        candidates = [
            INSTALLED_MODELS / "bs-roformer-4" / filename,
            ROOT / ".cache" / "research" / "model-candidates" / "weights" / filename,
        ]
        original = next((path for path in candidates if path.is_file()), None)
        reference = DATA / "bs-roformer-4.safetensors"
        if original is None or not reference.is_file():
            self.skipTest("four-stem BS-RoFormer original/reference fixture not present")
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "bs-roformer-4.safetensors"
            result = subprocess.run([
                str(MODEL_CONVERTER), "--arch", "bs-roformer", "--input", str(original), "--output", str(output),
            ], capture_output=True, text=True, timeout=180)
            self.assertEqual(result.returncode, 0, result.stderr)
            complete = [json.loads(line[len("COMPLETE "):]) for line in result.stdout.splitlines() if line.startswith("COMPLETE ")]
            self.assertEqual(complete, [{"arch": "bs-roformer", "tensors": 1339, "payloadBytes": 263408200}])
            with reference.open("rb") as handle:
                header_bytes = struct.unpack("<Q", handle.read(8))[0]
            with output.open("rb") as handle:
                self.assertEqual(header_bytes, struct.unpack("<Q", handle.read(8))[0])
            self.assertEqual(output.stat().st_size, reference.stat().st_size)
            with output.open("rb") as handle:
                output_digest = hashlib.file_digest(handle, "sha256").hexdigest()
            with reference.open("rb") as handle:
                reference_digest = hashlib.file_digest(handle, "sha256").hexdigest()
            self.assertEqual(output_digest, reference_digest)
            self.assertFalse(Path(str(output) + ".partial").exists())

    def test_native_converter_handles_mdx23c_drumsep(self) -> None:
        filename = "aufr33-jarredou_DrumSep_model_mdx23c_ep_141_sdr_10.8059.ckpt"
        candidates = [
            INSTALLED_MODELS / "mdx23c-drumsep" / filename,
            ROOT / ".cache" / "research" / "mdx23c-metal" / "weights" / filename,
        ]
        original = next((path for path in candidates if path.is_file()), None)
        reference = DATA / "mdx23c-drumsep.safetensors"
        if original is None or not reference.is_file():
            self.skipTest("MDX23C DrumSep original/reference fixture not present")
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "mdx23c-drumsep.safetensors"
            result = subprocess.run([
                str(MODEL_CONVERTER), "--arch", "mdx23c", "--input", str(original), "--output", str(output),
            ], capture_output=True, text=True, timeout=180)
            self.assertEqual(result.returncode, 0, result.stderr)
            complete = [json.loads(line[len("COMPLETE "):]) for line in result.stdout.splitlines() if line.startswith("COMPLETE ")]
            self.assertEqual(complete, [{"arch": "mdx23c", "tensors": 319, "payloadBytes": 437514496}])
            with reference.open("rb") as handle:
                header_bytes = struct.unpack("<Q", handle.read(8))[0]
            with output.open("rb") as handle:
                self.assertEqual(header_bytes, struct.unpack("<Q", handle.read(8))[0])
            self.assertEqual(output.stat().st_size, reference.stat().st_size)
            with output.open("rb") as handle:
                output_digest = hashlib.file_digest(handle, "sha256").hexdigest()
            with reference.open("rb") as handle:
                reference_digest = hashlib.file_digest(handle, "sha256").hexdigest()
            self.assertEqual(output_digest, reference_digest)
            self.assertFalse(Path(str(output) + ".partial").exists())

    def test_native_converter_handles_melband_restoration_models(self) -> None:
        cases = [
            ("melband-dereverb", "dereverb_mel_band_roformer_anvuew_sdr_19.1729.ckpt", "melband-dereverb.safetensors"),
            ("melband-denoise", "denoise_mel_band_roformer_aufr33_sdr_27.9959.ckpt", "melband-denoise.safetensors"),
        ]
        with tempfile.TemporaryDirectory() as temporary:
            for model_id, filename, reference_name in cases:
                with self.subTest(model=model_id):
                    candidates = [
                        INSTALLED_MODELS / model_id / filename,
                        ROOT / ".cache" / "research" / "model-candidates" / "weights" / filename,
                    ]
                    original = next((path for path in candidates if path.is_file()), None)
                    reference = DATA / reference_name
                    if original is None or not reference.is_file():
                        self.skipTest(f"{model_id} original/reference fixture not present")
                    output = Path(temporary) / f"{model_id}.safetensors"
                    result = subprocess.run([
                        str(MODEL_CONVERTER), "--arch", "mel_band_roformer",
                        "--input", str(original), "--output", str(output),
                    ], capture_output=True, text=True, timeout=180)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    complete = [json.loads(line[len("COMPLETE "):]) for line in result.stdout.splitlines() if line.startswith("COMPLETE ")]
                    self.assertEqual(complete, [{"arch": "mel_band_roformer", "tensors": 672, "payloadBytes": 456405576}])
                    with reference.open("rb") as handle:
                        header_bytes = struct.unpack("<Q", handle.read(8))[0]
                    with output.open("rb") as handle:
                        self.assertEqual(header_bytes, struct.unpack("<Q", handle.read(8))[0])
                    self.assertEqual(output.stat().st_size, reference.stat().st_size)
                    with output.open("rb") as handle:
                        output_digest = hashlib.file_digest(handle, "sha256").hexdigest()
                    with reference.open("rb") as handle:
                        reference_digest = hashlib.file_digest(handle, "sha256").hexdigest()
                    self.assertEqual(output_digest, reference_digest)
                    self.assertFalse(Path(str(output) + ".partial").exists())


if __name__ == "__main__":
    unittest.main()
