#!/usr/bin/env python3
"""Fast wiring checks for the native MelBand restoration backend."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class MelBandWiringTests(unittest.TestCase):
    def test_catalog_lists_de_reverb_and_de_noise_restoration_models(self) -> None:
        models = {model["id"]: model for model in json.loads((ROOT / "resources" / "models.json").read_text())["models"]}
        expected = {
            "melband-dereverb": ["noreverb", "reverb"],
            "melband-denoise": ["dry", "noise"],
        }
        for model_id, stems in expected.items():
            with self.subTest(model=model_id):
                model = models[model_id]
                self.assertEqual(model["architecture"], "mel_band_roformer")
                self.assertEqual(model["stemIds"], stems)
                self.assertGreaterEqual(model["bigshifts"], 1)

    def test_native_build_packages_and_launches_the_melband_helper(self) -> None:
        build = (ROOT / "scripts" / "build_native_mlx.sh").read_text()
        self.assertIn("native/mlx_melband_roformer.cpp", build)
        self.assertIn("stemline-mlx-melband", build)
        package = (ROOT / "scripts" / "package_native_runtime.sh").read_text()
        self.assertIn('"$BUILD_DIR/native/bin/stemline-mlx-melband"', package)
        self.assertIn('cp "$BUILD_DIR/native/bin/stemline-mlx-melband" "$OUT/bin/stemline-mlx-melband"', package)
        self.assertIn('"melband-dereverb", "melband-denoise"', package)
        job = (ROOT / "Source" / "Engine" / "SeparationJob.cpp").read_text()
        self.assertIn('architecture == "mel_band_roformer"', job)
        self.assertIn('getSiblingFile ("stemline-mlx-melband")', job)
        self.assertIn('return " --mb-job ";', job)
        self.assertIn("nativeJobNeedsModelId (nativeModel->architecture)", job)

    def test_catalog_configs_are_embedded_and_stems_are_registered(self) -> None:
        cmake = (ROOT / "CMakeLists.txt").read_text()
        catalog = (ROOT / "Source" / "ModelCatalog.cpp").read_text()
        for asset, filename in (
            ("melband_dereverb_yaml", "melband_dereverb.yaml"),
            ("melband_denoise_yaml", "melband_denoise.yaml"),
        ):
            self.assertIn(f"resources/configs/{filename}", cmake)
            self.assertIn(f'"{asset}"', catalog)
        app_paths = (ROOT / "Source" / "AppPaths.h").read_text()
        for stem in ("noreverb", "reverb", "dry", "noise"):
            self.assertIn(f'"{stem}"', app_paths)
        editor = (ROOT / "Source" / "UI" / "StemlineEditor.cpp").read_text()
        for stem in ("noreverb", "reverb", "dry", "noise"):
            self.assertIn(f'id == "{stem}"', editor)

    def test_converter_and_reference_python_converter_support_melband(self) -> None:
        converter = (ROOT / "native" / "model_convert.cpp").read_text()
        self.assertIn("recipesForMelBandRoformer", converter)
        self.assertIn('arch == "mel_band_roformer"', converter)
        self.assertIn("recipes.size() != 672", converter)
        self.assertTrue((ROOT / "native" / "convert_melband.py").is_file())
        helper = (ROOT / "native" / "mlx_melband_roformer.cpp").read_text()
        self.assertIn("computeMelLayout", helper)
        self.assertIn('"--mb-job"', helper)
        self.assertIn("slice_update_add", helper)
        self.assertIn('"modelType\\": \\"mel_band_roformer', helper)


if __name__ == "__main__":
    unittest.main()
