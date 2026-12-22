#!/usr/bin/env python3
"""Fast, dependency-free checks for Stemline's curated model catalog."""

from __future__ import annotations

import hashlib
import json
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CATALOG = ROOT / "resources" / "models.json"

CONFIG_FILES = {
    "htdemucs_4_yaml": "htdemucs_4.yaml",
    "scnet_small_yaml": "scnet_small.yaml",
    "bs_roformer_vocals_yaml": "bs_roformer_vocals.yaml",
    "bs_roformer_4_yaml": "bs_roformer_4.yaml",
    "mdx23c_drumsep_yaml": "mdx23c_drumsep.yaml",
    "melband_dereverb_yaml": "melband_dereverb.yaml",
    "melband_denoise_yaml": "melband_denoise.yaml",
}

# Pinned copies of configs from the validated MSST fork commit. Updating a config
# is a deliberate catalog change and must update its fingerprint.
CONFIG_SHA256 = {
    "htdemucs_4_yaml": "3c7198ee7bd023cdd5650439b951fa9631be05fbb6e9a1a047a0df2bc221073b",
    "scnet_small_yaml": "c3d6bde510a59a23c9ce2bdfc9dbcc0756804d9e20593c15f68eff8a257b751c",
    "bs_roformer_vocals_yaml": "42e5635ceab7287b83d9591c9880966f0b61cff26a0a40a29d236bacb32e5f2c",
    "bs_roformer_4_yaml": "d8afb980318d0c08b9c2e24a7adc00d4f3150320c127a7e4de861800d1321939",
    "mdx23c_drumsep_yaml": "1f019da093523d34b95912add62c5ab5467d5640c3361c0cbf7a3dcab2bdd4ab",
    "melband_dereverb_yaml": "66963a9d60756076506a230b4e503c553a3beb7b4e9a10e6bcc73dee9dbd4866",
    "melband_denoise_yaml": "4ed1e51a5af5013d705710b31d8d56a8c66d24f385a12155a1ab255c2d51cd5c",
}


class CatalogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.catalog = json.loads(CATALOG.read_text())
        cls.models = cls.catalog["models"]

    def test_schema_and_unique_ids(self) -> None:
        self.assertEqual(self.catalog["schema"], 1)
        ids = [model["id"] for model in self.models]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertGreaterEqual(len(ids), 3)
        self.assertEqual(sum(bool(model["recommended"]) for model in self.models), 1)

    def test_only_enabled_native_mlx_architectures(self) -> None:
        supported = {"htdemucs", "scnet", "bs_roformer", "mdx23c", "mel_band_roformer"}
        for model in self.models:
            self.assertIn(model["architecture"], supported, model["id"])
            self.assertTrue(model["tagline"])
            self.assertTrue(model["licenseLabel"])
            self.assertEqual(model["stemIds"], list(dict.fromkeys(model["stemIds"])))
            self.assertGreater(len(model["stemIds"]), 0)
            self.assertGreater(model["weightSizeBytes"], 10_000_000)
            self.assertGreaterEqual(model["bigshifts"], 1)

    def test_models_are_grouped_by_what_they_do(self) -> None:
        groups = self.catalog["groups"]
        self.assertEqual([group["name"] for group in groups], ["4-stem", "Vocals", "Drums", "Utils"])
        self.assertEqual(len({group["id"] for group in groups}), len(groups))
        for group in groups:
            self.assertTrue(group["id"])
            self.assertTrue(group["description"])
        expected = {
            "htdemucs-4": "4-stem",
            "scnet-small": "4-stem",
            "bs-roformer-4": "4-stem",
            "bs-roformer-vocals": "vocals",
            "mdx23c-drumsep": "drums",
            "melband-dereverb": "utils",
            "melband-denoise": "utils",
        }
        self.assertEqual({model["id"]: model["group"] for model in self.models}, expected)
        group_ids = {group["id"] for group in groups}
        self.assertTrue(all(model["group"] in group_ids for model in self.models))

    def test_weight_manifest_is_pinned(self) -> None:
        for model in self.models:
            with self.subTest(model=model["id"]):
                self.assertTrue(model["weightUrl"].startswith("https://"))
                self.assertRegex(model["weightSha256"], r"^[0-9a-f]{64}$")
                self.assertTrue(model["weightFilename"].endswith((".ckpt", ".th", ".pt", ".safetensors")))
                self.assertNotIn("/", model["weightFilename"])
                self.assertTrue(model["sourceUrl"].startswith("https://"))
                self.assertTrue(model["licenseUrl"].startswith("https://"))

    def test_bundled_configs_are_present_and_pinned(self) -> None:
        for model in self.models:
            with self.subTest(model=model["id"]):
                asset = model["configAsset"]
                self.assertIn(asset, CONFIG_FILES)
                path = ROOT / "resources" / "configs" / CONFIG_FILES[asset]
                self.assertTrue(path.is_file(), path)
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                self.assertEqual(digest, CONFIG_SHA256[asset])

    def test_embedded_config_assets_are_wired(self) -> None:
        cmake = (ROOT / "CMakeLists.txt").read_text()
        catalog_cpp = (ROOT / "Source" / "ModelCatalog.cpp").read_text()
        for asset, filename in CONFIG_FILES.items():
            self.assertIn(f"resources/configs/{filename}", cmake)
            self.assertIn(f'"{asset}"', catalog_cpp)

    def test_sizes_have_expected_units(self) -> None:
        sizes = {model["id"]: round(model["weightSizeBytes"] / 1024 / 1024) for model in self.models}
        self.assertEqual(sizes["htdemucs-4"], 80)
        self.assertEqual(sizes["scnet-small"], 40)
        self.assertEqual(sizes["bs-roformer-vocals"], 610)
        self.assertEqual(sizes["bs-roformer-4"], 503)
        self.assertEqual(sizes["mdx23c-drumsep"], 417)
        self.assertEqual(sizes["melband-dereverb"], 871)
        self.assertEqual(sizes["melband-denoise"], 871)

    def test_utility_restoration_models_publish_target_and_residual_stems(self) -> None:
        by_id = {model["id"]: model for model in self.models}
        dereverb = by_id["melband-dereverb"]
        denoise = by_id["melband-denoise"]
        self.assertEqual((dereverb["architecture"], dereverb["stemIds"]), ("mel_band_roformer", ["noreverb", "reverb"]))
        self.assertEqual((denoise["architecture"], denoise["stemIds"]), ("mel_band_roformer", ["dry", "noise"]))
        four_stem = {"vocals", "drums", "bass", "other"}
        self.assertFalse(four_stem <= set(dereverb["stemIds"]))
        self.assertFalse(four_stem <= set(denoise["stemIds"]))


if __name__ == "__main__":
    unittest.main()
