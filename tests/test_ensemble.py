#!/usr/bin/env python3
"""Fast guards for Stemline's additive ensemble feature.

The numerical behaviour is covered by tests/ensemble_mixer_test.cpp (built with
-DSTEMLINE_BUILD_TESTS=ON) and by the opt-in tests/ensemble_e2e_test.cpp, which
renders the real native MLX helpers. These checks keep the catalog, build and
wiring aligned without needing weights or a GPU.
"""

from __future__ import annotations

import json
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CATALOG = ROOT / "resources" / "models.json"
SOURCE = ROOT / "Source"
FOUR_STEM_IDS = {"vocals", "drums", "bass", "other"}


class EnsembleCatalogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        catalog = json.loads(CATALOG.read_text())
        cls.models = catalog["models"]
        cls.groups = catalog["groups"]
        cls.eligible = [model for model in cls.models if set(model["stemIds"]) == FOUR_STEM_IDS]

    def test_three_four_stem_models_are_ensemble_eligible(self) -> None:
        self.assertEqual([model["id"] for model in self.eligible], ["htdemucs-4", "scnet-small", "bs-roformer-4"])
        # The two-stem vocal specialist is deliberately not blended with a
        # four-stem model because its "other" contains drums and bass.
        specialist = next(model for model in self.models if model["id"] == "bs-roformer-vocals")
        self.assertEqual(specialist["stemIds"], ["vocals", "other"])
        self.assertEqual(self.eligible[2]["stemIds"], ["vocals", "drums", "bass", "other"])

    def test_eligible_models_match_the_ui_contract(self) -> None:
        self.assertEqual(self.eligible[0]["stemIds"], ["vocals", "drums", "bass", "other"])
        self.assertEqual(self.eligible[1]["stemIds"], ["vocals", "drums", "bass", "other"])

    def test_only_the_4_stem_group_has_enough_compatible_models_for_ensemble(self) -> None:
        supports_ensemble = {}
        for group in self.groups:
            members = [model for model in self.eligible if model["group"] == group["id"]]
            supports_ensemble[group["name"]] = len(members) > 1
        self.assertEqual(
            supports_ensemble,
            {"4-stem": True, "Vocals": False, "Drums": False, "Utils": False},
        )


class EnsembleWiringTests(unittest.TestCase):
    def test_blender_is_built_into_the_core_library(self) -> None:
        cmake = (ROOT / "CMakeLists.txt").read_text()
        self.assertIn("Source/Engine/EnsembleMixer.cpp", cmake)
        self.assertIn("STEMLINE_BUILD_TESTS", cmake)
        header = (SOURCE / "Engine" / "EnsembleMixer.h").read_text()
        self.assertIn('ensembleModelId = "ensemble"', header)
        self.assertIn("writeEnsembleResult", header)
        self.assertIn("blendEnsembleCaches", header)

    def test_weighted_additive_mix_normalises_per_stem(self) -> None:
        mixer = (SOURCE / "Engine" / "EnsembleMixer.cpp").read_text()
        self.assertIn("blend.weightA = 1.0f - mix;", mixer)
        self.assertIn("blend.weightB = mix;", mixer)
        self.assertIn("blend.weightA = 1.0f;", mixer)
        self.assertIn("blend.weightB = 1.0f;", mixer)
        self.assertIn('"ensemble"', mixer)
        self.assertIn('"mix"', mixer)
        self.assertIn('"partDirA"', mixer)
        self.assertIn('"partDirB"', mixer)

    def test_job_runs_both_models_then_blends_and_can_reblend(self) -> None:
        job = (SOURCE / "Engine" / "SeparationJob.cpp").read_text()
        self.assertIn("void SeparationJob::runEnsemble()", job)
        self.assertIn("void SeparationJob::runReblend()", job)
        self.assertIn("runEnsembleModel (*info, index, partDirectory", job)
        self.assertIn("writeEnsembleResult", job)
        self.assertIn("Mix updated", job)
        self.assertIn('getChildFile ("parts")', job)

    def test_processor_exposes_mix_only_reblend(self) -> None:
        processor = (SOURCE / "Plugin" / "StemlineProcessor.cpp").read_text()
        self.assertIn("startEnsembleReblend()", processor)
        self.assertIn("SeparationJob> (session, cache, targetMix, jobId)", processor)
        self.assertIn("ensembleDisplayName (modelA->name, modelB->name)", processor)

    def test_state_persists_ensemble_selection_pair_and_mix(self) -> None:
        session = (SOURCE / "Engine" / "Session.cpp").read_text()
        for key in ('"ensembleSelected"', '"ensemble"', '"modelAId"', '"modelBId"', '"mixAmount"'):
            self.assertIn(key, session)
        self.assertIn("defaultEnsembleSettings()", session)

    def test_editor_has_ensemble_tab_selectors_and_resettable_mix_slider(self) -> None:
        editor = (SOURCE / "UI" / "StemlineEditor.cpp").read_text()
        self.assertIn('ensembleTab ("Ensemble"', editor)
        self.assertIn("class MixSlider", editor)
        self.assertIn("class SelectorButton", editor)
        self.assertIn("class EnsembleTab", editor)
        self.assertIn("void selectEnsemble()", editor)
        self.assertIn("void chooseEnsembleModel", editor)
        self.assertIn("void ensembleMixChanged", editor)
        self.assertIn("void drawEnsembleBar", editor)
        self.assertIn("setFromNormalized (0.5f)", editor)
        self.assertIn("startEnsembleReblend()", editor)
        self.assertIn("Re-blending mix", editor)

    def test_editor_groups_models_and_scopes_ensemble_to_eligible_groups(self) -> None:
        editor = (SOURCE / "UI" / "StemlineEditor.cpp").read_text()
        catalog = (SOURCE / "ModelCatalog.h").read_text()
        self.assertIn("struct ModelGroup", catalog)
        self.assertIn("modelsInGroup", catalog)
        self.assertIn("groupSupportsEnsemble", catalog)
        self.assertIn("ensembleModelsInGroup", catalog)
        self.assertIn("class GroupTab", editor)
        self.assertIn("void selectGroup (const juce::String& groupId)", editor)
        self.assertIn("ModelCatalog::groupSupportsEnsemble (activeGroupId)", editor)
        self.assertIn("ModelCatalog::ensembleModelsInGroup (activeGroupId)", editor)
        self.assertIn("models[i].groupId == activeGroupId", editor)
        self.assertIn("ensembleTab.setVisible (showEnsembleTab)", editor)

    def test_render_cache_parses_ensemble_metadata(self) -> None:
        cache = (SOURCE / "Engine" / "RenderCache.cpp").read_text()
        self.assertIn('json::prop (manifest, "ensemble"', cache)
        self.assertIn("hasUsableEnsembleParts", cache)
        self.assertIn('json::prop (ensemble, "partDirA"', cache)
        self.assertIn('json::prop (ensemble, "partDirB"', cache)


class EnsembleEngineTests(unittest.TestCase):
    BINARY = ROOT / "build" / "stemline_engine_tests"

    @unittest.skipUnless(BINARY.exists(), "native engine tests are not built")
    def test_native_engine_suite(self) -> None:
        result = subprocess.run([str(self.BINARY)], capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
        self.assertIn("All ensemble engine tests passed.", result.stdout)


if __name__ == "__main__":
    unittest.main()
