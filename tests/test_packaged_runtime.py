#!/usr/bin/env python3
"""Guards for Stemline's self-contained Metal backend packaging."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INSTALLED_RUNTIME = Path.home() / "Library" / "Application Support" / "Stemline" / "runtime"


class PackagedRuntimeTests(unittest.TestCase):
    def test_runtime_resolver_never_falls_back_to_checkout_environment(self) -> None:
        app_paths = (ROOT / "Source" / "AppPaths.cpp").read_text()
        self.assertNotIn("sourceDir", app_paths)
        self.assertNotIn('".venv', app_paths)
        self.assertNotIn("/usr/bin/python3", app_paths)
        self.assertNotIn("SettingsStore", app_paths)
        self.assertIn('getChildFile ("python/bin/python3.12")', app_paths)
        self.assertIn('getChildFile ("app/msst")', app_paths)
        self.assertIn('getChildFile ("app/stemline_worker.py")', app_paths)
        self.assertIn("const bool nativeBackend = paths::nativeHelper().existsAsFile();", app_paths)
        self.assertIn("return pythonBackend || nativeBackend;", app_paths)
        cmake = (ROOT / "CMakeLists.txt").read_text()
        self.assertNotIn("STEMLINE_SOURCE_DIR", cmake)

    def test_release_installer_runtime_fallback(self) -> None:
        app_paths = (ROOT / "Source" / "AppPaths.cpp").read_text()
        self.assertIn('envOrEmpty ("STEMLINE_RUNTIME_DIR").isNotEmpty()', app_paths)
        self.assertIn('getChildFile ("runtime")', app_paths)
        self.assertIn('juce::File ("/Library/Application Support/Stemline/runtime")', app_paths)
        self.assertIn("userRuntime.isDirectory()", app_paths)
        self.assertIn("systemRuntime.isDirectory()", app_paths)

    def test_runtime_and_installers_ship_stemline_licence(self) -> None:
        licence = (ROOT / "LICENSE").read_bytes()
        self.assertEqual(hashlib.sha256(licence).hexdigest(), "0d96a4ff68ad6d4b6f1f30f713b18d5184912ba8dd389f86aa7710db079abcb0")
        licence_text = licence.decode()
        self.assertTrue(licence_text.startswith("                    GNU AFFERO GENERAL PUBLIC LICENSE"))
        self.assertIn("Version 3, 19 November 2007", licence_text)
        notice = (ROOT / "NOTICE").read_text()
        self.assertIn("Copyright (C) 2026 Luciano Dato", notice)
        self.assertIn("GNU Affero General Public License, version 3", notice)

        packager = (ROOT / "scripts" / "package_native_runtime.sh").read_text()
        self.assertIn('cp "$ROOT/LICENSE" "$OUT/licenses/Stemline-AGPL-3.0.txt"', packager)
        self.assertIn('cp "$ROOT/NOTICE" "$OUT/licenses/Stemline-NOTICE.txt"', packager)
        self.assertIn('cp "$ROOT/THIRD_PARTY_NOTICES.md" "$OUT/licenses/THIRD_PARTY_NOTICES.md"', packager)

        installer = (ROOT / "scripts" / "install_local.sh").read_text()
        self.assertIn('Stemline-AGPL-3.0.txt', installer)
        self.assertIn('Stemline-NOTICE.txt', installer)
        self.assertIn('THIRD_PARTY_NOTICES.md', installer)

        build_pkg = ROOT / "scripts" / "build_pkg.sh"
        if build_pkg.exists():
            pkg_script = build_pkg.read_text()
            self.assertIn('Stemline-AGPL-3.0.txt', pkg_script)
            self.assertIn('Stemline-NOTICE.txt', pkg_script)
            self.assertIn('THIRD_PARTY_NOTICES.md', pkg_script)

    def test_installer_offers_optional_components(self) -> None:
        distribution = (ROOT / "packaging" / "Distribution.xml.in").read_text()
        self.assertIn('customize="always"', distribution)
        for choice in ("vst3", "au", "standalone"):
            self.assertIn(f'choice id="{choice}"', distribution)
            self.assertIn(f'choice id="{choice}" title=', distribution)
            self.assertIn('selected="true"', distribution)
        self.assertIn('choice id="standalone" title="Standalone desktop app" selected="true"', distribution)
        self.assertIn('choice id="vst3" title="VST3 plug-in" selected="true"', distribution)
        self.assertIn('choice id="au" title="Audio Unit plug-in" selected="true"', distribution)
        self.assertIn('choice id="runtime" visible="false"', distribution)
        self.assertIn('Applications/Stemline.app', distribution)
        for plist in ("component-vst3.plist", "component-au.plist", "component-standalone.plist"):
            self.assertTrue((ROOT / "packaging" / plist).is_file(), plist)
        standalone_plist = (ROOT / "packaging" / "component-standalone.plist").read_text()
        self.assertIn("Applications/Stemline.app", standalone_plist)
        build_pkg = (ROOT / "scripts" / "build_pkg.sh").read_text()
        self.assertIn("StemlineDesktop_artefacts/Release/Stemline.app", build_pkg)
        self.assertIn("component-standalone.plist", build_pkg)
        self.assertIn("Stemline-${VERSION}-standalone.pkg", build_pkg)
        workflow = (ROOT / ".github" / "workflows" / "release.yml").read_text()
        self.assertIn("Applications/Stemline.app", workflow)
        self.assertIn("customize=\"always\"", workflow)

    def test_installer_postinstall_clears_gatekeeper_quarantine(self) -> None:
        script_path = ROOT / "packaging" / "scripts" / "postinstall"
        self.assertTrue(script_path.is_file(), "installer postinstall source is missing")
        self.assertTrue(os.access(script_path, os.X_OK), "installer postinstall must be executable")
        script = script_path.read_text()
        self.assertTrue(script.startswith("#!/bin/sh\n"))
        self.assertIn("/usr/bin/xattr -cr", script)
        self.assertIn("exit 0", script)

        installed = [
            "Library/Audio/Plug-Ins/Components/Stemline.component",
            "Library/Audio/Plug-Ins/VST3/Stemline.vst3",
            "Applications/Stemline.app",
            "Library/Application Support/Stemline/runtime",
        ]
        for relative in installed:
            self.assertIn(relative, script)

        build_pkg = (ROOT / "scripts" / "build_pkg.sh").read_text()
        self.assertIn('--scripts "$STAGE_SCRIPTS"', build_pkg)
        self.assertIn("packaging/scripts/postinstall", build_pkg)
        self.assertIn("Scripts/postinstall", build_pkg)
        workflow = (ROOT / ".github" / "workflows" / "release.yml").read_text()
        self.assertIn("Scripts/postinstall", workflow)

        if not Path("/usr/bin/xattr").exists():
            self.skipTest("/usr/bin/xattr is unavailable")
        quarantine = "0081;00000000;StemlineTest;00000000-0000-0000-0000-000000000000"
        with tempfile.TemporaryDirectory() as sandbox:
            root = Path(sandbox)
            marked: list[Path] = []
            for index, relative in enumerate(installed):
                directory = root / relative
                directory.mkdir(parents=True, exist_ok=True)
                payload = directory / f"payload-{index}.bin"
                payload.write_bytes(b"stub payload")
                for path in (directory, payload):
                    subprocess.run(
                        ["/usr/bin/xattr", "-w", "com.apple.quarantine", quarantine, str(path)],
                        check=True,
                    )
                    marked.append(path)

            env = dict(os.environ, STEMLINE_INSTALL_ROOT=sandbox)
            subprocess.run([str(script_path)], env=env, check=True, capture_output=True, text=True)

            for path in marked:
                listing = subprocess.run(
                    ["/usr/bin/xattr", str(path)], check=True, capture_output=True, text=True
                )
                self.assertNotIn("com.apple.quarantine", listing.stdout, f"quarantine survived on {path}")

        with tempfile.TemporaryDirectory() as empty_root:
            env = dict(os.environ, STEMLINE_INSTALL_ROOT=empty_root)
            result = subprocess.run(
                [str(script_path)], env=env, check=True, capture_output=True, text=True
            )
            self.assertEqual(result.returncode, 0)

    def test_lockfile_pins_every_transitive_package(self) -> None:
        lock = (ROOT / "backend" / "requirements-worker.lock.txt").read_text().splitlines()
        self.assertEqual(len(lock), 39)
        for line in lock:
            self.assertRegex(line, r"^[A-Za-z0-9_.-]+==[A-Za-z0-9_.+-]+$")
        pinned = {line.split("==", 1)[0].lower() for line in lock}
        for required in ("mlx", "torch", "numpy", "soundfile", "librosa", "soxr", "tqdm"):
            self.assertIn(required, pinned)

    def test_worker_and_installer_use_only_the_packaged_copy(self) -> None:
        worker = (ROOT / "backend" / "stemline_worker.py").read_text()
        self.assertIn('_BUNDLED_SITE_PACKAGES = Path(__file__).resolve().parent / "site-packages"', worker)
        self.assertIn("sys.path.insert(0, str(_BUNDLED_SITE_PACKAGES))", worker)
        packager = (ROOT / "scripts" / "package_backend.sh").read_text()
        self.assertIn("requirements-worker.lock.txt", packager)
        self.assertIn('"$STAGE/app/site-packages"', packager)
        self.assertIn('--link-mode copy', packager)
        installer = (ROOT / "scripts" / "install_local.sh").read_text()
        self.assertIn('RUNTIME_DST="$DATA_DIR/runtime"', installer)
        self.assertIn('cp -cR "$RUNTIME_SRC" "$RUNTIME_DST.new"', installer)
        self.assertIn('NATIVE_ONLY="${STEMLINE_NATIVE_ONLY:-1}"', installer)
        self.assertIn('Native-only install: Python interpreter/packages are not copied', installer)
        self.assertIn("Converted native weights are intentionally NOT copied", installer)
        self.assertNotIn('native/bs-roformer.safetensors"', installer)
        manager = (ROOT / "Source" / "Engine" / "ModelManager.cpp").read_text()
        self.assertIn('getSiblingFile ("stemline-model-convert")', manager)
        self.assertIn("--arch", manager)

    @unittest.skipUnless(INSTALLED_RUNTIME.exists(), "packaged runtime is not installed on this machine")
    def test_installed_runtime_is_relocatable_and_clean_environment_runs(self) -> None:
        manifest = json.loads((INSTALLED_RUNTIME / "manifest.json").read_text())
        self.assertEqual(manifest["name"], "Stemline Native MLX Runtime")
        self.assertEqual(manifest["version"], "0.4.0-native")
        self.assertEqual(manifest["architecture"], "arm64-apple-darwin")
        self.assertFalse(manifest["pythonRequired"])
        catalog_ids = {model["id"] for model in json.loads((ROOT / "resources" / "models.json").read_text())["models"]}
        self.assertTrue(set(manifest["models"]).issubset(catalog_ids))
        self.assertTrue({"bs-roformer-vocals", "bs-roformer-4", "scnet-small", "htdemucs-4", "mdx23c-drumsep"}.issubset(set(manifest["models"])))
        staged_manifest = ROOT / "build" / "StemlineNativeRuntime" / "manifest.json"
        if staged_manifest.is_file():
            staged = json.loads(staged_manifest.read_text())
            self.assertEqual(set(staged["models"]), catalog_ids)
        for link in INSTALLED_RUNTIME.rglob("*"):
            if link.is_symlink():
                target = link.resolve()
                self.assertTrue(target.is_relative_to(INSTALLED_RUNTIME.resolve()), f"{link} escapes the packaged runtime")
        for absent in ("python", "app/site-packages", "app/msst", "app/stemline_worker.py"):
            self.assertFalse((INSTALLED_RUNTIME / absent).exists(), absent)
        for helper in ("stemline-mlx-native", "stemline-mlx-mdx23c", "stemline-mlx-scnet", "stemline-mlx-htdemucs", "stemline-mlx-melband", "stemline-model-convert"):
            self.assertTrue(os.access(INSTALLED_RUNTIME / "app/native/bin" / helper, os.X_OK), helper)
        self.assertTrue((INSTALLED_RUNTIME / "app/native/lib/mlx.metallib").is_file())
        licences = INSTALLED_RUNTIME / "licenses"
        for name in ("MLX-MIT.txt", "ARA-SDK-APACHE-2.0.txt", "ARA-SDK-NOTICE.txt", "Demucs-MIT.txt", "MSST-MIT.txt", "SCNet-MIT.txt", "THIRD_PARTY_NOTICES.md"):
            notice = licences / name
            self.assertTrue(notice.is_file(), name)
            self.assertGreater(notice.stat().st_size, 500, name)


if __name__ == "__main__":
    unittest.main()
