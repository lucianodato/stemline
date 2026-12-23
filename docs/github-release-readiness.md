# GitHub publication and desktop-app readiness record

Audit date: 2026-12-21. Publication update: 2026-12-22. This is an engineering
checklist and record, not legal advice. See [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md)
for the provenance inventory, [LICENSE](../LICENSE) for Stemline's own licence,
and the full-text third-party licences under `resources/licenses/`.

## Short answer

**Source publication:** done. Stemline is published as a public GitHub
repository at <https://github.com/lucianodato/stemline> on the default branch
`main`. The ignore rules keep generated, vendored and weight artifacts out of
git, so the public source surface fits normal git with no Git LFS required.
Internal QA evidence under `docs/qa/` (and scratch material under `qa-work/`)
is excluded from the public repository; the seven QA screenshots referenced by
the archived [development log](development-log.md) live in `docs/images/qa/`.
The README is a short user-facing guide; the original long-form notes are kept
in [`docs/development-log.md`](development-log.md) with a historical banner.
The initial audit's hard gate—choosing
and adding a project licence—is closed: Stemline's original code is licensed
under **GNU AGPLv3**, Copyright (C) 2026 Luciano Dato, with the complete
licence text in the root [`LICENSE`](../LICENSE).

**Public binary release:** automated by the release workflow. The runtime does
not need Python to download, convert or separate; downloaded originals are
converted locally by the installed C++ tool. The workflow builds an Apple
Silicon installer at `dist/Stemline-<version>-macOS-arm64.pkg` with a matching
`.sha256` file. The prebuilt installer requires **macOS 15 or newer**: it is
explicitly targeted at macOS 15.0 and linked against MLX 0.33.0's macOS 15
arm64 wheel, and the native helpers/`libmlx.dylib` have a minimum OS of 15.0
even though CMake's nominal deployment target is 13.0. The build job defaults
to GitHub-hosted `macos-15`; the verification runs described below used the
workflow's self-hosted override because hosted macOS jobs were queued and
cancelled at publication time. The installer places the AU and
VST3 bundles system-wide and the native MLX runtime under
`/Library/Application Support/Stemline/runtime`. The bundles are ad-hoc signed
and the installer package is unsigned: **no Developer ID signing or
notarization is done yet**, so each user approves the installer on their own
Mac (Control-click the `.pkg` and choose Open, or allow it in System
Settings). Once approved, the installer's top-level postinstall clears
Gatekeeper quarantine flags from the installed AU and VST3 bundles and the
native runtime; no self-signed or ad-hoc installer certificate is used. No
model weights are bundled.
Redistribution rights for the trained weights are not established, so
Stemline fetches originals from their publishers at runtime and never ships
raw or converted checkpoints.

**Still open:** Developer ID signing and notarization of the installed
payloads (and a signed installer) before presenting a frictionless binary;
the model-weight redistribution decision for any future bundled or paid
offering; observing a GitHub-hosted `macos-15` run complete (the configured
default, but hosted macOS jobs did not start during publication); and a
clean-Mac install plus in-DAW smoke test from the release `.pkg`, including
observing its postinstall quarantine cleanup.

## First publication verification (2026-12-22)

- **Repository:** public at <https://github.com/lucianodato/stemline>, default
  branch `main`; GitHub detects the root licence as **AGPL-3.0**. Source is
  committed and pushed; internal QA evidence and local media are excluded.
- **Workflow, artifact-only:** [Release installer run
  51161691607](https://github.com/lucianodato/stemline/actions/runs/51161691607)
  (`workflow_dispatch`, success). It built the AU/VST3 bundles and six native
  helpers, passed all eight native test binaries and 33 fast Python tests, and
  uploaded the Actions artifact `Stemline-0.3.0-macOS-arm64`
  (54,126,150 bytes). Downloaded artifact verified: `.sha256` OK
  (`7ad0eacddf8ea8485a8bdc7886ff370aadb927260d9aed2863367f7066181f0d`);
  29 real payload files; every Mach-O payload binary reports minimum macOS
  **15.0**; both bundles pass `codesign --verify --deep --strict` (ad-hoc);
  the `.pkg` is unsigned; AGPL text and `NOTICE` match the repository;
  licences are present; no weights or models are included.
- **Workflow, published release:** [Release installer run
  51163526254](https://github.com/lucianodato/stemline/actions/runs/51163526254)
  (`release: published`, success). The build job produced the artifact and the
  `ubuntu-latest` follow-up job re-verified its checksum and attached both
  files to the pre-release [Stemline
  v0.3.0](https://github.com/lucianodato/stemline/releases/tag/v0.3.0).
  Downloaded release assets verified: `Stemline-0.3.0-macOS-arm64.pkg`
  (54,513,715 bytes) matches its `.sha256`
  (`3372b564b4540188add4d4fb07289beb83c1e5191ee4ec0b8f0ed08c8d82027c`);
  the same payload checks above hold (29 files, all Mach-O payloads minimum
  macOS 15.0, unsigned package, ad-hoc bundles, AGPL/`NOTICE`/third-party
  notices included, no weights/models). This asset was later replaced by the
  repackaged build with the quarantine-cleanup postinstall described under
  [Post-publication installer quarantine cleanup](#post-publication-installer-quarantine-cleanup-2026-12-23).
- **Runner note:** at publication time, GitHub-hosted macOS jobs on every
  available label stayed queued for more than 15 minutes and were cancelled
  without a runner being assigned, while `ubuntu-latest` started normally.
  Both successful runs therefore used a temporary self-hosted Apple Silicon
  runner on macOS 27.2.1 (M4), with the same workflow and explicit macOS 15.0
  deployment target. The runner was unregistered and removed, and the
  `STEMLINE_RUNNER` test variable was deleted, after verification. The
  workflow again defaults to GitHub-hosted `macos-15`; that hosted leg,
  including its `actions/setup-python` path, has not yet been observed to
  start successfully. The self-hosted leg was verified end to end.
- **Not yet exercised from the package:** installing the `.pkg` into `/Library`
  on a clean Apple Silicon Mac, loading the installed bundles in REAPER from
  that install, and downloading a model through the plug-in. Do not treat
  artifact validation as that host smoke test.

## Post-publication installer quarantine cleanup (2026-12-23)

The first v0.3.0 installer had no installer scripts. It was repackaged after
publication so the Gatekeeper flow matches the one used by Noise Repellent:
the installer remains unsigned, the user approves it on their own Mac
(Control-click the `.pkg` and choose **Open**, or allow it under System
Settings), and a top-level postinstall then clears Gatekeeper quarantine
flags from the files that installer placed on disk. No self-signed or ad-hoc
installer certificate is involved, and Developer ID signing and notarization
remain open.

- **Added:** `packaging/scripts/postinstall` clears xattrs with
  `/usr/bin/xattr -cr` on the installed AU and VST3 bundles and on
  `/Library/Application Support/Stemline/runtime`. It only touches those
  three package-owned paths and always exits 0. `scripts/build_pkg.sh` stages
  the script, passes `--scripts` to `pkgbuild`, and expands the finished
  product archive to verify that the executable script and all three paths
  are present. The release workflow performs the same archive check.
- **Tested:** `tests/test_packaged_runtime.py` runs the postinstall against a
  sandbox root with real `com.apple.quarantine` xattrs on the three installed
  targets (directories and files) and verifies they are gone; it also checks
  that missing targets still produce exit 0 and asserts the build and
  workflow wiring.
- **Repackaging provenance:** the published release payload was extracted
  from the original GitHub release asset (the verified macOS 15.0 build) and
  repackaged with the updated `main` scripts; host-built local artifacts
  require macOS 27.2 and were deliberately not used. The repackaged product
  archive reports `Status: no signature`, retains the ad-hoc AU/VST3
  signatures, and its 29-file payload is byte-for-byte identical to the
  original (same paths, modes and SHA-256 digests). The only structural
  difference is the added `Scripts/postinstall` with its `PackageInfo`
  `<scripts>` entry, plus the refreshed README/installer text.
- **Repackaged asset:** `Stemline-0.3.0-macOS-arm64.pkg`, SHA-256
  `c03e9d15abf0f93aef425f1074a118e08260e9170b0c7a953afbbacd2c186c2f`
  (the pre-repackaging checksum was
  `3372b564b4540188add4d4fb07289beb83c1e5191ee4ec0b8f0ed08c8d82027c`).
  The `.pkg` and `.sha256` were uploaded to the v0.3.0 release with
  `--clobber`, and the release notes now carry the new checksum and
  provenance note.
- **Not yet exercised:** a real `.pkg` install on a clean Mac with a
  quarantined download, approval in the GUI, and observing the postinstall
  output in the Installer log. The script is included and executable in the
  built archive, its behavior is tested in a sandbox, and the payload is
  unchanged from the audited release; actual Installer execution remains part
  of the clean-Mac smoke test.

## Repository hygiene

| Item | Status | Notes |
|---|---|---|
| Root project licence | **Added: GNU AGPLv3** | Root `LICENSE` is the complete, verbatim GNU Affero General Public License version 3 text, byte-identical to <https://www.gnu.org/licenses/agpl-3.0.txt> (SHA-256 `0d96a4ff68ad6d4b6f1f30f713b18d5184912ba8dd389f86aa7710db079abcb0`); keeping it free of a custom preamble lets GitHub's licence detector identify it as AGPL-3.0. Root `NOTICE` carries Stemline's copyright and licensing statement (Copyright (C) 2026 Luciano Dato). Third-party components keep their own licences; the AGPLv3 does not cover model weights. |
| JUCE obligation | **Addressed via the AGPLv3 option** | JUCE 8.0.15 is AGPLv3-or-commercial. Stemline uses JUCE under its AGPLv3 open-source option: the combined work is distributed under AGPLv3, the complete corresponding source is the public repository, and the root `LICENSE`, `NOTICE`, `THIRD_PARTY_NOTICES.md` and third-party texts travel with the source and the packaged runtime. A commercial JUCE licence is the alternative for any distribution that cannot meet the AGPLv3 conditions. |
| Generated builds and environments | Protected | `.gitignore` excludes `build/`, `build-*`, `.venv/`, `.cache/`, `.test-data/`, local `models/`, logs, bytecode and compiled Python caches. It also excludes packaged installer output (`dist/`, `*.pkg`), local audio media and REAPER projects (`*.wav`, `*.mp3`, `*.m4a`, `*.flac`, `*.aiff`, `*.aif`, `*.rpp`), and the internal QA directories `docs/qa/` and `qa-work/`. |
| Large weights | Excluded | `*.th`, `*.ckpt`, `*.safetensors` and `*.onnx` are ignored. Converted MLX weights under `build/`, `.test-data/` and Application Support must never be force-added. The release `.pkg` does not contain weights. |
| Third-party checkouts | Excluded and reproducible | `vendor/ARA_SDK` and `vendor/Music-Source-Separation-Training` are nested git checkouts with their own `.git` metadata. They are ignored in the root repo. `scripts/bootstrap_sources.sh` recreates them; ARA is pinned to `0005c532bb03eb210e7bb490329fc6d7ba1792c7`, MSST to `ab0d74632b7acdaa691070c3f3a0a0ddc1461f99`, and the optional preview patch is applied idempotently. JUCE stays a CMake-pinned FetchContent dependency at `8.0.15`. |
| Native weight preparation | Implemented | `native/model_convert.cpp` builds the pure-C++ `stemline-model-convert` runtime tool. It needs no Python, PyTorch, NumPy or MLX and reproduces the reference safetensors files (the original three byte-for-byte; the four later models are parity-checked and regenerate deterministically). The installed `ModelManager` launches it automatically after a verified download or when a converted cache is missing, with progress and logged retry diagnostics. The Python converters in `native/` remain developer-only reference fixtures. |
| Attribution files | Added and updated | Root `LICENSE`, `NOTICE`, `THIRD_PARTY_NOTICES.md`, third-party licence/notice texts under `resources/licenses/`, and native-runtime packaging/installation of those texts. The runtime carries the AGPLv3 text as `licenses/Stemline-AGPL-3.0.txt` and the project statement as `licenses/Stemline-NOTICE.txt`; the installer's license pane shows the AGPLv3 text and the readme pane names the on-disk licence location. |
| Internal QA evidence | Excluded from the public repo | `docs/qa/` holds internal QA reports, screenshots, REAPER projects and job snapshots and is ignored; `qa-work/` is ignored scratch. The README is a concise user guide; detailed notes, QA rows and long-form walkthroughs live in [`docs/development-log.md`](development-log.md), which links only the seven selected QA screenshots copied to `docs/images/qa/`. Those screenshots are normal public repo content. Local clip, export-folder and project names in the retained screenshots were replaced with generic labels (for example `Untitled clip.wav` and `export-folder`); unreferenced screenshots with local media names were moved out of the public tree. Pristine originals stay under the ignored `docs/qa/unpublished-images/`. |
| Secrets and private data | No credentials or local media intended | `.venv`, caches, `.test-data`, `docs/qa`, `qa-work`, local audio media and REAPER projects are ignored. The public snapshot was scanned and visually reviewed for credentials, local paths, logs, job directories and personal REAPER project content before publishing; never use `git add -f` to bypass the ignore rules. |
| CI | Implemented: release workflow | `.github/workflows/release.yml` runs on `release: [published]` and on `workflow_dispatch`. The build job targets GitHub-hosted `macos-15` (arm64) by default, installs the pinned MLX 0.33.0 macOS 15 arm64 wheel through Python 3.12 (build-time headers/libs only), bootstraps the pinned sources, builds the AU/VST3 bundles and eight fast native test binaries (via `STEMLINE_BUILD_TESTS=ON`), runs those eight tests (engine, stem files, mixdown, waveform, model sources, original playback, rendered mixdowns, separation job), then runs the fast Python guard suites (`tests.test_ensemble`, `tests.test_catalog`, `tests.test_worker_protocol`, `tests.test_waveform_envelopes`, `tests.test_packaged_runtime`; the packaged-runtime guards include the system-wide release runtime fallback, AGPLv3 licence/notice shipping in the runtime and installers, and the postinstall quarantine cleanup), builds the native helpers, stages the runtime with licences, builds the `.pkg` and its `.sha256`, verifies the checksum and payload (AGPLv3 text present, no weights), expands the product archive to assert the executable `Scripts/postinstall` covers the installed plug-ins and runtime, and uploads the `Stemline-<version>-macOS-arm64` Actions artifact. On a published release, a follow-up `ubuntu-latest` job re-checks the checksum and attaches both files with `gh release upload --clobber`. The build runner defaults to GitHub-hosted `macos-15`, but can be redirected to an Apple Silicon self-hosted runner by setting the repository variable `STEMLINE_RUNNER=self-hosted` or passing `runner=self-hosted` to `workflow_dispatch`; the workflow pins the macOS 15.0 target explicitly either way. It is a release pipeline, not a pull-request matrix; the weights-/GPU-dependent native parity suite (`tests.test_native_mlx`) and Python MLX-reference suite (`tests.test_mlx_backend`) remain opt-in and local. Both runs verified on 2026-12-22 used a temporary self-hosted Apple Silicon runner because GitHub-hosted macOS jobs did not start; see [First publication verification](#first-publication-verification-2026-12-22). The GitHub-hosted `macos-15` default remains configured but unobserved. |
| Release automation | Implemented: ad-hoc signed `.pkg` | `scripts/build_pkg.sh` produces `dist/Stemline-<version>-macOS-arm64.pkg` and `dist/Stemline-<version>-macOS-arm64.pkg.sha256`; the version comes from `project(Stemline VERSION ...)` in `CMakeLists.txt` (currently 0.4.0, runtime 0.4.0-native). A release tag must match `v<version>` or `<version>`. The package installs the native runtime under `/Library/Application Support/Stemline/runtime` (including `licenses/` and `manifest.json`) and offers three selected-by-default, opt-outable component choices: AU under `/Library/Audio/Plug-Ins/Components/`, VST3 under `/Library/Audio/Plug-Ins/VST3/`, and the standalone app at `/Applications/Stemline.app`. It contains no weights. The always-installed runtime component package carries one top-level postinstall (`packaging/scripts/postinstall`) that clears Gatekeeper quarantine flags from every installed component and runtime path after the user approves the unsigned installer. The prebuilt package requires **macOS 15 or newer** on Apple Silicon because it links MLX 0.33.0's macOS 15 arm64 wheel (native helpers/`libmlx` minimum OS 15.0; CMake's nominal deployment target remains 13.0). The workflow sets `MACOSX_DEPLOYMENT_TARGET=15.0`, `STEMLINE_EXTRA_CMAKE_ARGS=-DCMAKE_OSX_DEPLOYMENT_TARGET=15.0` and the macOS 15 MLX wheel explicitly, and `scripts/build_pkg.sh` refuses binaries whose minimum OS is newer than 15.0, so a host-only local build cannot be mislabelled as the release installer. The bundles are ad-hoc signed only and the product archive is not Developer ID signed or notarized. Optional `STEMLINE_CODESIGN_IDENTITY` / `STEMLINE_INSTALLER_IDENTITY` hooks exist for a future signed build but are not configured in CI. There is no Sparkle/update feed; the standalone desktop app is built as the `StemlineDesktop` CMake target, included in the `.pkg` as an opt-outable choice, and installed locally by `scripts/install_local.sh`. |

A fresh clone will contain Stemline-authored code, tests, docs, scripts,
embedded configs and licence notices only. It will not contain the ignored
third-party checkouts, weights or internal QA evidence. To build locally:

```bash
scripts/bootstrap_sources.sh       # pinned ARA SDK + optional Python reference fork
scripts/package_backend.sh         # stages MLX 0.33.0 headers/libs for the native build (and the optional Python reference runtime)
scripts/build_native_mlx.sh        # native MLX helpers and C++ model converter from source
scripts/build_plugin.sh            # fetches pinned JUCE 8.0.15 into build/
scripts/package_native_runtime.sh  # stages build/StemlineNativeRuntime with licences
scripts/install_local.sh           # native-only per-user install; Python is not copied by default
# or, to build the release installer from the local build products:
scripts/build_pkg.sh               # writes dist/Stemline-<version>-macOS-arm64.pkg (+ .sha256)
```

`scripts/build_native_mlx.sh` needs MLX 0.33.0 headers and libraries; by
default it reads them from `build/StemlineRuntime/app/site-packages/mlx` as
staged by `scripts/package_backend.sh`, or from `STEMLINE_MLX_ROOT` when set.
The release workflow installs MLX 0.33.0's macOS 15 arm64 wheel into
`build/mlx-python` with pip, for build-time headers and libraries only, rather
than building the optional Python runtime. `scripts/install_local.sh` stages the native-only
runtime (~245 MB of helpers, converter and MLX/Metal libraries) under
`~/Library/Application Support/Stemline/runtime`; it does not copy Python or
pre-converted weights. The in-tree `build/StemlineRuntime` Python payload is
only for the optional developer/Python reference path, not for the installed
product.

The installer no longer copies converted weights from `build/`. After a user
downloads and verifies an original checkpoint, the installed plug-in runs
`stemline-model-convert` locally and emits `native.safetensors` beside it.
Converted files are machine-local caches/derivatives, not source or release
assets.

## Model-weight position

The catalog contains seven third-party trained models. Their code lineages
being MIT (or otherwise permissive) does not by itself prove that the
parameter files may be redistributed or bundled commercially. Details and
source URLs are in [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md).
Practical policy for the public repository and current release artifacts:

1. Publish downloader/converter source and the original publisher URLs.
2. Do not commit or attach raw or converted weights; keep `.gitignore`
   protection and never bypass it for a release. The current release `.pkg`
   contains no weights.
3. A future release that bundles or mirrors weights would need documented
   redistribution permission for each model. The BS-RoFormer Vocals source
   repository exposed no licence in this audit and the MDX23C DrumSep mirror
   states no upstream weight licence, so those need the most scrutiny.
4. Keep the catalogue's existing “verify upstream terms” labels until that
   review closes. The AGPLv3 chosen for Stemline's original code does not
   grant rights to any third-party weights.

## Publication checklist

State at the 2026-12-22 publication update; the owner/Lead handles git and
GitHub operations.

1. **Licence — done.** AGPLv3 chosen for Stemline's original code, Copyright
   (C) 2026 Luciano Dato; full text in root `LICENSE`, project statement in
   root `NOTICE`; JUCE 8.0.15 used under the AGPLv3 open-source option.
   `README.md` and `THIRD_PARTY_NOTICES.md`
   describe the same position. A commercial JUCE licence remains the
   alternative if a future distribution cannot comply with AGPLv3.
2. **Naming and description — done.** Repository `lucianodato/stemline`,
   described as local, Apple Silicon stem separation inside your DAW. The
   README presents Stemline as an independent project and does not imply
   endorsement by Meta, Apple, Celemony or the model publishers.
3. **Repository — public on `main`.** The owner creates the public GitHub
   repository, reviews `git status` and the file list, commits and pushes.
   Pushing needs the owner's GitHub account/authentication and is handled
   outside this record.
4. **Binary releases — ad-hoc only.** The release workflow produces the
   installer described above. Gatekeeper approval is left to each user on
   their own Mac; the installer's postinstall only clears quarantine from the
   files it installs and is not a substitute for signing or notarization.
   Before promoting a frictionless public binary, replace ad-hoc signatures
   with Developer ID signing and notarization, confirm the installer still
   carries `LICENSE`, `THIRD_PARTY_NOTICES.md` and the third-party texts, and
   keep weights out of the archive. The
   installed converter prepares the user's own downloaded originals locally;
   the publisher URLs and appended terms labels still need a final review
   before a future release bundles anything.
5. **After the first release — partly verified.** The release workflow run
   succeeded, the release carries the `.pkg` and `.sha256` assets, and both
   were downloaded and verified (checksum, payload, macOS 15.0 minimum,
   licences, no weights); see [First publication
   verification](#first-publication-verification-2026-12-22). Still to do: a
   clean Apple Silicon Mac install from the release, loading the installed
   bundles in REAPER, and downloading a model in the plug-in; also observe a
   GitHub-hosted `macos-15` run once hosted macOS capacity is available.

## Desktop app: feasible, with a clear reuse boundary

Yes. The expensive part—the separation engines—is already a set of standalone
native command-line helpers that read WAV and emit stem WAVs plus JSON
events. A standalone macOS Apple Silicon app can call exactly the same
installed helpers and the native model converter; it does not need REAPER,
ARA or Python. It would not be a Windows/Intel app without separate backends,
because MLX Metal and the bundled runtime are arm64 macOS only.

What is reusable now:

- **Model library/downloader:** `ModelManager`, `ModelCatalog`, pinned configs,
  SHA-256 verification, progress and cancellation.
- **Job orchestration:** `SeparationJob` is a JUCE thread, not an ARA class. It
  already accepts a `juce::AudioFormatReader`; a desktop document can supply a
  reader for a file the user dropped instead of an ARA source reader.
- **Result handling and state:** `RenderCache`, `WaveformOverview`, `Session`
  mixer atomics/mute/solo/original A/B, final-waveform publication and export.
- **Native engines and protocol:** the native model helpers, resampling, live
  partial envelopes, progress events and manifest validation.

What is plug-in-specific and needs desktop work:

- **UI binding:** `StemlineAudioProcessorEditor` is constructed around
  `StemlineAudioProcessor`. The painting/editor implementation should be
  refactored behind a small controller/session interface so both the plug-in
  and a desktop window can host it, or a new desktop editor can reuse the
  drawing components.
- **Document lifecycle:** open/drop audio, recent files, save/load desktop
  projects, cancel/close cleanup and choosing where exports go. ARA archive
  persistence is replaced by ordinary files plus Stemline state.
- **Playback:** add a standalone JUCE audio device/transport source that
  renders the original or cached stems through the same mixer rules. The ARA
  playback renderer itself is host-timeline code and should not be embedded
  as-is.
- **Desktop packaging:** a `juce_add_gui_app` CMake target, app icon and
  metadata, runtime helpers embedded under `Contents/`, hardened-runtime
  signing with MLX dylibs/Metal resources, notarization and a `.dmg`/`.pkg`.
  Developer ID direct distribution is a more natural first target than the
  Mac App Store sandbox.

Suggested sequence:

1. **MVP:** standalone file-to-stems app on Apple Silicon: drop/select a WAV,
   choose/download a model, separate with live waveforms and progress, open
   the output folder, then add in-app auditioning/mixer.
2. **Polish:** shared editor refactor, drag-and-drop/multi-file queue, saved
   sessions, accessibility, cancellation and long-track memory work.
3. **Distribution:** notarized app with bundled native runtime, licences and
   model-terms policy, then optional in-app updates.

This is a feasible follow-on project rather than a small toggle on the VST3,
but the engines, model management and result model are already in place.
