# Stemline

**Local, Apple Silicon stem separation inside your DAW or standalone.**

Stemline is a macOS ARA plug-in (Audio Unit and VST3) and a standalone desktop app that separate audio into stems on your Mac's GPU. Pick a model, download it, separate the clip or file, then balance, compare, drag stems into the DAW or a Finder folder, or export WAVs. Everything runs locally: no Python installation, no cloud service and no account.

![Stemline's track surface running as a VST3 ARA effect in REAPER 7.86](docs/images/stemline-overview.webp)

*Stemline as a VST3 ARA effect in REAPER 7.86: an Ensemble 50/50 blend of HTDemucs 4 and SCNet Small on a 5-second synthetic clip, restored from cache. The blue marker is the parked edit position.*

> **Status:** early-stage open-source prototype, version **0.4.0**, licensed **AGPLv3**. The VST3 route is tested in REAPER 7.86 on Apple Silicon. Release installers require **macOS 15 or newer** and are **unsigned and not notarized**; each user authorizes the installer on their own Mac.

## What it does

- **Seven local models:** 4-stem separation, vocal isolation, a six-piece drum split, de-reverb and de-noise. All inference runs through native C++ MLX/Metal helpers on the Apple GPU.
- **Ensemble:** blend any two of the three 4-stem models with a MIX slider. Re-blending cached results is fast and does not run the models again.
- **Live waveforms while it works:** the original clip's waveform appears before separation starts; predicted stems fill in as each chunk is delivered, with real progress and a Cancel button.
- **Mix in the plug-in:** per-stem faders, mute/solo and an Original A/B control. These changes are real-time and need no re-render.
- **Drag or export:** drag a ready stem lane, or a ready custom mix, straight into the DAW, onto the Desktop or into any Finder folder (moving works; the cached stem stays available). **Export WAVs** also writes individual stems and custom mixes such as Drumless or Bassless as 32-bit float WAVs.
- **Standalone desktop app:** open a WAV, AIFF, FLAC or MP3 file (or drop it on the window), separate it with the same models and native Metal helpers, audition the original or stems with the mixer, then export or drag files out. No DAW or ARA host is required.
- **Stays local:** model weights are downloaded from their publishers, SHA-256 verified and converted locally. No weights are bundled with Stemline.
- **Restores with your project:** the selected model, cached stems, ensemble mix and mixer state are saved in the ARA archive; reopening the REAPER project restores them without re-rendering.

Outside ARA, or before binding, the plug-in passes audio through untouched.

## Requirements

- **Apple Silicon Mac (arm64).** The prebuilt release installer requires **macOS 15 or newer**; it was verified on macOS 27.2.1, Apple M4, 16 GB.
- An **ARA host** for the AU/VST3 plug-ins. REAPER 7.86 is the host exercised here through VST3; the AU is installed too but has not been host-tested. The **standalone desktop app** needs no DAW or ARA host.
- **Internet and disk space for models** (see [Models](#models)); converted weights take additional local space.
- Memory for rendered stems: cached stems are held in RAM, so long clips and larger models need more time and memory. Start with short clips while evaluating.

## Try it

### 1. Install

1. Open the [Releases page](https://github.com/lucianodato/stemline/releases) and choose the latest release.
2. Download `Stemline-<version>-macOS-arm64.pkg` and `Stemline-<version>-macOS-arm64.pkg.sha256`.
3. Verify the download from the folder containing both files:

   ```bash
   shasum -a 256 -c Stemline-<version>-macOS-arm64.pkg.sha256
   ```

4. **Control-click (or right-click) the `.pkg` and choose Open**, then follow the installer and authorize it with an administrator password. (Because the package is unsigned, a plain double-click may be stopped by Gatekeeper the first time.) The installer shows a Customize step where the **VST3 plug-in**, **Audio Unit plug-in** and **Standalone desktop app** are all selected by default and can each be deselected; the shared native runtime is required. You can also run from a terminal:

   ```bash
   sudo installer -pkg Stemline-<version>-macOS-arm64.pkg -target /
   ```

   It installs (AU/VST3/app are optional and selected by default):
   - `/Library/Audio/Plug-Ins/VST3/Stemline.vst3` — VST3 (the host-tested route)
   - `/Library/Audio/Plug-Ins/Components/Stemline.component` — Audio Unit
   - `/Applications/Stemline.app` — standalone desktop app
   - `/Library/Application Support/Stemline/runtime/` — required native MLX/Metal runtime, helpers and licences

5. Release packages are ad-hoc signed only and not Developer ID signed or notarized. Once you approve the installer, its post-install step clears Gatekeeper quarantine flags from the installed AU, VST3 and native runtime, so the plug-ins can load without a separate approval. If macOS still warns, allow Stemline under **System Settings → Privacy & Security**, then restart your DAW.
6. No model weights are included in the installer; download the model you want inside the plug-in.

### 2. Use the standalone desktop app (optional)

The standalone app reuses the installed native runtime and models; it does not need REAPER.

1. The release installer includes the standalone app as a selected-by-default, opt-outable choice (`/Applications/Stemline.app`). For a local build, run `scripts/build_desktop.sh` (or `scripts/build_plugin.sh`) and `scripts/install_local.sh`, which copies it to `~/Applications/Stemline.app`. You can also run the built app from `build/StemlineDesktop_artefacts/Release/Stemline.app`.
2. Open the app, press **Open audio...** or drop a mono/stereo WAV, AIFF, FLAC, MP3, M4A or OGG file anywhere on the window.
3. Choose a model, press **Separate clip**, and use **Play**/**Pause** to audition the original or stems. Use **Original**, the per-lane faders, mute and solo as in the plug-in.
4. Drag any ready stem lane or READY mix onto the Desktop or into any Finder folder, or use **Export WAVs**. Dragging moves the friendly-named drag file; the cached copy stays inside Stemline so the same stem or mix can be dragged again.

### 3. Separate a clip in REAPER

1. Open REAPER and put a mono or stereo audio item on a track. Time-stretched items are not supported.
2. Open the track's FX browser and add **VST3: Stemline (Luciano Dato)**. REAPER binds it in ARA mode automatically.
3. Choose a model in the plug-in. If it is not installed yet, press **Download model**; Stemline verifies the original's size and SHA-256, then converts it locally. For a blend, choose **Ensemble** in the 4-stem group.
4. Press **Separate clip**. The SOURCE waveform is already visible; predicted stems appear as chunks complete. You can **Cancel** while a job is running.
5. When the footer reports **Stems ready**, adjust faders, toggle **M**/**S**, or use **Original** to compare. These controls do not change exported audio.
6. Drag a ready stem lane straight into the DAW, or open **Export WAVs** to choose a folder for individual stems and custom mixes such as Drumless, Bassless or Vocalless. Untick the stems to leave out, press **Add mix**, then press **Export N files...** and pick a folder. A rendered mix becomes a READY row that you can drag into the DAW.
7. Save the REAPER project to keep the result. Reopening it restores the cached stems and mix state.

**If something does not work:** make sure the item is not time-stretched and check the project sample rate. If the project rate changes after rendering, run separation again.

## Models

| Model | Group | Outputs | Download | Notes |
|---|---|---|---:|---|
| **HTDemucs 4** | 4-stem | Vocals, Drums, Bass, Other | 80 MB | Default; fast all-rounder |
| **SCNet Small** | 4-stem | Vocals, Drums, Bass, Other | 40 MB | Quick, more articulated split |
| **BS-RoFormer 4-Stem** | 4-stem | Vocals, Drums, Bass, Other | 503 MB | Heavier four-stem separator |
| **BS-RoFormer Vocals** | Vocals | Vocals, Other | 610 MB | Vocal isolation specialist; solo only |
| **MDX23C DrumSep** | Drums | Kick, Snare, Toms, Hi-Hat, Ride, Crash | 417 MB | Splits a drum stem into six kit pieces; solo only |
| **De-Reverb** | Utils | Dry (no reverb), Reverb | 871 MB | Restoration utility; solo only |
| **De-Noise** | Utils | Dry, Noise | 871 MB | Restoration utility; solo only |

Ensemble can blend any two of **HTDemucs 4**, **SCNet Small** and **BS-RoFormer 4-Stem**. Download sizes are the original checkpoints; converted weights are generated locally and use extra disk space. Model outputs are written as 32-bit float WAVs at the project/renderer sample rate.

Weights are **not bundled** and remain under their publishers' terms; several models have no documented redistribution terms. Check [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) before redistributing or using them commercially.

## Known limitations

- This is an early-stage prototype, tested mainly with synthetic mixes plus some real audio. It is not a sound-quality, long-track or performance benchmark, and hosts other than REAPER 7.86 have not been tested.
- Time-stretched items are explicitly unsupported and fail with a clear warning. One ARA source per plug-in instance, mono or stereo, up to 3 hours.
- Stems are fully decoded into RAM. Very long clips, ensembles and larger models need more memory and time; the first run of a model is slower while weights load.
- Output is 32-bit float WAV at the renderer rate, not the source's bit depth. Exported mixes are straight unity-gain sums of the selected stems; monitor faders, mute, solo and Original do not affect them.
- The installer is unsigned and the bundles are ad-hoc signed only. Developer ID signing and notarization are not done yet; each user approves the installer on their own Mac, and its post-install step clears Gatekeeper quarantine flags from the installed files. There is no auto-updater.

## Build from source

Prerequisites: Apple Silicon Mac (macOS 15+ for the pinned MLX 0.33.0 runtime), Xcode Command Line Tools, CMake 3.22+, Ninja, Git and [uv](https://docs.astral.sh/uv/). CMake downloads JUCE 8.0.15 at configure time.

```bash
git clone https://github.com/lucianodato/stemline.git
cd stemline
./scripts/bootstrap_sources.sh       # pinned ARA SDK + MSST fork
./scripts/bootstrap_backend.sh       # development Python 3.12 environment
./scripts/package_backend.sh         # stages the Python/MLX runtime (also supplies MLX headers/libs)
./scripts/build_native_mlx.sh        # native MLX helpers + C++ model converter
./scripts/build_plugin.sh            # Release AU + VST3 + desktop app build (ad-hoc signed)
./scripts/build_desktop.sh            # Desktop app only
./scripts/install_local.sh           # per-user install of the bundles + native runtime
```

For architecture, tests, packaging, CI details and the full verification history, see the [development log](docs/development-log.md) and [publication readiness record](docs/github-release-readiness.md).

## License

Stemline's original source code and compiled plug-in are licensed under the **GNU Affero General Public License, version 3 (AGPLv3)**, Copyright (C) 2026 Luciano Dato. See [LICENSE](LICENSE) and [NOTICE](NOTICE).

Stemline uses [JUCE](https://github.com/juce-framework/JUCE) 8.0.15 under its **AGPLv3 open-source option**; a commercial JUCE licence is the alternative for distributions that cannot meet the AGPLv3 conditions. Third-party components keep their own licences (see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)). Trained model weights are not covered by the AGPL, are not distributed with Stemline, and remain subject to their publishers' terms.

Stemline is an independent project and is not affiliated with or endorsed by REAPER, Meta, Apple, Celemony, iZotope, Boris FX or the model publishers.
