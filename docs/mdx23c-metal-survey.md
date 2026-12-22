# External native-Apple MDX23C implementations found on GitHub

Follow-up check on 2026-12-21 after the first feasibility pass said MDX23C had
no Metal implementation. That statement was too strong. Several real
implementations exist; they were inspected by cloning their public repositories
into the ignored research cache. The benchmark figures below are the projects'
own reported measurements.

**Follow-up implemented:** Stemline now has its own native C++ MLX MDX23C
DrumSep backend, written from the MLX/PyTorch references rather than adopting
the external ggml or Python runtimes. See
[native-mlx-mdx23c.md](native-mlx-mdx23c.md). The descriptions below record the
external survey that led to it.

## 1. stems.cpp — C++/ggml with an explicit Metal backend (closest match)

- Repository: <https://github.com/betweentwomidnights/stems.cpp>
- Inspected commit: `4ba91464308357effbf1c4163733b998d59879b9` (2026-12-19).
- Licence: MIT for the code (Copyright 2026 ath / tinycrops and contributors).
- Native engine: C++ on a pinned ggml fork. `./build.sh metal` builds with
  `-DSTEMS_METAL=ON`; `docs/MDX.md` states everything between STFT and iSTFT
  runs in ggml on the selected backend, with host double-precision STFT.
- MDX23C evidence:
  - `src/tfc_tdf.cpp` implements `tfc_tdf` variants `mdx_net` and `mdx23c`;
    `mdx23c` follows ZFTurbo's `TFC_TDF_net` v3 (InstanceNorm, exact GELU,
    convolutions, 1x1 shortcuts, bottleneck TDF layers, concatenated skips).
  - `tools/convert_mdx.py` converts MDX23C PyTorch checkpoints to GGUF
    (`general.architecture = "tfc_tdf"`, `tfc_tdf.variant = "mdx23c"`).
  - The pinned MDX23C preset is **DrumSep by aufr33 and jarredou**, six stems:
    kick, snare, toms, hh, ride, crash. No Python is needed at inference time.
- Reported Apple Silicon result (`docs/MDX.md`, model card): on an Apple M4
  (32 GB), DrumSep/Metal at ggml `4ad3b30b` took 24.2 s for a 20 s clip with
  762 MB peak memory; full-clip SNR versus ZFTurbo's float32 PyTorch reference
  was 123.4–131.8 dB per stem with cosine 1.0000000. The project says Metal
  needs stems.cpp v0.1.5 or later (v0.1.4 hit an unsupported `PAD` op).
- Weights: original jarredou GitHub release is gone, but the project pins the
  Hugging Face mirror `Sucial/MSST-WebUI` revision `90b617b1` for
  `aufr33-jarredou_DrumSep_model_mdx23c_ep_141_sdr_10.8059.ckpt`
  (SHA-256 `d2a4aa53…96d0`) and its training YAML. The converted
  `mdx23c_drumsep-0.1B-v1.0-F32.gguf` is 417.3 MiB F32 and published at
  `thepatch/mdx23c-drumsep-GGUF`. **No upstream licence is stated for the
  weights**, and MSST-WebUI code is AGPL-3.0. The code and weights must be
  evaluated separately before redistribution.

Relevance to Stemline: this is an existing native Metal MDX23C implementation
and specifically implements the six-stem DrumSep model requested earlier. It
uses ggml rather than MLX, so adopting it would add a second inference runtime
(vendored/linked ggml Metal, or an external helper process) rather than a small
change to the current MLX helpers.

## 2. mlx-audio-separator — MLX-native Python implementation

- Repository: <https://github.com/ssmall256/mlx-audio-separator>
- Inspected commit: `2f55dca7441cf8b243f4937d28dfe3dc4d60a8d3` (2026-10-02),
  package version 0.1.20; MIT licence.
- It is a Python package using Apple's MLX (`mlx.core` / `mlx.nn`), not a
  standalone C++ helper. MDX23C runs as MLX graphs on the Metal GPU; it is not
  a hand-written Metal shader.
- MDX23C evidence:
  - `CHANGELOG.md` 0.1.1 (2026-02-24): "MLX-native MDX23C (`tfc_tdf_v3`)
    support and checkpoint conversion/cache path."
  - `separator/models/mdxc/tfc_tdf_v3_mlx.py` implements `TfcTdfV3MLX`:
    STFT, subband channel folding, Conv2d/ConvTranspose2d encoder/decoder
    scales, GroupNorm-as-InstanceNorm, GELU, TFC-TDF stacks and inverse STFT.
  - `separator/models/mdxc/loader.py` classifies MDX23C configs, converts
    PyTorch OIHW/IOHW weights to MLX layouts and can cache safetensors.
    Recognised names include MDX23C-8KFFT-InstVoc_HQ, the aufr33/jarredou
    de-reverb and DrumSep checkpoints.
  - `separator/architectures/mdxc_separator.py` contains the chunked
    overlap-add inference path. README lists "MDXC (including MDX23C-style
    checkpoints)" as supported.
- Release validation in the repository benchmarks RoFormer and MDX-Net ONNX;
  it does not list a real MDX23C checkpoint in that particular snapshot table.
  We did not run this package on a real checkpoint ourselves.

Downstream apps that use it (wrappers, not independent engines):

- <https://github.com/Pavan-Gopa/AuraSplitter> — SwiftUI macOS front end pinned
  to `mlx-audio-separator`; its catalog includes MDX23C presets including
  `drumsep_mdx23c_5stem` and an MDX23C instrumental-cleanup preset.
- <https://github.com/fdebkowski/mlx-audio-separator-gui> — GUI packaging the
  same MLX engine, listing MDX23C/Demucs models.

Relevance to Stemline: this was the MLX reference for Stemline's new C++
implementation in `native/mlx_mdx23c.cpp`. The installed runtime remains
native-only and deliberately contains no Python, so the package itself is not
shipped.

## 3. arraypress/swift-vocal-isolation — Core ML / Core AI, not Metal directly

- Repository: <https://github.com/arraypress/swift-vocal-isolation>
- Inspected commit: `855daff70cc5e92a25cda396188745fb9419447a` (2026-12-09).
  MIT licence for the code.
- This is a Swift package that runs exported MDX23C TFC-TDF-UNet v3 networks
  through Apple's Core AI (`MDXSeparator`) or Core ML (`VocalIsolator` /
  `DeReverb`); STFT, iSTFT and overlap-add are Swift/Accelerate. It is an
  on-device Apple-GPU/Neural-Engine path, not MLX or hand-written Metal, and
  the assets are exported locally from PyTorch checkpoints with
  `Tools/export_mdx.py`, `Tools/export_mdx23c_dereverb.py` and coremltools/Core AI.
- Checkpoints covered:
  - UVR **MDX23C-8KFFT-InstVoc_HQ** (vocals/instrumental, weights stated MIT);
    the README reports Core AI float16 46.9 dB vocal agreement with the Python
    reference and 3.0 s for a 30 s mix on its test machine.
  - aufr33 & jarredou **MDX23C De-Reverb** (`dereverb_mdx23c_sdr_6.9096`,
    distributed as `MDX23C-De-Reverb-aufr33-jarredou.ckpt`), splitting a vocal
    into dry and reverb. The repository explicitly says the weights declare
    **no licence** and the original release is gone; its export script fetches
    the checkpoint from python-audio-separator's mirror.

Relevance to Stemline: an additional proof that MDX23C runs natively on Apple
silicon, and a second possible route for de-reverb. Its runtime is Core
ML/Core AI rather than Stemline's MLX helpers, so it is not directly reusable
as a Stemline MLX backend.

## What this changed in the earlier feasibility note

- "No Metal MDX23C implementation exists" was wrong. `stems.cpp` has an
  explicit C++/ggml Metal MDX23C implementation with published DrumSep
  parity/performance results; `mlx-audio-separator` has an MLX-native one.
- The original jarredou GitHub download links are still dead, but the
  aufr33/jarredou six-stem DrumSep checkpoint and config are pinned and
  mirrored (see stems.cpp), so the weights are obtainable.
- Stemline now ships an MDX23C backend: option (b), TFC-TDF v3 implemented
  directly in the C++ MLX helper using `mlx-audio-separator` as the reference.
  The stems.cpp/ggml runtime was not adopted; it remains the external
  independent implementation.
- MDX23C is an alternative to the planned MelBand port for de-reverb, but that
  existing Swift route is Core ML/Core AI and its weights have no stated
  licence.
