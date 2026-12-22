# Third-party notices and provenance

This file records the licences and provenance Stemline depends on. It is an
engineering inventory, not legal advice. Stemline's original code is licensed
under the GNU AGPLv3 (see below); third-party components keep their own
licences. The copyright holder should confirm the model-weight distribution
position with counsel before any commercial release that bundles weights.

## Stemline's own licence

Stemline's original source code and the compiled Stemline plug-in are licensed
under the **GNU Affero General Public License, version 3 (AGPLv3)**,
Copyright (C) 2026 Luciano Dato. The complete, unmodified licence text is in
the root [`LICENSE`](LICENSE) file (verbatim AGPLv3, byte-identical to the
FSF text). The project's copyright and AGPLv3 licensing statement is in
[`NOTICE`](NOTICE). Corresponding source for the public release is available
at <https://github.com/lucianodato/stemline>.

Stemline uses **JUCE 8.0.15** under JUCE's **AGPLv3 open-source option**. JUCE
is dual-licensed: a commercial JUCE licence is the alternative for a
distribution that cannot meet the AGPLv3 conditions. Anyone who receives a
Stemline binary, or who interacts with a modified Stemline over a network, is
entitled to the corresponding source under AGPLv3.

The AGPLv3 covers Stemline's original code only. Third-party components listed
below remain under their own licences, and **trained model weights are not
licensed under the AGPL**: Stemline does not distribute them and downloads
originals from their publishers at runtime (see below). Files under
`resources/licenses/` license only the third-party components they describe,
not Stemline itself.

## Code and runtime components

| Component | How Stemline uses it | Licence / terms found | What to ship or do |
|---|---|---|---|
| **JUCE 8.0.15** (Raw Material Software) | Plug-in framework, modules and UI support. Fetched by CMake `FetchContent` at the pinned tag; not committed to this repository. | Dual-licensed **AGPLv3 or commercial**. Stemline uses JUCE under the **AGPLv3 open-source option**; the alternative is an appropriate commercial JUCE licence. | Under the AGPL option, the combined work must comply with AGPLv3: keep the root `LICENSE` and this notice with distributions, provide the complete corresponding source under AGPLv3 (the public repository), and meet the other AGPL conditions. Do not present Stemline as MIT/permissive just because its native helpers use permissive dependencies. |
| **Celemony ARA SDK 2.3.0** | Audio Random Access interfaces and library. Fetched at pinned commit `0005c532bb03eb210e7bb490329fc6d7ba1792c7`, ignored in git, kept in `vendor/ARA_SDK` locally. | **Apache License 2.0**. Its `NOTICE.txt` also lists bundled cpp-base64 (zlib), pugixml (MIT) and ICST AudioFile (BSD-2-Clause); optional components have their own terms. | Keep the Apache licence, NOTICE and upstream notices with source/binary distributions. Copies are in `resources/licenses/ARA-SDK-APACHE-2.0.txt` and `resources/licenses/ARA-SDK-NOTICE.txt`. |
| **Apple MLX 0.33.0 / mlx-metal** | Tensor runtime for every native model backend. The installed runtime ships `libmlx.dylib`, `libjaccl.dylib` and `mlx.metallib`. | **MIT**, Copyright © 2023 Apple Inc. | Include the MLX copyright and MIT permission notice with binaries. The full text is in `resources/licenses/MLX-MIT.txt`. |
| **Music-Source-Separation-Training fork** (`lucianodato/Music-Source-Separation-Training`, pinned `ab0d74632b7acdaa691070c3f3a0a0ddc1461f99`, upstream by Roman Solovyev/ZFTurbo and contributors) | Native model ports were written from this fork's MLX graphs; its optional Python worker and the `patches/msst-waveform-preview.patch` hook remain development references, not part of the installed native runtime. | **MIT**, Copyright (c) 2024 Roman Solovyev (ZFTurbo). | Retain the MIT notice for substantial portions derived from it and for the optional Python checkout. Full text: `resources/licenses/MSST-MIT.txt`. |
| **Demucs / MLX Demucs references** (Meta Demucs; `andrade0/demucs-mlx` commit `61899c0`; `ssmall256/demucs-mlx-swift` inspected only) | The C++ MLX HTDemucs implementation follows the fork's clean-sheet graph and was cross-checked against MIT-licensed MLX references cached under `.cache/research`, which is ignored and not redistributed. | **MIT**, Copyright (c) Meta Platforms, Inc. and affiliates; the Swift reference also carries ssmall256 notices. | Preserve attribution and the MIT notice for any code substantially derived from those references. Text: `resources/licenses/Demucs-MIT.txt`. |
| **SCNet** (`starrytong/SCNet`) | Architectural origin of the SCNet model implemented natively from the fork's MLX reference. | **MIT**, Copyright (c) 2024 starrytong. | Retain attribution/notice for derived code. Text: `resources/licenses/SCNet-MIT.txt`. |
| **MDX23C / TFC-TDF-UNet v3 and MLX references** (ZFTurbo MSST `TFC_TDF_net` v3; `ssmall256/mlx-audio-separator` commit `2f55dca7441cf8b243f4937d28dfe3dc4d60a8d3`; `betweentwomidnights/stems.cpp` inspected only) | The C++ MLX MDX23C DrumSep graph follows the original MSST PyTorch architecture and the MIT-licensed Python MLX implementation in mlx-audio-separator. stems.cpp's independent ggml/Metal implementation and parity notes were used as a survey reference; no ggml code is linked or vendored. | **MIT**, Copyright (c) 2024 Roman Solovyev (ZFTurbo) and the MSST contributors; mlx-audio-separator **MIT**, Copyright (c) 2024-2026 ssmall256. | Retain the MSST and mlx-audio-separator MIT notices for derived code. Texts: `resources/licenses/MSST-MIT.txt`, `resources/licenses/mlx-audio-separator-MIT.txt`. Weights are separate (see below). |
| **MelBand RoFormer restoration** (ZFTurbo MSST `models/bs_roformer/mel_band_roformer.py`; `ssmall256/mlx-audio-separator` MelBand MLX reference) | The native C++ MLX `stemline-mlx-melband` graph follows the MSST PyTorch MelBand architecture and was cross-checked against the MIT-licensed Python MLX components; librosa's Slaney mel filter-bank geometry is reproduced in C++. No Python/NumPy/librosa code is linked or bundled. | **MSST MIT**, Copyright (c) 2024 Roman Solovyev (ZFTurbo); mlx-audio-separator **MIT**, Copyright (c) 2024-2026 ssmall256; librosa is ISC-licensed and used only as a mathematical reference. | Retain the MSST and mlx-audio-separator notices. Texts: `resources/licenses/MSST-MIT.txt`, `resources/licenses/mlx-audio-separator-MIT.txt`. |
| **Optional Python development stack** (`backend/requirements-worker.lock.txt`) | Not installed by the default native-only runtime. Used only in the checkout virtualenv for parity fixtures or opt-in fallback diagnostics. | Metadata reports: MLX MIT; torch Apache-2.0 with bundled component licences; NumPy BSD-3-Clause and bundled notices; PyYAML MIT; soundfile BSD-3-Clause; librosa ISC; soxr LGPL-2.1-or-later; tqdm MPL-2.0/MIT; remaining transitive packages carry their own notices. | Review before ever redistributing a Python bundle. The installed native runtime does not contain these packages. |

`native/model_convert.cpp` reimplements only the minimal Torch ZIP/pickle
reading needed for weight preparation. It does not link, bundle or invoke
PyTorch, NumPy or Python. PyTorch's serialized file format is not a licence
grant for the checkpoint parameters stored in it.

The native BS-RoFormer, SCNet, HTDemucs, MDX23C DrumSep and MelBand RoFormer ports are Stemline-authored C++,
but they implement architectures and numerical behaviour derived from the
MIT-licensed projects above. The notices should travel with the derived code
and with distributed binaries. Those third-party components keep their own
MIT (or other) licence terms alongside Stemline's AGPLv3 licence.

## Model weights are licensed separately from code

Model architecture source code being MIT does not automatically grant rights
to trained checkpoint parameters. Stemline's catalog downloads original files
from their publishers at runtime and the repository's `.gitignore` excludes
`*.th`, `*.ckpt`, `*.safetensors`, `*.onnx`, `.test-data/`, `build/` and local
model directories. The raw downloads, converted MLX weights and fixtures are
therefore not intended to be committed. A format conversion (`.th` or
`.ckpt` to `.safetensors`) does not create a new independent licence.

| Catalog model | Original publisher / URL | Terms found during this audit | Release position |
|---|---|---|---|
| **HTDemucs 4** (`955717e8-8726e21a.th`) | Meta / `facebookresearch/demucs`, weights served from `dl.fbaipublicfiles.com`. | Demucs **code** is MIT. The upstream README's license statement and repository `LICENSE` cover the code; they do not spell out separate checkpoint terms. | Publish the downloader and conversion tools, not the raw or converted weights, until the publisher's weight terms are confirmed. Do not claim the weights are MIT merely because Demucs code is. |
| **SCNet Small** (`scnet_checkpoint_musdb18.ckpt`) | Published in the ZFTurbo MSST GitHub release `v.1.0.6`; SCNet code by starrytong. | SCNet source is MIT; MSST source is MIT. The release artifact itself did not expose a separate checkpoint licence in this audit. | Treat as unresolved for redistribution or commercial bundling; confirm with the checkpoint publisher. Catalog already labels it “verify weight terms”. |
| **BS-RoFormer Vocals** (`model_bs_roformer_ep_317_sdr_12.9755.ckpt`) | `TRvlvr/model_repo` GitHub release assets (UVR community weights). | GitHub API reported **no repository licence** (`license: null`); no explicit weight licence was found in this audit. | Highest uncertainty. Do not redistribute the original or converted checkpoint and do not include it in paid binaries until explicit permission/terms are obtained. Catalog already labels it “verify weight terms”. |
| **BS-RoFormer 4-Stem** (`model_bs_roformer_ep_17_sdr_9.6568.ckpt`) | ZFTurbo MSST GitHub release `v1.0.12`, weights published by ZFTurbo. | MSST source is MIT; the release artifact did not expose a separate checkpoint licence in this audit. | Treat as unresolved for redistribution or commercial bundling; confirm with the publisher. Catalog labels it “MSST release weights - verify upstream terms”. |
| **MDX23C DrumSep** (`aufr33-jarredou_DrumSep_model_mdx23c_ep_141_sdr_10.8059.ckpt`) | aufr33 and jarredou trained weights; original `github.com/jarredou/models` release is gone. Stemline pins the `Sucial/MSST-WebUI` Hugging Face mirror revision `90b617b1`. | **No upstream weight licence stated** in the mirror or model card; MSST-WebUI code is AGPL-3.0 and is not used by Stemline. | Do not redistribute the original or converted weights or ship them in paid binaries without explicit terms. The catalog downloads from the mirror, verifies size/SHA-256 and labels it “No upstream weight licence stated - verify terms”. |
| **MelBand De-Reverb** (`dereverb_mel_band_roformer_anvuew_sdr_19.1729.ckpt`) | anvuew `dereverb_mel_band_roformer` on Hugging Face. | The upstream project identifies GPL-3.0; no separate weight licence was reviewed in depth for this audit. Catalog labels it “GPL-3.0 model - verify weight terms”. | Confirm weight terms before redistribution or commercial use; Stemline downloads from the publisher and verifies size/SHA-256. |
| **MelBand De-Noise** (`denoise_mel_band_roformer_aufr33_sdr_27.9959.ckpt`) | aufr33 weights published in the ZFTurbo MSST GitHub release `v.1.0.7`. | MSST source is MIT; the release artifact did not expose a separate checkpoint licence in this audit. Catalog labels it “MSST release weights - verify upstream terms”. | Treat as unresolved for redistribution or commercial bundling; confirm with the publisher. |

The plug-in displays these caveats in the library labels and the catalog
itself is verified for integrity (size/SHA-256), not for legal permission.
Stemline's public source releases and current release installers ship **no
weights**: the download-and-convert path is the only way weights reach a
machine, and each download is an explicit user action tied to the publisher's
terms. Whether a future release may bundle or mirror any weights remains an
open decision that would require documented redistribution permission for
each model in the table above. Keep the catalogue's “verify upstream terms”
labels until that review closes.

## Release hygiene

- Keep model files, converted weights, `.venv`, `.cache`, `.test-data` and
  `build` directories out of git; `.gitignore` enforces those exclusions.
- `scripts/bootstrap_sources.sh` fetches the ignored ARA SDK and MSST fork at
  pinned revisions and applies the optional waveform-preview patch.
- The native runtime packager copies the root AGPLv3 licence text into the
  runtime as `licenses/Stemline-AGPL-3.0.txt` and the project statement as
  `licenses/Stemline-NOTICE.txt`, together with this notice and the texts
  under `resources/licenses/`. The release `.pkg` installs them to
  `/Library/Application Support/Stemline/runtime/licenses/` and shows the
  AGPLv3 text in its license pane. Include those files in any archive or app
  bundle that redistributes the native runtime.
- Any redistributed source archive or binary must include `LICENSE`,
  `NOTICE`, `THIRD_PARTY_NOTICES.md` and the third-party texts under
  `resources/licenses/`, and must not include weights or local build caches.
- Current GitHub release `.pkg` artifacts contain ad-hoc-signed AU/VST3
  bundles and an unsigned installer package; neither is Developer ID signed
  or notarized. Users may have to allow the installer or plug-ins in macOS
  System Settings. Replace the ad-hoc signatures with a Developer ID signature
  and notarization before promoting a frictionless public binary. The ad-hoc
  signatures used for local builds are not a distribution credential.
