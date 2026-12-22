# Model expansion feasibility (2026-12-21)

This note records what happened when the MSST catalog was checked for four
requested additions on the Apple M4 / 16 GB development machine. The installed
product only runs native C++ MLX helpers; the Python/PyTorch MSST environment
is a development reference and is not part of the installed runtime.

## Result at a glance

| Requested model | MSST architecture | Available today in Stemline | Verdict |
|---|---|---|---|
| BS-RoFormer 4-Stem (`model_bs_roformer_ep_17_sdr_9.6568.ckpt`) | `bs_roformer` | **Yes, implemented and installed locally as `bs-roformer-4`** | The existing BS-RoFormer graph only needed parameterising for width, depth, stem heads, segment length and stem order. |
| DrumSep (inagoy, `model_drumsep.th`) | `hdemucs` (Demucs v3 HDemucs) | No | Not a small config change: it is a different Demucs family from the ported `htdemucs` graph, and neither the fork's MLX engine nor Stemline's native helper implements it. |
| DrumSep MDX23C (aufr33/jarredou six-stem variant) | `mdx23c` | **Yes, implemented and installed locally as `mdx23c-drumsep`** | The original jarredou release URLs are dead, but the checkpoint is mirrored on Hugging Face. Stemline now implements TFC-TDF v3 directly in native C++ MLX (`stemline-mlx-mdx23c`), using the MLX-native Python implementation as its reference. See [native-mlx-mdx23c.md](native-mlx-mdx23c.md) and the [MDX23C survey](mdx23c-metal-survey.md). |
| De-reverb (anvuew MelBand Roformer) | `mel_band_roformer` | **Yes, implemented as `melband-dereverb` via `stemline-mlx-melband`** | New native C++ MLX MelBand RoFormer backend; publishes `noreverb` (dry) and `reverb` residual stems. |
| De-noise (aufr33 MelBand Roformer, normal and aggressive) | `mel_band_roformer` | **Normal model implemented as `melband-denoise` via `stemline-mlx-melband`** | Same native MelBand port unlocks the aggressive checkpoint as a future catalog entry with the same graph. Publishes `dry` and `noise` residual stems. |

The fork at commit `ab0d74632b7acdaa691070c3f3a0a0ddc1461f99` only loads
`bs_roformer`, `scnet` and `htdemucs` through `utils/mlx_engine.py`.
`can_run_on_mlx()` explicitly rejects `mel_band`, `bandit`, `mamba`, `swin`,
`segm`, `torchseg` and similar families. A catalog row and URL alone cannot make
those models run in Stemline.

## Implemented: BS-RoFormer 4-Stem

Pinned catalog values:

- Model id: `bs-roformer-4`, name **BS-RoFormer 4-Stem**.
- Weights: `model_bs_roformer_ep_17_sdr_9.6568.ckpt` from the ZFTurbo MSST
  `v1.0.12` release, 527,385,512 bytes, SHA-256
  `3e9daecd70aaed5b5a0d1f861cc4d77eaa45afb3fc6301b1cf32c1be0f5868fb`.
- Pinned config: `resources/configs/bs_roformer_4.yaml`, SHA-256
  `d8afb980318d0c08b9c2e24a7adc00d4f3150320c127a7e4de861800d1321939`.
- Checkpoint layout: 1,355 tensors, of which 16 are rotary buffers and 1,339 are
  inference tensors converted to float16 by `stemline-model-convert`.
  Converted payload: 263,408,200 bytes (251 MiB file); conversion took about
  2.1-2.3 s on the M4.

What differed from the vocal specialist:

| Setting | BS-RoFormer Vocals | BS-RoFormer 4-Stem |
|---|---|---|
| `dim` / `depth` | 512 / 12 | 384 / 8 |
| `num_stems` | 1 | 4 |
| `mask_estimators` per band | 1 | 4 |
| Mask MLP hidden width | 4 x dim (2,048) | 2 x dim (768); the existing weight-driven linear layers already handled this |
| Audio chunk | 352,800 samples | 485,100 samples |
| Overlap / crossfade | 2 / chunk-10 | 2 / chunk-10 |
| Mask head order | vocals | drums, bass, other, vocals |
| Published stems | vocals + complement `other` | vocals, drums, bass, other |

The native helper now recovers width, depth, head count, head dimension, band
input widths and stem-head count from the converted tensor shapes. The few
non-inferable values (hop, chunk length, overlap and the meaning/order of each
stem head) are pinned per catalog id in `native/mlx_bs_roformer.cpp`. Unknown
model ids or mismatched checkpoint shapes fail closed.

The four-stem job writes canonical Stemline order
`vocals`, `drums`, `bass`, `other`. The checkpoint's first mask head predicts
drums, so the native job's named-stem test checks each output against the
corresponding Python MLX tensor rather than trusting output order. Partial
waveform events contain all four real mask-head predictions; the final
waveforms are built from the four decoded stems as for other models.

### Verification performed

- **Python MLX reference:** the fork's BS-RoFormer MLX loader
  (`load_bs_roformer_mlx_from_ckpt`) loaded the pinned config and checkpoint
  with float16 weights. Its `demix_mlx` path produced all four instruments,
  confirming the config/checkpoint pairing and stem roles.
- **Single forward parity:** native `--bs-forward` versus Python MLX on the
  existing 1 s stereo fixture gave overall relative RMS `1.92e-4`, maximum
  absolute error `1.05e-4`, and per-stem correlation above `0.999999` for
  drums, bass, other and vocals. The synthetic vocal stem is nearly silent
  (RMS about `0.0095` versus bass about `0.113`), so its relative error is
  larger while absolute error stays tiny.
- **Chunked parity:** native `--bs-separate` matched `demix_mlx` on the 1 s
  fixture at relative RMS `3.82e-4` and maximum absolute error `2.74e-4`.
  A 15 s stereo fixture exercised five overlapping 485,100-sample chunks with
  reflected borders and crossfades: overall relative RMS `4.59e-5`, maximum
  absolute error `5.71e-5`, with drums/bass/other correlations above
  `0.9999999`.
- **Native job on the 5 s synthetic clip (44.1 kHz source -> 48 kHz):**
  completed in 6.14 s wall, peak memory footprint about 4.02 GB, and wrote four
  finite stereo float WAVs of exactly 240,000 frames with peaks
  `vocals 2.21e-5`, `drums 1.132`, `bass 0.170`, `other 0.169`. The low vocal
  peak reflects the synthetic source, not silence from a plumbing failure.
- **Installed runtime:** the installed converter regenerated the 1,339-tensor
  native file from the verified original in 2.09 s. Under
  `env -i HOME=... PATH=/usr/bin:/bin:/usr/sbin:/sbin TMPDIR=/tmp`, the
  installed `stemline-mlx-native --bs-job ... bs-roformer-4` produced the same
  four valid 48 kHz stems from Application Support only.
- **Ensemble:** BS-RoFormer 4-Stem is a genuine complete four-stem model, so
  `ModelCatalog::isEnsembleEligible` now accepts it alongside HTDemucs 4 and
  SCNet Small. The default pair is unchanged. Native end-to-end
  `BS-RoFormer 4-Stem + SCNet Small` on the 5 s clip took 9.42 s inference plus
  4 ms blend; the 50/50 residual against `(A+B)/2` was `0`, and a cached
  re-blend to 75/25 took 3 ms with residual `5.96e-8`.
- **Tests:** six opt-in native tests were added for the four-stem converter,
  forward parity, chunked parity, five-chunk overlap, job events/manifest/stems
  and named-stem identity. Fast catalog/ensemble tests were updated for four
  catalog models and three ensemble-eligible models.

This was verified through the native helpers, installed runtime and native
engine. The new tab was not driven through the REAPER GUI during this pass.

## Implemented: MelBand RoFormer (de-reverb and de-noise)

The restoration models are available from their publishers:

| Model | Checkpoint | Size | SHA-256 | Config target / instruments |
|---|---|---:|---|---|
| anvuew DeReverb MelBand Roformer | `dereverb_mel_band_roformer_anvuew_sdr_19.1729.ckpt` | 913,107,578 B | `9262877b87e9ebb0fb808a456b0a411fa677f5df31c8383c1254af531c078970` | target `noreverb`; instruments `noreverb`, `reverb` |
| aufr33 DeNoise MelBand Roformer | `denoise_mel_band_roformer_aufr33_sdr_27.9959.ckpt` | 913,097,300 B | `7c1c39191edc34e942ca7f2346ce6b6c0e1208a5f76349ffce6f696bd12910de` | target `dry`; instruments `dry`, `other` |
| aufr33 DeNoise Aggressive | `denoise_mel_band_roformer_aufr33_aggr_sdr_27.9768.ckpt` | 913,097,300 B (HEAD) | not downloaded or pinned in the catalog yet | same architecture/config family |

These do not run through the fork's MLX engine (it marks `mel_band` unsupported), so Stemline now ships a new native backend instead of adding Python/PyTorch to the installed runtime:

- **New helper:** `native/mlx_melband_roformer.cpp` compiles to `stemline-mlx-melband` and supports `--mb-forward`, `--mb-separate`, `--mb-job` and `--mb-info`. It uses only `mlx::core` on Metal, with no Python, PyTorch, NumPy, librosa or YAML at runtime.
- **C++ graph:** the helper computes librosa's Slaney mel filter bank in C++ (including forced DC/Nyquist membership), validates the 60 overlapping band layouts (24–520 inputs per band) against the converted checkpoint, gathers stereo STFT bands, runs six axial transformer blocks with per-time/frequency output RMSNorm, evaluates the three-linear-layer Tanh mask MLPs and GLU outputs, scatter-adds overlapping band masks with `slice_update_add`, averages by per-frequency band count, applies complex masks with DC suppression and runs the overlap-add inverse STFT.
- **Conversion:** `native/model_convert.cpp --arch mel_band_roformer` reads each original checkpoint directly and writes 672 float16 inference tensors (456,405,576 payload bytes) after dropping 12 rotary buffers. Output is byte-for-byte identical to [`native/convert_melband.py`](../native/convert_melband.py).
- **Job contract:** De-Reverb uses 352,800-sample chunks, two-way overlap and publishes `noreverb` (label Dry) plus the input-minus-target `reverb` residual. De-Noise follows its config's four-way overlap and publishes `dry` (Dry) plus the `noise` residual. Both emit real partial target envelopes, monotonic progress, the standard float32 WAV/manifest contract and `modelType: mel_band_roformer`. They are solo-only and not ensemble-eligible.
- **Catalog and UI integration:** `resources/models.json` includes `melband-dereverb` and `melband-denoise` with pinned configs (`melband_dereverb.yaml`, `melband_denoise.yaml`). `SeparationJob` selects `stemline-mlx-melband --mb-job`; canonical stem ids/colours/labels were added for `noreverb`, `reverb`, `dry` and `noise`; the toolbar tab layout scales to fit the two additional tabs.
- **Verification:** native forward versus the MSST PyTorch graph on the 1 s fixture: de-reverb relative RMS 2.15e-5 (max absolute 3.10e-5, correlation 0.9999999998); de-noise relative RMS 4.91e-4 (max 4.50e-4, correlation 0.9999998854). Chunked separation matched PyTorch on 1 s and 5 s clips at relative RMS 1.60e-3/1.61e-3 (de-reverb) and 2.46e-4/1.86e-4 (de-noise), all correlations above 0.99999. The `--mb-job` contract was exercised for both models and through `Session`/`SeparationJob` with the native single-model engine. The new tabs have not yet been driven through the REAPER GUI, and the aggressive de-noise checkpoint is not yet catalogued.

One MelBand implementation unlocks the other MelBand restoration checkpoints; the aggressive de-noise strength can be added as another pinned catalog row using the same backend.

## Not implemented: drum separators

### DrumSep htdemucs (inagoy)

`config_drumsep.yaml` names four outputs (`kick`, `snare`, `cymbals`, `toms`)
and a 40 s segment at 44.1 kHz. Its weight file `model_drumsep.th` is
167,400,043 bytes, SHA-256
`aefaa8543c9b9c75e22f5f32b53ab86dfe416457849af1383ff1aef83401423f`.
The archive contains `encoder.*`, `decoder.*`, DConv and rewrite tensors and
its pickle references the `demucs` package.

Despite the "htdemucs" label in the fork's documentation table, the config
says `model: hdemucs` and supplies an `hdemucs:` section (`channels: 48`,
`growth: 2`, `depth: 6`, `hybrid: true`, `cac: true`, `dconv_*`). This is the
older HDemucs family. The fork's `demucs4ht.get_model` can dispatch to it in a
full PyTorch/demucs environment, but its MLX loader only accepts the
`htdemucs` hybrid-transformer model, and Stemline's native helper implements
that HTDemucs graph specifically. It is not a stem-count tweak to the existing
HTDemucs helper. A new HDemucs encoder/decoder port, four new stem labels and
colours, and a converter layout would be required. Not currently feasible as
a quick catalog addition.

### DrumSep MDX23C

The two MDX23C entries in the fork documentation (six stems from
aufr33/jarredou and five stems from jarredou) are `mdx23c` models, a TFC-TDF
architecture with no loader in the pinned MSST fork's MLX engine and no native
Stemline graph. All five jarredou GitHub release URLs for the
checkpoints/configs listed in the documentation returned HTTP 404 on
2026-12-21, so they cannot be downloaded from their original release pages.

**Follow-up:** the original links are dead, but the architecture and weights
are available elsewhere. The [MDX23C Metal survey](mdx23c-metal-survey.md)
documents two real native-Apple implementations found on GitHub. Stemline has
since implemented the MLX-native option in C++:

- **Implemented in Stemline:** `native/mlx_mdx23c.cpp` (helper
  `stemline-mlx-mdx23c --mdx-job`) ports the MLX-native TFC-TDF v3 graph to
  `mlx::core` C++. `native/model_convert.cpp --arch mdx23c` converts the
  mirrored checkpoint's 319 tensors to MLX layout. The catalog entry
  `mdx23c-drumsep` outputs kick, snare, toms, hi-hat, ride and crash with real
  six-lane partial waveforms and canonical mixer/export support. Native output
  matches float32 PyTorch `demix` to below `1e-6` relative RMS on one chunk,
  a 1 s clip and a 5 s reflected-padding 13-chunk run. See
  [native-mlx-mdx23c.md](native-mlx-mdx23c.md) for measurements. The original
  GitHub release is still gone; Stemline pins the `Sucial/MSST-WebUI` mirror
  and the weights still declare no licence.

- **External alternative: `betweentwomidnights/stems.cpp`** is C++ on a pinned ggml fork with an
  explicit Metal backend. It already implements MDX23C as TFC-TDF v3 and pins
  the aufr33/jarredou six-stem DrumSep checkpoint from the
  `Sucial/MSST-WebUI` Hugging Face mirror. The project reports an Apple M4
  Metal run of 24.2 s for a 20 s clip, 762 MB peak, and 123–132 dB SNR per
  stem against ZFTurbo's float32 reference. Code is MIT; the weights state no
  licence. This is a ready implementation, but adopting it means adding a
  second ggml/Metal runtime or helper alongside Stemline's MLX helpers.
- **Reference used: `ssmall256/mlx-audio-separator`** is an MIT-licensed Python/MLX package
  with an MLX-native `TfcTdfV3MLX` graph and PyTorch checkpoint conversion.
  It is the engine behind AuraSplitter and other macOS GUIs, including MDX23C
  drum-separation presets. It is Python rather than a native C++ helper, but
  is a useful reference for porting TFC-TDF v3 to Stemline's C++ MLX helper.

MDX23C drum separation is now available in Stemline. The six new
drum-component stem ids and colours were added to the canonical registry and
UI; the specialist is not four-stem ensemble-eligible.

## Suggested order

1. **BS-RoFormer 4-Stem:** done; available as a single model and as an ensemble
   partner.
2. **Native MelBand RoFormer:** done for anvuew de-reverb and aufr33 de-noise
   normal as `melband-dereverb` and `melband-denoise`; the aggressive de-noise
   checkpoint can reuse the same backend once pinned/validated.
3. **Drum separation (MDX23C DrumSep):** done as a native C++ MLX graph; the
   external ggml runtime was not adopted. Confirm the unlicensed weight terms
   before redistribution. HDemucs DrumSep still requires a separate new port.
