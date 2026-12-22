# Native MLX MelBand RoFormer backend (de-reverb and de-noise)

`native/mlx_melband_roformer.cpp` builds the standalone
`stemline-mlx-melband` helper. It implements MSST's MelBand RoFormer
restoration graph with `mlx::core` on the Metal GPU and has no Python,
PyTorch, NumPy, librosa or YAML runtime dependency.

It is the backend for the two restoration utility models in the catalog:

| Catalog id | Model | Weight | Outputs |
|---|---|---|---|
| `melband-dereverb` | anvuew MelBand De-Reverb (`sdr_19.1729`) | 913,107,578 B, SHA-256 `9262877b…c078970` | `noreverb` (Dry) predicted target; `reverb` residual |
| `melband-denoise` | aufr33 MelBand De-Noise (`sdr_27.9959`) | 913,097,300 B, SHA-256 `7c1c3919…12910de` | `dry` (Dry) predicted target; `noise` residual |

Both models are solo restoration post-processors, not four-stem separators,
so neither is ensemble-eligible.

## Graph

The native implementation follows `models/bs_roformer/mel_band_roformer.py`
in the MSST fork and was validated against that PyTorch graph:

- periodic Hann 2048/441 STFT with reflected half-window padding and 1,025
  frequency bins per channel;
- librosa's default Slaney mel filter bank (`sr=44100`, `n_fft=2048`,
  `n_mels=60`) computed in C++ as a binary support mask, with DC forced into
  band 0 and Nyquist into band 59;
- validation that the checkpoint's 60 `band_split` input widths (24–520)
  match the computed overlapping frequency membership; the flattened stereo
  gather layout has 3,958 frequency-channel slots;
- per-band RMSNorm and linear projection, six axial transformer blocks with
  rotary attention, exact GELU feed-forward networks and a final RMSNorm on
  each time/frequency transformer branch (these checkpoint tensors exist for
  MelBand and are absent from BS-RoFormer);
- one three-linear-layer mask MLP per band and stem with Tanh activations and
  GLU output; the native loader infers the layer schedule from the checkpoint
  rather than hardcoding BS-RoFormer's two-linear layout;
- scatter-add of band masks onto the full 2,050-slot stereo spectrum via
  `slice_update_add`, division by the per-frequency band overlap count,
  complex multiplication, DC suppression and overlap-add inverse STFT.

The checkpoint has no global `final_norm.gamma`; the helper deliberately does
not apply the extra global normalization present in some generic MLX ports.
It also preserves MSST's `zero_dc=True` post-mask DC suppression.

## Weight preparation

The original checkpoints each contain 684 state tensors. The pure-C++
`stemline-model-convert --arch mel_band_roformer` drops the 12
`rotary_embed.freqs` buffers and stores the remaining 672 inference tensors as
float16 safetensors in the published MSST names. Payload per model is
456,405,576 bytes (about 456 MB). The output is byte-for-byte identical to the
reference converter in `native/convert_melband.py`.

## Helper CLI

```text
stemline-mlx-melband --mb-info WEIGHTS
stemline-mlx-melband --mb-forward WEIGHTS INPUT.f32 FRAMES OUTPUT.f32 [MODEL_ID]
stemline-mlx-melband --mb-separate WEIGHTS INPUT.f32 FRAMES OUTPUT.f32 [MODEL_ID]
stemline-mlx-melband --mb-job WEIGHTS INPUT.wav JOB_DIR TARGET_RATE TARGET_FRAMES MODEL_NAME [MODEL_ID]
```

`--mb-job` accepts mono or stereo float32 WAV, resamples non-44.1 kHz input
with the shared native windowed-sinc resampler, emits source and real partial
target waveform envelopes, runs chunked overlap-add inference, resamples the
predicted target and its input-minus-target residual to the renderer rate,
writes float32 WAVs and a schema-1 manifest with `modelType:
"mel_band_roformer"`, and reports progress/stem/complete events on stdout.

De-Reverb pins two-way overlap (`chunk=352800`, `step=176400`, `border=176400`)
matching its config; De-Noise pins four-way overlap (`step=88200`,
`border=264600`) matching its config. Both use tenth-chunk linear crossfades,
reflected outer borders and reflect/zero short-chunk padding exactly like the
MSST generic demix loop.

## Parity and verification

Reference fixtures were generated with the vendored MSST PyTorch
`MelBandRoformer` using the converted float16-rounded weight values and float32
activations on the 1 s stereo fixture, plus full chunked demix references for
1 s and 5 s clips.

| Check | De-Reverb | De-Noise |
|---|---:|---:|
| Forward relative RMS vs PyTorch | 2.15e-5 | 4.91e-4 |
| Forward max absolute error | 3.10e-5 | 4.50e-4 |
| Forward correlation | 0.9999999998 | 0.9999998854 |
| 1 s chunked separation relative RMS | 1.60e-3 | 2.46e-4 |
| 5 s multi-chunk separation relative RMS | 1.61e-3 | 1.86e-4 |
| 5 s multi-chunk correlation | 0.9999987 | 0.9999999827 |

On the M4, the helper took about 1.2 s for a 1 s forward including weight
load, about 3.3–3.4 s for a 1 s chunked job, and 6.2 s / 8.5 s for the 5 s
multi-chunk probes. The real `--mb-job` path produced finite 48 kHz stereo
stems with removable residual checks (`target + residual` matched the input
to 9.3e-10 maximum absolute error) and passed through
`Session`/`SeparationJob` in `stemline_model_e2e`.

Opt-in tests live in `NativeMlxMelBandTests` and
`NativeModelConverterTests.test_native_converter_handles_melband_restoration_models`
in `tests/test_native_mlx.py`. Fast wiring/catalog checks live in
`tests/test_melband_backend.py` and `tests/test_catalog.py`.

## Current limits

- The REAPER GUI tabs for the two new models have not yet been exercised in a
  manual host run.
- The aggressive aufr33 de-noise checkpoint is reachable upstream but was not
  downloaded, hashed, or pinned in the catalog. It should fit the same graph
  and can be added as another catalog/config entry after its SHA-256 is pinned
  and parity-checked.
- Only the two pin-validated MelBand restoration variants are accepted by
  `variantFor`; unknown model ids, shapes or depth configurations fail closed.
