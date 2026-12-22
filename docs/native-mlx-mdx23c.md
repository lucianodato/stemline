# Native C++ MLX MDX23C DrumSep backend

Stemline's fifth catalog model, **MDX23C DrumSep** (`mdx23c-drumsep`), runs a
native C++ implementation of ZFTurbo's `TFC_TDF_net` v3 on Apple MLX Metal.
There is no Python, PyTorch, ONNX, ggml or Core ML in the installed inference
path. The helper is `stemline-mlx-mdx23c`; its job entry point is
`--mdx-job`.

## Pinned model

- Upstream architecture: MDX23C (TFC-TDF-UNet v3) by Kim & Lee, as implemented
  for MSST by ZFTurbo and as distributed by aufr33 and jarredou.
- Checkpoint: `aufr33-jarredou_DrumSep_model_mdx23c_ep_141_sdr_10.8059.ckpt`
  from the `Sucial/MSST-WebUI` Hugging Face mirror at revision
  `90b617b15bd0dc0b784f3d361faca1b51173fe44`.
  - Size: 437,652,699 bytes.
  - SHA-256: `d2a4aa53eb584d21eead358a4e66d1882ad182911be018f052b5da73be9096d0`.
- Config: `resources/configs/mdx23c_drumsep.yaml` from MSST-WebUI commit
  `39287d46072d2d1d91d9f1518abb1dd9a930e3d7`.
  - SHA-256: `1f019da093523d34b95912add62c5ab5467d5640c3361c0cbf7a3dcab2bdd4ab`.
- Outputs, in config order: `kick`, `snare`, `toms`, `hh`, `ride`, `crash`.
- Terms: the original jarredou release is gone and **no licence is stated for
  the weights**. The code port is Stemline-authored C++; the architecture and
  numerical behaviour derive from MIT-licensed MSST/PyTorch code and the
  MIT-licensed `ssmall256/mlx-audio-separator` MLX reference. The checkpoint is
  not committed or redistributed by Stemline; the catalog downloads it from
  its pinned mirror and verifies size/SHA-256.

## Graph and weight layout

`native/mlx_mdx23c.cpp` follows the Python MLX implementation in
`mlx-audio-separator` (`separator/models/mdxc/tfc_tdf_v3_mlx.py`) and the
original PyTorch model:

- Stereo periodic-Hann STFT, n_fft 2048, hop 512, centered/reflected,
  normalized false, truncated to 1,024 frequency bins and interleaved as
  `[left real, left imag, right real, right imag]`.
- Fold the 1,024 bins into four frequency subbands: 4 channels become 16.
- First 1x1 convolution to 128 channels, then a five-scale encoder with two
  TFC-TDF residual blocks per scale. Each block is pre-activation
  InstanceNorm + exact GELU + 3x3 Conv, a frequency-axis two-layer linear
  bottleneck (256 -> 64 -> 256 at the first scale), a second norm/GELU/3x3 Conv,
  and a 1x1 shortcut. Channel growth is 128 per scale; frequency bins halve
  from 256 to 8.
- Bottleneck TFC-TDF stack at 768 channels and 8 frequency bins (bottleneck
  width 2), followed by five decoder scales. Each decoder performs
  norm/GELU/ConvTranspose2d 2x2 stride 2, concatenates the matching encoder
  skip, and runs two TFC-TDF blocks with twice the input channels.
- Transpose back, multiply by the first convolution output, concatenate the
  original folded spectrogram, apply 1x1 Conv(144->128), GELU and 1x1
  Conv(128->96), unfold to six stereo complex masks, zero-pad frequencies above
  1,024 and run inverse STFT for all six stems.
- InstanceNorm is implemented directly over MLX's NHWC spatial axes with
  biased variance and eps `1e-5`. All weights and activations are float32.

The MLX implementation uses NHWC tensors and `mlx::core::conv2d` /
`conv_transpose2d`. `native/model_convert.cpp --arch mdx23c` reads the original
PyTorch ZIP/pickle checkpoint directly and writes 319 float32 tensors:
Conv2d weights are transposed OIHW -> OHWI, ConvTranspose2d weights
IOHW -> OHWI, and linear/normalization tensors stay unchanged. The payload is
437,514,496 bytes (417 MiB); conversion took about 1.0-1.35 s on the M4.
Published tensor names are retained, so the native graph reads the converted
checkpoint directly without a Python translation step.

## Chunked separation pipeline

The job mirrors ZFTurbo's generic `demix` for `num_overlap: 4`:

- Chunk 130,560 samples (`hop 512 * (dim_t 256 - 1)`), step 32,640, fade
  13,056 samples (one tenth of a chunk), border 97,920.
- If the clip is longer than `2 * border`, reflect-pad both ends by `border`.
  Otherwise process it without outer padding.
- Extract chunks every 32,640 samples. A short final chunk is reflect-padded if
  it is longer than half a chunk, otherwise zero-padded.
- Linear fade-in/out on every chunk except: no fade-in on the very first chunk,
  and no fade-out on the final chunk (when the first chunk is also the final
  chunk, only the fade-in is disabled, matching the reference control flow).
- Accumulate each stem/channel with the window, accumulate the shared window
  counter, divide, and trim the reflected borders.

Every completed chunk updates the accumulated partial predictions. The helper
emits one `partial` waveform event carrying six real lanes
(`kick`, `snare`, `toms`, `hh`, `ride`, `crash`), plus monotonic progress. A
5 s clip uses 13 chunks. The final result is resampled from 44.1 kHz to the
project rate with the same native windowed-sinc resampler as the other
helpers.

## Stemline integration

- Catalog id `mdx23c-drumsep`, architecture `mdx23c`, outputs six drum-kit
  components. It is a specialist model, not a four-stem mix separator, so it
  is deliberately not ensemble-eligible.
- `SeparationJob` routes architecture `mdx23c` to
  `runtime/app/native/bin/stemline-mlx-mdx23c --mdx-job ... mdx23c-drumsep`.
  `ModelManager` invokes the installed converter with `--arch mdx23c`.
- The canonical stem registry now also includes `kick`, `snare`, `toms`, `hh`,
  `ride`, `crash` (appended after the existing IDs so saved mixer-state indices
  do not move). Each has a distinct muted track/waveform colour:
  kick `#e28b5b`, snare `#e8c66a`, toms `#b48bd8`, hi-hat `#5fc7c0`,
  ride `#a7c46b`, crash `#6caee8`.
- Manifest labels: Kick, Snare, Toms, Hi-Hat, Ride, Crash. The UI uses the
  generic model-tab, planned-row, waveform, mixer and export paths; the
  MDX23C DrumSep tab is appended after BS-RoFormer 4-Stem.
- `scripts/build_native_mlx.sh` builds `stemline-mlx-mdx23c` as a fifth native
  binary; `scripts/package_native_runtime.sh` and `install_local.sh` stage and
  install it. The runtime manifest lists `mdx23c-drumsep`.

## Verification

Reference chain:

- The original PyTorch `TFC_TDF_net` loaded the pinned checkpoint with no
  missing or unexpected keys and ran on CPU in float32 (`use_amp=false`).
- The MIT-licensed Python MLX `mlx-audio-separator` 0.1.20 implementation
  loaded the same checkpoint (converted to 417 MiB safetensors) and matched the
  PyTorch one-chunk output at overall relative RMS `1.05e-6`, max absolute
  `7.15e-7`.
- Native C++ MLX versus the Python MLX/PyTorch output:

| Check | Overall relative RMS | Max absolute | Notes |
|---|---:|---:|---|
| One 130,560-sample forward chunk | `9.82e-7` | `9.54e-7` | All six stems finite; per-stem correlations > `0.99999999` |
| 1 s clip, two chunks, short zero-padded tail | `7.64e-7` | `6.56e-7` | Matches PyTorch `demix` float32 |
| 5 s synthetic mix, 13 chunks with reflected outer borders | `6.58e-7` | `4.77e-7` | Matches PyTorch `demix` float32; per-stem correlations > `0.99999999` |

The near-silent synthetic kick/crash stems show larger relative error when
judged alone (about `2e-5`) but their absolute error stays below `1.3e-7`.

Measured native job on the 5 s synthetic stereo clip (44.1 kHz source to 48 kHz):

- Helper wall time **8.92 s**, peak memory footprint about **3.13 GB**
  (`/usr/bin/time -l`), 13 chunks, 37 stdout protocol events.
- **Six** finite stereo float WAVs, each exactly 240,000 frames at
  48 kHz: kick peak `0.203877`, snare `0.151432`, toms `0.234343`,
  hh `1.065823`, ride `0.086182`, crash `0.010724`.
- The manifest reports `modelId: mdx23c-drumsep`, `modelType: mdx23c`,
  `device: mlx-metal`, `nativeHelper: true`, six labelled stems.
- Under `env -i HOME=... PATH=/usr/bin:/bin:/usr/sbin:/sbin TMPDIR=/tmp`, the
  installed helper and installed converter (which regenerated identical
  weights from the verified original) produced the same six stems from
  Application Support only: **9.50 s**, ~3.15 GB peak.
- Native engine end-to-end `stemline_model_e2e`: the installed model passed
  through `Session`/`SeparationJob` helper selection, completed with
  `Stems ready`, published a non-ensemble `RenderCache` with six ordered
  finite stems (240,000 frames, 48 kHz) and a final waveform overview with
  source plus six lanes. This was not driven through the REAPER GUI.

At this MDX23C milestone the opt-in native suite grew from 38 to **44 tests**;
all 44 passed in about 117 s on the M4 (detailed test counts at the time of
writing are in the [development log](development-log.md#tests-and-developer-commands)). The six new tests cover the converter, one-chunk forward
parity, short-clip separation, five-second 13-chunk reflected overlap-add,
job events/manifest/six stems, and named model-rate stems against PyTorch.

## Notes and limits

- The MLX graph is pinned to the DrumSep TFC-TDF v3 configuration and weight
  shapes; unknown MDX23C configs or model IDs are not accepted by the native
  registry. The converter validates the exact 319-tensor layout.
- Memory grows with clip length because the overlap accumulator and decoded
  stems are held in memory. The 5 s probe used about 3.1 GB; long tracks on a
  16 GB machine were not characterized. The synthetic clip is a plumbing and
  parity fixture, not a musical-quality evaluation of drum separation.
- The weights carry no stated licence. Resolve that before redistribution or a
  commercial release.
