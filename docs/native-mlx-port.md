# Native MLX C++ port status

> **Historical development log.** This page records the native-port work in the
> order it happened, so earlier sections describe states that later sections
> supersede (for example, early MLX-only helpers before the native converter
> and update/install path existed). For current capabilities, limitations and
> build instructions, use [README.md](../README.md).

## Implemented

`native/mlx_bs_roformer.cpp` is a native C++20 implementation of Stemline's
BS-RoFormer path using `mlx::core` only. It implements:

- stereo reflect-padded STFT and overlap-add inverse STFT;
- 62-band split and band-wise RMS normalization;
- 12 rotary-attention/frequency-attention transformer blocks;
- per-band two-layer mask estimator with GLU outputs;
- complex mask multiplication, DC suppression and waveform reconstruction.
- full-clip orchestration for the BS-RoFormer path: reflected clip borders,
  padded 352,800-sample chunks, overlap-add with linear fade windows and
  counter normalization.

The helper has no Python interpreter, PyTorch, NumPy, librosa or YAML runtime dependency.
Its executable is about 144 KB and dynamically links Apple's MLX library plus
its Metal shader library. The large Torch/LLVM/librosa dependency chains are
not present.

## Offline weight conversion

`native/convert_bs_roformer.py` is a development/install-time-only converter.
It reads the original checkpoint with PyTorch, keeps the 675 inference tensors
and writes float16 safetensors. The measured BS-RoFormer weights were 639 MB
in checkpoint tensors and became a 305 MB safetensors file. The runtime helper
reads that file with MLX's native safetensors loader. It never imports Python.

This conversion is not yet wired into weight installation and no converted
weights are redistributed. Publisher terms still apply.

## Parity result

Command:

```bash
./scripts/build_native_mlx.sh
STEMLINE_RUN_NATIVE_MLX_TESTS=1 .venv/bin/python -m unittest tests.test_native_mlx -v
```

Fixture: 1 second (44,100 frames) stereo 44.1 kHz synthetic clip. Reference
was the existing Python MLX model with the same float16 weights.

| Metric | Result |
|---|---:|
| Reference RMS | 0.030061677 |
| Native C++ RMS | 0.030061694 |
| Relative RMS error | 3.58 x 10^-5 |
| Correlation | 0.999999999 |
| Largest absolute sample error | 2.44 x 10^-5 |
| Native helper run including weight load | about 1.6 s wall on this M4 |

The opt-in native parity test passed. The existing 17 fast tests and real-MLX
integration had passed on the preceding 0.3.0 build; the native prototype does
not modify the installed plug-in yet.

### Complete padded-chunk parity

The `--bs-separate` path was also compared against Python `demix_mlx` on the
same 1 second input, using its real 352,800-sample padded forward chunk. The
native output was finite at exactly `[2,44100]`; correlation was `0.9999937`
and relative RMS difference `0.00354` (about 0.35%). Interior RMS difference
was about `0.00010` against output RMS `0.0282`; the largest local difference
was near a masked fade/transient region. This is larger than the short
single-pass error and needs further numerical tuning/validation on musical
material, but confirms the full orchestration geometry and output levels.
Native wall time including weight load was about 6.6 s for this single padded
chunk on the M4, versus about 5.2 s for Python `demix_mlx` inference excluding
its separate weight load. This is a prototype timing, not a performance claim.

### Native WAV I/O

`--bs-file WEIGHTS INPUT.wav OUTPUT.wav` now reads interleaved IEEE float32
WAV (including WAVE_FORMAT_EXTENSIBLE and mono/stereo), separates natively and
writes interleaved stereo float32 WAV. On the 1 second fixture it produced a
valid `[44100,2]` float32 WAV whose samples match the raw native output and
whose correlation with the Python chunked reference is `0.9999937`
(relative RMS difference `0.00354`). The standalone helper is about 164 KB;
all WAV I/O runs in C++ without Python audio libraries.

### Native job and project-rate output

`--bs-job WEIGHTS INPUT.wav JOB_DIR TARGET_RATE TARGET_FRAMES MODEL_NAME`
now runs the BS-RoFormer job shape used by the plug-in:

- reads float32 WAV and separates native vocals at model rate;
- calculates the complementary `other` stem as original minus vocals;
- resamples both stereo stems with a 64-tap Blackman-Harris windowed-sinc
  filter to the project rate and fits the requested frame count;
- writes stereo float32 `stems/vocals.wav` and `stems/other.wav`;
- writes `manifest.json` accepted by the existing cache schema and emits
  JSON `progress`, `stem` and `complete` events on stdout.

On the 1 second fixture targeting 48 kHz this produced two finite
`[48000,2]` float32 WAVs, peaks 0.74149 (vocals) and 0.79258 (other), and a
valid native manifest. Total time including model load, inference, filtering
and all output was about 6.9 s. Native method names are marked
`workerVersion: "0.4.0-native"` and `"nativeHelper": true` in the manifest.
This is our own high-quality resampler, not sample-identical to the Python
backend's soxr_hq path; output-level and separation-quality comparisons still
need to be run on musical material before switching the installed default.

### JUCE launcher integration and REAPER test

`SeparationJob` now chooses the native helper for BS-RoFormer when both
`runtime/app/native/bin/stemline-mlx-native` and the converted
`models/bs-roformer-vocals/native.safetensors` exist. Other models still take
the packaged Python path. The native job receives explicit arguments rather
than JSON requests; the plug-in still reads the native stdout events and
manifest through its existing cache/event path.

**Current diagnostics and timing contract:** Each native single-model job
writes a measured positive `elapsedSeconds` into its `manifest.json` alongside
the usual stem metadata. Stderr is diagnostic rather than part of the event
protocol: successful BS-RoFormer, MDX23C and MelBand jobs may emit
informational `[native] completed chunk …` lines, and genuine failures also
produce an error event and a non-zero exit. Consumers determine success from
the exit status, `complete` event and validated manifest, not stderr
emptiness. The Session footer shows the recorded duration for single-model
and ensemble jobs and omits the suffix for legacy manifests that have no
timing data.

The helper is installed inside `runtime/app/native` with MLX dylibs and
`mlx.metallib` beside it, using `@loader_path/../lib` rather than a build-tree
rpath. The installed machine was exercised through REAPER 7.86:

- The plug-in selected BS-RoFormer and launched
  `~/Library/Application Support/Stemline/runtime/app/native/bin/stemline-mlx-native --bs-job ...`.
  No `stemline_worker.py` or packaged Python interpreter was started for this job.
- The plug-in displayed real native progress (`Separating on Metal / 1 pass`,
  then postprocessing) and completed with two stems in its waveform view and
  mixer. `manifest.json` records `workerVersion: "0.4.0-native"`,
  `nativeHelper: true`, 48 kHz stereo float32, 240,000 frames.
- The native job log recorded both overlap chunks (0 and 176,400). The job
  directory contained only `input.wav`, `request.json`, stdout/stderr and
  converted stems; inference ran in the native helper.

Compared with the preceding Python 0.3.0 REAPER job on the same synthetic
clip, the native `other` stem had correlation `0.99981` and relative RMS
difference `0.0195`; the intended-vocal test signal is almost entirely
suppressed by BS-RoFormer, so its tiny residual had lower relative agreement
(correlation `0.9906`). The `other` difference includes both model numeric
drift and the different resampler, and is materially larger than the raw
model-rate comparison. Musical-material parity and resampler replacement or
calibration remain required.

## Not yet integrated

This is currently a **single-architecture native path**, not a replacement
backend for the installed product:

- HTDemucs 4 and SCNet Small still need native C++ ports. Their MLX Python
  implementations are much larger (about 1,172 and 726 lines).
- The native BS-RoFormer path is selected by the JUCE launcher and ran inside
  REAPER. Native waveform events are also implemented and verified in the
  plug-in (below). Native cancellation was verified: pressing Cancel while
  REAPER showed the live source/scan/placeholders stopped the native helper,
  removed the incomplete job directory, restored the previous cached stems,
  and displayed `Separation cancelled`. Still missing: normalization for
  applicable models, more granular progress inside a long forward pass,
  resampler calibration, and native SCNet/HTDemucs ports. The installed
  runtime still contains and runs Python for the other two models, so the
  objective of removing the Python runtime dependency is not complete.

### Native live waveform validation

The native helper now generates the same 480-bin quantized envelope format as
the Python worker: source `mix` event after WAV load, then a real `vocals`
partial event after each completed overlap chunk (using the accumulated
weighted prediction divided by overlap weights). The decoded native fixture
events contained 960 int8 values per lane, valid interleaved min/max pairs,
source range -124..127 and partial vocals range -127..112.

In REAPER, the installed native helper produced real live frames:

- Before the first chunk finished, the editor showed the real neutral SOURCE
  contour, the blue animated scan front and lower-opacity source-shaped
  silhouettes for VOCALS and OTHER; the footer displayed native separating
  progress.
- After chunk 0 completed, the connector received the native partial event.
  The editor showed the brighter real predicted VOCALS waveform while OTHER
  remained the lower-opacity complementary placeholder until finalization.
- At completion the plug-in replaced the live state with final normalized
  float32 stems and the SOURCE/VOCALS/OTHER settled view.

Native progress advances at real overlap-chunk boundaries. The helper emits
the environment identity (`MLX 0.33`, Metal GPU), then separating at 0.12,
an update after each completed chunk (for the 5 second test clip: chunk 1 of 2
at 0.52 and chunk 2 of 2 at 0.92), postprocessing at 0.92 and completion.
Within an individual forward pass the UI's animated scan supplies interim
movement. The updated installed helper was verified in REAPER: the footer
read `Separating on Metal / chunk 1 of 2`, environment `MLX 0.33.0 - Metal
GPU`, footer progress reached 50%, and the header state read `Separating /
50%`, while the brighter native partial vocals prediction and real source
overview were displayed.

### Resampler calibration experiment

Native linearity gives a clean calibration check: the native `vocals + other`
sums should equal the native resampling of the original mix. On the one-second
44.1 to 48 kHz fixture, comparing that sum with `librosa.resample(..., res_type="soxr_hq")`
gave:

| Native filter | Relative RMS difference vs soxr_hq | Correlation |
|---|---:|---:|
| Original 64-tap, fc 0.94 | **1.86%** | 0.99983 |
| 128-tap, fc 0.95 | 1.90% | 0.99982 |
| 128-tap, fc 0.995 | 3.90% | 0.99924 |

Widening the passband increased disagreement with soxr's conservative
high-quality rolloff. The original calibrated 64-tap filter was retained.
This is a comparison against the Python reference, not proof of superior
audibility; an output-rate soxr/Accelerate backend or perceptual/residual
tests on real music remain future work. The installed helper and workspace
binary both use the retained filter and pass the two native parity tests.

### Sample-rate-safe native job input

The BS-RoFormer job path now treats 44.1 kHz as model rate rather than assuming
all input WAVs are already at model rate. For a 48 kHz input it emits a
`loading_audio` progress event, converts the stereo source to 44.1 kHz with
the calibrated resampler, performs native model-rate separation, then
converts both stems to the project rate and target frame count. The manifest
preserves original `sourceSampleRate` / `sourceFrameCount` and adds
`modelSampleRate: 44100`.

Verified with a 48,000-frame 48 kHz source WAV targeting 48 kHz:

- manifest: source 48 kHz / 48,000 frames, model 44.1 kHz, output 48 kHz / 48,000;
- native events: `loading_audio` conversion, environment/source overview,
  separating/partial/environment, postprocessing, stems and complete;
- both output WAVs: finite stereo float32, 48,000 frames, peaks ~0.679
  (vocals) and ~0.782 (other);
- the helper now also rejects empty and non-finite input audio.

The rebuilt helper was updated in the installed runtime and both native parity
tests pass.

### Native cancellation verified in REAPER

During a native BS-RoFormer run displaying the live source overview, scan
front and source-shaped placeholders, Cancel was pressed in the plug-in UI.
The native helper exited (no native process remained), no incomplete job
directory remained under Application Support/Stemline/jobs, the previous
cached HTDemucs result returned to the waveform/mixer view, and the footer
reported `Separation cancelled` with the previous stems still available.

### Automated native contract coverage

The opt-in native suite now contains **twenty-six tests**: four BS-RoFormer tests,
two SCNet primitive tests, one SCNet weight fixture/loader test, one SCNet
convolution-module parity test, two SCNet encoder-block parity tests and one
SCNet dual-path BiLSTM parity test and one complete separation-network test.
It also includes one full-audio SCNet forward parity test.
It also includes one SCNet native-job contract test.
It includes three additional SCNet end-to-end/preview checks and one HTDemucs
checkpoint/loader fixture test described below.

1. short single-forward-pass numeric parity;
2. padded-chunk/overlap separation parity;
3. complete `--bs-job` contract: environment event, monotonic native progress,
   actual source/partial waveform base64 decoding and int8 min/max ordering,
   native manifest fields, 48 kHz stereo float32 output shapes/finite values,
   measured peaks matching the manifest and stem/complete event ordering.
4. non-model-rate source conversion: a generated 48 kHz/48,000-frame WAV
   produces the `loading_audio` conversion event, manifest records source
   48 kHz and model 44.1 kHz, both stems return at 48 kHz/48,000 finite frames,
   and source/partial waveform events remain present.

Run with:

```bash
STEMLINE_RUN_NATIVE_MLX_TESTS=1 .venv/bin/python -m unittest tests.test_native_mlx -v
```

All pass (the complete native suite takes roughly 22 seconds). This
does not change the remaining-model gap: SCNet Small and HTDemucs 4 still need
native implementations before the packaged Python runtime can be removed.

### Native-only runtime artifact

`scripts/package_native_runtime.sh` now stages `build/StemlineNativeRuntime`, a
self-contained native deployment unit with no Python interpreter,
site-packages, Torch or librosa:

| Payload | Size |
|---|---:|
| `bin/stemline-mlx-native` | 184 KB |
| `lib/libmlx.dylib` | 22 MB |
| `lib/libjaccl.dylib` | 2.3 MB |
| `lib/mlx.metallib` | 219 MB |
| **Total native-only runtime** | **243 MB** |

The artifact was copied nowhere else and exercised directly with a clean
environment (`env -i HOME=... PATH=/usr/bin:/bin TMPDIR=/tmp`). Its short
single-pass BS-RoFormer output retained correlation `0.999999999` and relative
RMS error `3.58e-5` against the Python reference. `otool -L` shows only
`@rpath/libmlx.dylib`, `libc++` and `libSystem`; the rpath resolves to the
adjacent native `lib` directory. This compares with the Python-capable
runtime (~1.2 GB before the native helper was added; ~1.4 GB installed now
with both payloads). The 243 MB number excludes model
weights and is not yet sufficient for HTDemucs/SCNet because those native
ports do not exist; the Python-capable runtime therefore stays installed.

### Installed plug-in verified with Python payload removed

Backend readiness now accepts either a complete packaged Python backend or
the native helper. To verify that this is not merely a file-level check, the
installed runtime's `python/`, `app/site-packages/`, `app/msst/` and
`app/stemline_worker.py` were temporarily renamed away. Only `app/native/`
(helper, MLX libraries) and the rest of Application Support remained.

The newly rebuilt installed VST3 was opened in REAPER, BS-RoFormer was
selected, and **Separate clip** was enabled. The plug-in launched the native
helper, showed native live source/partial waveform and progress frames,
completed with two final stems in the waveform/mixer view, and reported
`Stems ready`. No Python executable or worker file existed at the time.
The complete Python payload was restored immediately afterwards and its
worker `--version` was checked successfully. This proves the installed
BS-RoFormer path is genuinely native-only; Python remains solely for the
not-yet-ported SCNet and HTDemucs models.

`scripts/install_local.sh` now supports `STEMLINE_NATIVE_ONLY=1` (or `true`)
for a native-BS-only machine. In that mode it stages only
`runtime/app/native/{bin,lib}`, the native manifest and converted BS weights;
it does not copy Python or site-packages. A staging test into an isolated
`STEMLINE_DATA_DIR` produced a **243 MB** runtime with no `python/`,
`site-packages/`, MSST or worker file. The default installer remains the full
Python-capable runtime (~1.4 GB with the native helper overlaid) because
SCNet and HTDemucs still require it.
- BS-RoFormer is now selected and launched natively by the installed JUCE
  plug-in when converted weights are present; native job protocol, WAV I/O,
  resampling, progress, live envelopes and cancellation were exercised in
  REAPER. The Python-capable runtime remains installed for SCNet/HTDemucs.
- The staged native-only runtime measured 243 MB; the installed combined
  runtime is ~1.4 GB because it still carries both native and Python payloads.

### SCNet native port: front-end primitives started

`native/mlx_scnet.cpp` is a separate experimental C++ helper built alongside
the BS-RoFormer helper (`build/native/bin/stemline-mlx-scnet`, ~103 KB). It
does not implement SCNet networks yet, but it implements and tests the first
native building blocks:

- SCNet's rectangular-window reflect-padded normalized STFT (4096 FFT/hop
  1024): native real/imag output shape `[2,2049,44,2]` matched Python
  `mlx_stft_scnet` on the real fixture with relative RMS error `5.58e-7`,
  maximum absolute error `4.29e-6` and correlation effectively 1.0.
- Inverse STFT with normalized complex conversion and rectangular
  overlap-add; native round trip relative RMS error `5.09e-7`.
- Orthogonal FFT FeatureConversion (real/imag concatenation forward,
  complex rFFT/iFFT inverse); native round trip relative RMS error `9.50e-7`.

The two new opt-in tests pass in ~0.4 s:

```bash
STEMLINE_RUN_NATIVE_MLX_TESTS=1 .venv/bin/python -m unittest tests.test_native_mlx.NativeMlxScnetPrimitiveTests -v
```

These primitives are **not yet connected to the plug-in**, and no SCNet
weights have been converted or network layers implemented. Still required:
band splitting/merging with fractional-delay kernels, convolution modules,
feature normalization, dual-path BiLSTM, separation masks, checkpoint
converter and the full SCNet forward/job path. This is a start on the larger
of the two remaining ports, not a working SCNet backend.

### SCNet offline weight conversion

`native/convert_scnet.py` now builds a float16 safetensors artifact offline
through the reference MLX model loader. The source checkpoint contained 372
PyTorch tensors (42.3 MB float32). The converted artifact contains **348
float16 tensors, 21,159,048 bytes (~18 MB)** across three parameter groups:
`encoder` (204), `separation_net` (120), and `decoder` (24).

An important conversion check caught that MLX's generic `model.parameters()`
traversal omitted modules stored in the decoder's list of tuples. The
converter explicitly collects `model.decoder`, adding its 24 fusion/upsample
tensors. A fixture-integrity test checks tensor count, all-F16 dtypes, all
three prefixes and exact safetensors byte length. The third SCNet test passes
with the two primitive tests (~0.4 s total). Converted native SCNet weights
are staged only in the test-data directory, not installed or used by the
plug-in. The C++ network implementation is still required.
The native helper now also opens the converted file through MLX's C++ safetensors
loader (`stemline-mlx-scnet --inspect-weights FILE`): it reports 348 tensors,
resolves representative encoder, forward-LSTM and decoder upsample keys, and
the forward LSTM `Wx` has native shape `[512,128]`. The fixture test executes
this loader and checks those results; the three SCNet tests pass in ~0.9 s.

### First native SCNet learned layer

`mlx_scnet.cpp` now implements the first encoder residual convolution module
(`encoder.0.conv_modules.0.layers.0`) natively: PyTorch-compatible single-group
normalization, Conv1d biases, grouped conv, gated linear unit, SiLU/Swish and
residual connection using the converted float16 weights. The Python reference
used identical float16 weights and the same deterministic input `[2,17,32]`.
On 1,088 output values the native result was numerically identical to the
reference: relative RMS difference `0.0`, max absolute difference `0.0`,
correlation `1.0`, output range -1.34637..1.92164. The new opt-in test passes;
all four current SCNet tests pass in ~0.6 s. Remaining native work includes
layers 1–2 of this module, band split/merge, remaining convolution blocks,
LSTMs, separation network and decoder.

### Native SCNet first encoder block complete

The residual module is now generalized across depth (all three residual layers
of the low band run natively). `scnetSDBlock0` adds sparse-band Conv2d
downsampling, explicit uneven reflect/zero padding, per-band module
application + GELU and the dense 3x3 global convolution. On a deterministic
`[1,2049,5,4]` input it returns skip/output shapes `[1,616,5,32]`, lengths
`[359,201,56]` and original band lengths `[359,803,887]` matching Python MLX.
Against the Python float16 reference: skip relative RMS `1.34e-8`, max abs
`2.38e-7`; output relative RMS `9.03e-8`, max abs `1.19e-6`. All five current
SCNet tests pass in ~1.1 s. Remaining: encoder blocks 1–2 (64/128 channels),
BiLSTM, masks, fusion/upsample decoder, full forward + weight/job integration.

### Native SCNet encoder complete through all three stages

The encoder block implementation is now generalized by block index and input
channels. All three stages were compared against Python MLX using identical
float16 weights and deterministic inputs:

| Block | Input → output shape | Output relative RMS | Skip relative RMS | Lengths / originals |
|---|---|---:|---:|---|
| 0 (4→32) | `[1,2049,5,4]` → `[1,616,5,32]` | 9.03e-8 | 1.34e-8 | 359,201,56 / 359,803,887 |
| 1 (32→64) | `[1,616,5,32]` → `[1,186,5,64]` | 1.01e-7 | 3.07e-8 | 108,61,17 / 108,242,266 |
| 2 (64→128) | `[1,186,5,64]` → `[1,57,5,128]` | 1.09e-7 | 3.27e-8 | 33,19,5 / 33,73,80 |

All finite, max absolute errors between `2.38e-7` and `3.81e-6`. Six SCNet
tests pass in ~1.0 s. Next: DualPathRNN/BiLSTM, mask heads, reversed
fusion/upsample decoder, full model forward and native job integration.

### Native SCNet dual-path BiLSTM verified

The native helper now implements bidirectional LSTM recurrence (four gates,
hidden/cell carry, reverse-sequence pass), frequency-path then time-path
GroupNorm/transpose/BiLSTM/projection/residual blocks, and runs the first
DualPathRNN module at the bottleneck. On deterministic `[1,7,5,128]` input
with converted float16 weights, output `[1,7,5,128]` was numerically
identical to Python MLX: relative RMS `0.0`, max absolute error `0.0`, all
finite. The native block completed in about 0.6 s wall including weight
loading. Seven SCNet tests pass in ~1.3 s. Remaining: six-layer alternating
dual-path/FFT separation wiring, mask heads, fusion decoder, and the full
model/job integration.

### Native SCNet separation network complete

The dual-path block is generalized to even 128-channel and odd 256-channel
layers. `scnetSeparationNet` now runs all six DualPathRNN layers, alternating
forward orthogonal FFT conversion (128→256 features) and inverse conversion
(256→128), including the time-axis FFT length changes. On deterministic
`[1,7,5,128]` input with converted float16 weights, the native `[1,7,4,128]`
output was numerically identical to Python MLX: relative RMS `0.0`, maximum
absolute error `0.0`, all values finite. Native wall time was ~0.74 s including
weight load. Eight SCNet tests pass in ~1.6 s. Remaining: masks/back-projection,
decoder fusion/upsampling, full audio forward and job integration.

### Native SCNet full audio forward pass verified

The decoder is now native: fusion adds the saved skip, doubles/channels
concatenates, runs 3×3 Conv2d + bias, applies gated linear units; the sparse
upsample layer runs three transposed Conv2d paths with strides 1/4/16 and
trims each to original band length. The complete native forward now performs
reflect-padded padding, STFT, all three encoder blocks, six-layer separation
network, all three decoder blocks, complex-to-audio iSTFT and output trimming.

On the one-second stereo 44.1 kHz fixture with converted float16 weights,
Python MLX float16 and native returned `[1,4,2,44100]` (352,800 samples, all
finite), where the four sources are drums, bass, other, vocals as ordered by
the reference. Overall relative RMS difference **3.92e-4**, max absolute
error **1.87e-3**, correlation **0.999999923**. Per-source relative RMS:
drums 1.35e-3, bass 9.06e-5, other 2.66e-4, vocals 6.27e-4. Native wall time
was about **1.18 s including weight load** on M4. Nine SCNet tests pass in
~2.3 s; the native opt-in suite has thirteen tests.

Still not shipped as a native SCNet backend: native progress/waveform events,
job protocol, target-rate resampling, manifest/stem output, JUCE/REAPER
integration. Native HTDemucs remains entirely outstanding, so Python is still
required in the default runtime.

### SCNet native job protocol implemented

`stemline-mlx-scnet --scnet-job WEIGHTS INPUT.wav JOB_DIR TARGET_RATE TARGET_FRAMES NAME`
now runs the complete native SCNet job. It validates/nonempty finite input,
resamples non-44.1k input to model rate, loads native weights, emits environment
and source overview events, runs native inference, resamples four stems to
target rate/frame count, writes stereo float32 WAVs, manifest and stem/complete
events. On the one-second fixture targeting 48 kHz/48,000 frames it completed
in ~1.33 s including load. Manifest reported scnet-small/scnet/native and
produced drums,bass,other,vocals all finite 48 kHz stereo 48,000 frames with
peaks matching manifest: 0.80882, 0.20249, 0.15873, 0.07679. Progress was
0.12 → 0.88; source overview emitted; complete reported four stems.
Ten SCNet tests pass in ~3.3 s. This does not yet emit intermediate partial
stem waveforms, and the JUCE launcher has not yet been switched to the SCNet
helper. No converted SCNet weights are installed under Application Support by
the installer yet (currently only test data).

### Native SCNet integrated and verified in REAPER

The JUCE `SeparationJob` now chooses `runtime/app/native/bin/stemline-mlx-scnet`
with `--scnet-job` when the model is SCNet and converted weights exist;
BS-RoFormer still chooses `stemline-mlx-native`, and HTDemucs falls back to
Python. The installer now copies `build/native/scnet-small.safetensors` to
`models/scnet-small/native.safetensors`. Native-only runtime staging is 244 MB
and its manifest lists both BS-RoFormer and SCNet.

The rebuilt installed VST3 was run in REAPER on the 5-second test clip:
SCNet launched natively (footer `Separating on Metal / SCNet`, `MLX 0.33.0 -
Metal GPU`), and completed to the four-stem waveform/mixer view, `Stems
ready`, footer `SCNet Small / 4 stems / ARA playback`. The newest installed
job `b9866391e3654b1599fb930efeffd60f` has native helper manifest:
`scnet-small`, `scnet`, worker `0.4.0-native`, `mlx-metal`, `nativeHelper:true`,
48 kHz, 240,000 frames, source 44.1 kHz. Four 1,920,044-byte stereo float WAVs
were written for drums (peak 1.115568), bass (0.181845), other (0.202178),
vocals (0.082298). Stdout contained environment, one source waveform event,
two progress events, four stem events and complete; no Python worker process
ran and no native process remained after completion. This validates final
stems, source overview and completion progress for native SCNet. Intermediate
partial SCNet waveforms are not yet emitted (source-shaped placeholders/scan
cover the inference), and final native-SCNet job numerical parity versus the
Python worker still needs a dedicated test. REAPER was closed without saving.

### SCNet normalization added; job-level parity still differs

The SCNet config has `inference.normalize: true`. Native job now computes the
mono-channel mean and population standard deviation, rejects silent input,
feeds `(x-mean)/std` to the model, and denormalizes every stem with
`stem*std+mean` before resampling. The raw model-forward parity above uses
un-normalized model input and is unaffected. Installed helper was updated.

Direct job-level comparison exposed a remaining gap: native `--scnet-job`
passes the full clip to the native model, while Python's `demix_mlx` wraps
SCNet in fixed-length overlap-add chunks. On the 5 s test clip (target 48 kHz,
240,000 frames) against a freshly generated development Python SCNet job:

| Stem | Native peak | Python peak | Relative RMS | Correlation |
|---|---:|---:|---:|---:|
| drums | 1.130244 | 1.162705 | 0.118 | 0.99308 |
| bass | 0.178715 | 0.173739 | 0.00868 | 0.99997 |
| other | 0.199356 | 0.231482 | 0.122 | 0.99257 |
| vocals | 0.07297 | 0.060821 | 1.260 | 0.67050 |

Thus native SCNet job is not yet output-parity equivalent to the Python
worker. Next required work: reproduce `demix_mlx`'s chunk length, reflection
padding, overlap fades and weighted accumulation natively for SCNet, then
recompare final stems. This may also supply genuine intermediate live preview
events at chunk boundaries. Do not describe SCNet as parity validated at job
level yet.

### SCNet overlap-add demix and multi-stem live preview implemented

Native SCNet job now reproduces `demix_mlx` orchestration: effective chunk
485,100 samples (from audio chunk_size), overlap4, step121,275, fade48,510,
border363,825; edge reflection when required; per-chunk zero or reflected
tail padding; linear fade in/out with first/last chunk fades held at one;
weighted accumulation and normalization; reflection-border trimming. For 5 s
it processed two chunks and emitted two partial waveform events, each with
all four decoded lanes drums/bass/other/vocals (480 min/max bins each),
progress 0.12 → 0.50 → 0.88, postprocess, four stems, complete. Installed
helper updated (~2.75 s native job).

Final-stem comparison improved, but did not close entirely:

| Stem | Relative RMS | Correlation |
|---|---:|---:|
| drums | 0.0769 | 0.99708 |
| bass | 0.000716 | 1.00000 |
| other | 0.004864 | 0.99999 |
| vocals | 0.02317 | 0.99973 |

Likely cause of residual drums/vocals difference: the Python loader's generic
`_apply_float16` traversal misses tuple-held decoder modules, so the actual
Python worker may run encoder/separation in float16 but decoder fusion/upsample
weights in float32. Current converted safetensors forces all 348 tensors to
float16, while the full-forward parity reference above explicitly cast decoder
modules to float16 too. Next step is to verify actual mixed-precision worker
execution and preserve decoder float32 tensors in conversion/native loading,
then repeat both raw-forward and final-job parity. The installed helper now
includes native demix/multi-lane preview; job contract test was updated and
passes (~1.4 s). REAPER has not yet been rerun on this updated preview build.

### Mixed precision confirmed and fixed in converter

Direct inspection after `load_mlx_model('scnet', ...)` confirmed encoder and
separation tensors are float16 while all 24 decoder tensors (3 fusion Conv2d,
9 transposed Conv2d weights and their biases) are float32. Converter now
preserves float32 for decoder and casts only encoder/separation to float16.
Artifact grew from 21,159,048 to 23,203,536 bytes: 324 F16 + 24 F32 tensors.
Fixture test updated, corrected weights installed to Application Support.
Native raw full forward now matches the actual worker model's mixed output
with relative RMS 1.01e-6, max abs 1.16e-6, correlation 0.9999999999995
(previous all-F16 reference differed by 7.90e-4 relative). Full forward test
now uses the actual mixed reference with 1e-4 threshold.

Final-job residual is not caused solely by precision. Isolating model rate
(44.1 kHz, 220,500 frames, no resampling) against Python worker gave relative
RMS drums 0.01157, bass 0.000677, other 0.004848, vocals 0.02150 (all corr
>0.9997). At target 48 kHz native-vs-Python relative RMS became drums 0.07688,
bass 0.000683, other 0.004867, vocals 0.02322, showing the calibrated native
resampler accounts for most of the additional drums discrepancy. Remaining
model-rate mismatch (largest vocals ~2.15% relative on very low-energy stem)
and high-quality resampling still need improvement before strict job parity
can be claimed. All 10 SCNet tests pass (~4.0 s) with corrected weights.

### SCNet model-rate job parity achieved

Root cause of the remaining model-rate discrepancy was normalization
precision. Worker uses `mono = mix.mean(axis=0)` in float32, then `.mean()` and
`.std()` float32 reductions. On the 5 s clip NumPy float32 std is 0.12985507
while double-precision std is 0.14075376, materially changing normalized
input and output scale. Native job now computes mono `(L+R)/2`, float32 mean,
float32 variance/std and float32 normalization/denormalization. It still
uses float32 accumulation matching the small absolute error.

Native job at model rate (44.1 kHz, target220,500) vs current Python worker
final stems:

| Stem | Native peak | Python peak | Relative RMS | Max abs | Correlation |
|---|---:|---:|---:|---:|---:|
| drums | 1.142219 | 1.142220 | 2.7e-6 | 2.7e-6 | 1.0 |
| bass | 0.173756 | 0.173756 | 5e-7 | 3e-7 | 1.0 |
| other | 0.232115 | 0.232115 | 1.1e-6 | 2.5e-6 | 1.0 |
| vocals | 0.060772 | 0.060772 | 4.3e-6 | 5e-7 | 1.0 |

This confirms native encoder/separation/decoder, mixed precision, chunking,
fades, accumulation, denormalization and four-stem writing are correct at
model rate. New opt-in end-to-end test `test_scnet_model_rate_job_matches_python_worker`
asserts each stem relative RMS <1e-5 and passes (~1.8 s). Eleven SCNet tests
are defined; ten ran plus prior skipped fixture now runs (total SCNet suite
~5.8 s).

At target48 kHz remaining difference is **only resampling**: native resampler
vs librosa soxr_hq applied to native model-rate stems gave drums relative
0.076655, bass0.000102, other0.000455, vocals0.007734, exactly matching final
job-vs-Python differences. Experiment cutoff0.98 (64 taps) made drums worse
(0.09878) though vocals slightly better0.00725; reverted to calibrated0.94.
Native resampler is still not sample-parity with soxr, most visibly on
high-frequency drums. Next: improve band-limited conversion (higher-quality
polyphase/window or vDSP) without reintroducing a Python runtime. Installed
SCNet helper updated with final normalization/orchestration; weights already
mixed. Native HTDemucs remains entirely missing.

### SCNet resampler calibration improved

SCNet helper now uses a 128-input-tap Blackman-Harris windowed sinc with
cutoff0.957 for upsampling (BS-RoFormer helper remains at its separately
calibrated64-tap0.94). Experiments on native SCNet model-rate stems resampled
then compared against Python final 48 kHz stems:

| Taps / cutoff | Drums rel RMS | Bass | Other | Vocals |
|---|---:|---:|---:|---:|
| 64 / 0.94 (previous) | 0.076655 | 0.000102 | 0.000455 | 0.007734 |
| 128 / 0.94 | 0.075043 | 0.000102 | 0.000425 | 0.006933 |
| 128 / 0.95 | 0.032178 | 0.000100 | 0.000185 | 0.002716 |
| 128 / 0.955 | 0.012847 | 0.000100 | 0.000090 | 0.001227 |
| **128 / 0.957** | **0.010435** | **0.000100** | **0.000086** | **0.000902** |
| 128 / 0.96 | 0.018704 | 0.000100 | 0.000134 | 0.001030 |

Correlation at selected cutoff: drums0.9999457, bass/other1.0, vocals0.9999996;
peaks drums1.160425 vs Python1.162705, bass0.173739 exact, other0.231498 vs
0.231482, vocals0.060820 vs0.060821. This is a large improvement over the
former selection, not exact soxr parity; high-frequency drum transients remain
the dominant residual. Installed SCNet helper updated. Two new end-to-end
regression tests were added: model-rate each stem relative RMS<1e-5 (<5 ppm
measured), and target48 kHz thresholds drums<0.011, bass/other<0.0002,
vocals<0.001. Both pass (~5.0 s together) alongside all other SCNet tests.
BS-RoFormer still uses its separate resampler implementation.

### Native SCNet live multi-stem waveform and progress verified in REAPER

The installed VST3 was run again in REAPER with native SCNet and the updated
helper. At the first partial chunk the UI displayed `Separating / 48%` in the
panel header, footer `Separating on Metal / chunk 1 of 2`, `MLX 0.33.0 - Metal
GPU`, and a progress bar near half. All four stem lanes replaced their dim
source-shaped placeholders with real, brighter native predictions (vocals,
drums, bass, other), covering the source timeline, alongside the neutral real
source overview. The job later settled to `Stems ready`, `SCNet Small / 4
stems / ARA playback`, with the four final waveforms/mixer rows. REAPER was
closed without saving. This verifies native SCNet progress semantics,
multi-lane partial-waveform decoding/JUCE publication, and settled output in
REAPER, not only log-level events.

### HTDemucs native port started: checkpoint converted and loaded in C++

`native/convert_htdemucs.py` builds `.test-data/native/htdemucs-4.safetensors`
through the reference MLX loader: **549 tensors, 84,026,312 bytes (~80 MB), all
float16**. The source `.th` is also ~80 MB; HTDemucs weights are already
float16 in the checkpoint (the worker's generic float16 cast applies only to
BS-RoFormer/SCNet, but does not change these already-half tensors). Parameter
coverage: encoder 88, decoder 88, time encoder 88, time decoder 88,
cross-transformers 188, channel converters 8 and frequency embedding 1.

New experimental `native/mlx_htdemucs.cpp` builds
`build/native/bin/stemline-mlx-htdemucs` (~40 KB). It currently only inspects
weights via MLX's C++ loader (`--inspect-weights FILE`), checking encoder,
decoder, time-branch and cross-transformer tensors and reading a sample. It
reports 549 tensors and encoder.0.conv shape `[48,8,1,4]`; fixture test checks
header counts, all-F16 dtype, byte coverage and native load and passes (~0.08 s).
No HTDemucs inference layer has been ported, the helper is not installed or
launched by JUCE, and HTDemucs still requires Python. This is checkpoint/
loader groundwork, not a working native HTDemucs backend.

### Native HTDemucs front-end primitives verified

`mlx_htdemucs.cpp` now implements periodic-Hann 4096-point/1024-hop analysis
and synthesis. Native `--spectro INPUT.f32 N LENGTH OUT.f32` on the two-channel
one-second fixture produced `[2,2049,44,2]` and matched Python
`mlx_spectro` exactly: relative RMS `0.0`, max absolute `0.0`, same 360,624
values. Native `--roundtrip` reconstruction to `[2,44100]` gave relative RMS
`3.47e-7`, max absolute `4.17e-7`. New opt-in test
`test_hann_spectrogram_roundtrip` passes; both HTDemucs fixture tests pass in
~0.27 s, native suite has eighteen defined tests. Still missing for HTDemucs:
embeddings, convolution encoder/decoder, local attention, cross-transformer,
channel down/upsample, normalization, time-branch wiring, full audio forward
and native job/UI integration. No HTDemucs neural layer is wired yet, so
Python remains required for it.

Native 1D sinusoidal time embedding and 2D interleaved sin/cos frequency-time
embedding are now also implemented for HTDemucs. Native `--embeddings L D H
OUT.f32` on `(7,32,5)` produced shapes `[7,1,32]` and `[1,5,17,32]` and matched
Python `create_sin_embedding_mlx` / `create_2d_sin_embedding_mlx` over 2,944
values with relative RMS `2.00e-8` and max absolute error `3.58e-7`. Third
HTDemucs fixture test passes; all three pass ~0.37 s. Convolution, attention,
transformer and hybrid forward layers remain unimplemented.

`mlx_htdemucs.cpp` also gained a native implementation of encoder.0's
two-layer dilated residual DConv: Conv1d/dilation, PyTorch-compatible
single-group normalization, GELU, pointwise expansion, GLU and LayerScale.
Using converted float16 weights on a deterministic `[2,9,48]` input, the
`--dconv-encoder0` produced finite `[2,9,48]` output (864 values, RMS0.5572,
range-4.707..2.706). It was then compared against the actual Python HTDemucs
`model.encoder[0].dconv` with the same input/weights: relative RMS
`9.37e-8`, max absolute error `4.77e-7`, correlation effectively1.0. New
`test_encoder_dconv_matches_python_mlx` passes; all four HTDemucs tests pass
in ~0.53 s. This layer is not yet integrated into an audio forward path.
Remaining HTDemucs work is still the substantial
convolutional encoder/decoder stack, local and cross attention, channel
converters and hybrid reconstruction.

Native frequency encoder layer zero (`--encoder0-freq`) is now implemented too:
strided Conv2d downsampling, bias, GELU, per-frequency DConv, 1x1 rewrite
convolution and GLU. On deterministic `[1,2049,5,4]` input with actual HT
float16 weights, native output `[1,512,5,48]` matched
`model.encoder[0](x)` in Python MLX with relative RMS `1.46e-7`, max absolute
`5.36e-7`, correlation effectively1.0, all122,880 values finite. New opt-in
test passes; five HTDemucs fixture tests pass ~0.71 s, native suite now
defines21 tests. Remaining: encoder layers1–3, local attention wiring,
cross-transformer, time branch, decoders and final audio reconstruction.

Frequency encoder generalization was tested further. Layer1 (48→96 channels,
output `[1,128,5,96]`) matches Python MLX: relative RMS `2.57e-7`, max abs
`1.04e-7`, correlation effectively1.0, all61,440 values finite. Its opt-in
test passes. The apparent layers2/3 mismatch was traced to stale intermediate
test input: the native chain had read an old reference file before Python
regenerated it. Recomputing sequentially from fresh Python outputs resolves
it completely: layer2 (96→192, output `[1,32,5,192]`) relative RMS `2.62e-7`,
max abs `8.94e-8`, correlation effectively1.0; layer3 (192→384, output
`[1,8,5,384]`) relative RMS `2.95e-7`, max abs `4.77e-7`, correlation
effectively1.0, all finite. The isolated layer2 DConv also matches at5.1e-8.
Seven HTDemucs fixture tests pass ~1.2 s. All four frequency encoder layers
are now parity-validated. They are not yet assembled into a complete encoder
with embeddings/attention, and no decoder/time/cross-transformer exists, so
full HTDemucs remains nonfunctional.

### Metal MLX revival: all four time-encoder layers validated

Following review of complete MIT-licensed MLX HTDemucs implementations, native
MLX development resumed using `.cache/research/demucs-mlx` (andrade0/demucs-mlx
commit61899c0) as reference. The CPU demucs.cpp backend remains installed while
this Metal path is built.

`mlx_htdemucs.cpp --encoder-time INDEX ...` now implements the raw-waveform
time-branch encoder: stride-4 Conv1d kernel8 padding2, GELU, two-layer dilated
DConv, 1x1 rewrite and GLU. Sequential deterministic `[1,1024,2]` input through
layers0..3 produced `[1,256,48]`, `[1,64,96]`, `[1,16,192]`, `[1,4,384]`.
Against Python MLX fork `model.tencoder[i]` relative RMS was respectively
`1.15e-7`, `2.71e-7`, `2.58e-7`, `3.38e-7`; max abs `5.96e-8`..`8.94e-8`,
all finite, correlation effectively1.0. New `test_time_encoder_layers_match_python_mlx`
passes; eight HTDemucs tests pass~1.8s. Remaining native MLX layers: decoders
(frequency/time), local attention, cross-transformer, bottom channel
projections and assembled hybrid forward/job integration.

First frequency decoder layer (`--decoder-freq 0`) is now native: skip addition,
3x3 rewrite Conv2d + bias + GLU, per-frequency dilated DConv, ConvTranspose2d
upsample, frequency trim and GELU. Input `[1,8,5,384]` plus encoder3 skip
produced `[1,32,5,192]`; against Python `model.decoder[0]` relative RMS
`9.39e-8`, max abs `1.91e-6`, correlation effectively1.0, all30,720 finite.
New decoder fixture test passes. Remaining decoder layers1-3 have different
context/norm/last behavior and are not yet generalized or validated; attention,
time decoder and full forward remain.

All remaining frequency decoder stages now pass too. Layer1 input `[1,32,5,192]`
→ `[1,128,5,96]` relative RMS `5.54e-8`; layer2 `[1,128,5,96]` →
`[1,512,5,48]` relative RMS `5.97e-8`; final layer3 applies transposed conv
trim without GELU, `[1,512,5,48]` → `[1,2048,5,16]`, relative RMS `5.29e-7`,
max abs `3.81e-6`, finite. New test covers layers1–3; ten HTDemucs tests pass
~2.6 s. Note Python reference itself returns2048 frequency bins from the
decoder chain; complete model assembly must reproduce its pre-output handling
and reconcile the expected2049-bin STFT layout rather than assuming a bin.
Still missing natively: time decoder, transformer self/cross attention,
channel bottom projections, hybrid output assembly.

### Decisive HTDemucs route found: proven demucs.cpp conversion and C++ runtime

After reviewing outside implementations, the hand-written MLX graph was found
not to be the best engineering path. `https://github.com/sevagh/demucs.cpp`
already implements full HTDemucs v4 hybrid C++17 inference with ggml-format
weights, including encoder/decoder, transformers, time branch and overlap
inference. It is not MLX, but is a native C++ library using Eigen with
Accelerate BLAS on this Mac and no Python runtime.

Cloned commit `4edae497a114de1ccb17ac9b4a2b8fc0144714d7` with submodules into
`.cache/demucs.cpp` (development cache, not packaged). Its official converter
was adapted in the historical development script `native/convert_htdemucs_ggml.py`
(removed from the final tree when the CPU path was retired) to read our installed original
checkpoint directly, with weight-only safe unpickling and no Demucs package
installed. It converted the actual `955717e8-8726e21a.th` checkpoint to
`build/native/ggml/ggml-model-htdemucs-4s-f16.bin`: **533 tensors, 80 MB**
(549 MLX model parameters differ because demucs.cpp names/layout include only
533 inference tensors; converter completed without errors).

Configured and built with:

```bash
cmake -S .cache/demucs.cpp -B build/native/demucs-cpp -G Ninja \
  -DUSE_OPENBLAS=ON -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_OSX_ARCHITECTURES=arm64 -DCMAKE_POLICY_VERSION_MINIMUM=3.5
cmake --build build/native/demucs-cpp --target demucs.cpp.main -j 8
```

It found Apple Accelerate BLAS and built `demucs.cpp.main` successfully.
Running it on our one-second stereo float fixture loaded the model in0.14s and
produced four finite 44.1 kHz stereo outputs in10.5s wall on this M4:
drums peak0.94872 RMS0.035679; bass0.19192/0.112321; other0.26210/0.073886;
vocals0.028206/0.0007184. This is a real successful HTDemucs conversion and
native inference on our installed checkpoint.

Direct sample parity against our MLX-Python worker is not expected as-is:
demucs.cpp deliberately performs random-shift time-invariant inference
(`shifts=1` default, random offset), while our worker path is unshifted;
measured correlations drums0.975, bass0.996, other0.988 and near-silent vocals
0.066 reflect that shift/averaging difference. Upstream documents SDR parity
with PyTorch (not bitwise waveform parity). Next: wrap demucs.cpp's load/infer
API in Stemline's native job protocol (WAV, manifest, progress, waveform
events), install its converted ggml weights, validate in REAPER, then remove
the Python payload. Until that wrapper/UI switch exists this is proven
offline conversion + standalone native inference, not yet an installed
backend.

### Completion status: all three supported models now run without Python

The earlier "HTDemucs remains incomplete" limitation was superseded by the
demucs.cpp integration. `native/mlx_scnet.cpp` now also provides `--ht-job`
(linked with demucs.cpp's Eigen/Accelerate engine), and `SeparationJob` selects
it for HTDemucs when `models/htdemucs-4/htdemucs-native-f16.ggml` exists.
The unified installed helper binary is `runtime/app/native/bin/stemline-mlx-scnet`
(also hosts `--scnet-job` and `--ht-job`). HTDemucs metadata truthfully reports
`device: "cpu-accelerate"`; RenderCache accepts that native identifier and
the UI labels it `Native C++ - Accelerate CPU` instead of claiming Metal.

Installer default changed to **native-only** (`STEMLINE_NATIVE_ONLY` defaults
to1). `scripts/install_local.sh` copied only native helpers and MLX libraries
to Application Support; **python/, app/site-packages/, app/msst/ and
app/stemline_worker.py are absent**. Runtime measured **245 MB**. Converted
weights installed beside originals: BS-RoFormer native.safetensors305 MB,
SCNet mixed-precision native.safetensors22 MB, HTDemucs native ggml80 MB.
Python remains only in the developer `.venv`/build cache, not the installed
product or its runtime path.

Final installed VST3, with that Python-free runtime, was exercised in REAPER:
- HTDemucs: progress **18% mid-inference** observed, footer `Separating /
  HTDemucs native`, `Native C++ - Accelerate CPU`; job then settled `Stems
  ready`, `HTDemucs 4 / 4 stems / ARA playback`, four real waveforms/mixer
  lanes. Newest native job `8cee9563efca4a2383684c2119f5039e`: modelType
  htdemucs, worker0.4.0-native, device cpu-accelerate, nativeHelper true,
  48 kHz240,000 frames, four1920044-byte WAVs, peaks drums1.166502,
  bass0.176631, other0.196010, vocals0.061577. It emitted49 progress updates
  (0.06..0.98), source overview + real prediction full-coverage partial event,
  four stems and complete. HTDemucs uses CPU Accelerate (faster than Python
  MLX for this fixture) and is not MLX; its progress is real during inference.
  Its waveform preview is emitted from the actual native prediction after
  inference (the engine exposes stage progress, not per-segment audio);
  during CPU inference the UI shows real source overview and green scan with
  source-shaped placeholders. It does not provide live chunk-resolved partial
  waveforms. demucs.cpp's built-in random-shift averaging is retained;
  upstream publishes SDR parity with PyTorch, not bitwise waveform parity.
- SCNet: repeated from the same Python-free installed runtime and settled
  `Stems ready / SCNet Small / 4 stems`; newest job
  `3f66c045b38b4fd494949c52c39345a4`, native/mlx-metal, peaks1.16043,
  0.17374,0.23150,0.06082.
- BS-RoFormer: repeated from the same Python-free installed runtime and
  settled `Stems ready / BS-RoFormer Vocals / 2 stems`; newest job
  `059e94c0d3d94791b34882b6937b4bbb`, native/mlx-metal, peaks3e-5,1.01696.
No backend process remained after completion. REAPER was closed without saving.

Thus every supported Stemline model is now installed and runs through native
C++ without the Python runtime. BS/SCNet are MLX Metal; HTDemucs is native
C++17 with Eigen/Accelerate on CPU. The historical MLX HTDemucs sections above
remain as a partial exploratory port, superseded for the product by the
proven demucs.cpp backend. Optional Python fallback remains only for explicit
developer diagnostics (`STEMLINE_NATIVE_ONLY=0`) and is not installed by
default. Limitations: HTDemucs is CPU not Metal, has no chunk-resolved live
partials, and its random-shift inference is not expected to match the MLX
worker sample-for-sample; SCNet's small resampler-only 48 kHz residual remains.

### Final status: complete native MLX Metal HTDemucs replaces the CPU path

This section supersedes the earlier "HTDemucs remains incomplete" and
"completion status" notes above. The CPU `demucs.cpp`/Eigen/Accelerate HTDemucs
path was not kept as a fallback: it was removed from the unified helper's
source, build command and dependencies. The installed product has one HTDemucs
runtime, and it runs through MLX on the Metal GPU.

**Implementation.** `native/mlx_htdemucs.cpp` now contains the complete hybrid
graph in addition to the previously validated primitives. New pieces are:

- frequency-branch GLU decoders returning the pre-upsample features used by
  the bottom and time branches, and all four time-branch decoders with rewrite
  GLU, two-layer dilated DConv and transposed convolution. The validated fork
  MLX graph uses stride 4 on every encoder/decoder stage; matching that actual
  module stride was essential for parity;
- `nn.Linear` equivalent last-axis projections for the four bottom channel
  up/down samplers, and the learned `freq_emb.weight` scaled by 2.0 after the
  first frequency encoder;
- multi-head self-attention layers at cross-transformer indices 0, 2 and 4 and
  bidirectional cross-attention layers at indices 1 and 3 for both `layers`
  and `layers_t`, with fused scaled dot-product attention, QKV/output
  projections, GELU feed-forward blocks, learned gamma layer scales, input
  LayerNorms, per-sample group-norm outputs and 1D/2D sinusoidal positional
  embeddings;
- the outer normalization/denormalization, frequency embedding, encoder skip
  wiring, channel projections, frequency/time decoder orchestration, Nyquist
  zero padding, periodic-Hann inverse STFT and sum of the frequency and time
  branch predictions.

`native/htdemucs_mlx.h` exposes the weight loader and forward pass to the
unified job binary. `scripts/build_native_mlx.sh` compiles `mlx_scnet.cpp` and
`mlx_htdemucs.cpp` together with `-DSTEMLINE_HTDEMUCS_LIBRARY`; it no longer
passes Eigen include paths, links `libdemucs.cpp.lib.a` or passes
`-framework Accelerate`. The unified binary shrank to roughly 437 KB and
`otool -L` shows only `libmlx.dylib` plus macOS system libraries.

**Numerical parity.** All values below compare native C++ MLX Metal against the
fork's Python MLX reference loaded from the same converted float16 checkpoint.

| Check | Inputs | Relative RMS | Max absolute | Correlation |
|---|---|---:|---:|---:|
| Cross-transformer, frequency branch | deterministic `[1,8,44,512]`, time `[1,173,512]` | 2.67e-6 | 1.61e-6 | 1.000000000 |
| Cross-transformer, time branch | same | 6.27e-6 | 2.76e-6 | 1.000000000 |
| Complete hybrid forward, all outputs | one-second `[1,2,44100]` fixture, 352,800 values | **4.57e-7** | **3.87e-7** | **1.000000000** |
| Drums stem | same | 1.40e-6 | 3.87e-7 | 1.000000000 |
| Bass stem | same | 1.75e-7 | 1.04e-7 | 1.000000000 |
| Other stem | same | 4.82e-7 | 2.53e-7 | 1.000000000 |
| Vocals stem (near-silent RMS 3.2e-4) | same | 1.85e-5 | 3.11e-8 | 1.000000000 |

All four time-decoder layers were first checked in isolation: relative RMS
7.06e-8, 7.94e-8, 5.83e-8 and 1.47e-8 for indices 0..3. The complete forward
also matched the per-stage reference trace at normalization, every encoder,
both branch up/down projections, every cross-transformer layer and every
frequency and time decoder.

**Job protocol and live previews.** `mlx_scnet.cpp --ht-job` now loads the
converted safetensors checkpoint and calls the native MLX forward. It mirrors
the reference `demix_mlx` segmentation: 485,100-sample effective segment,
overlap 4 (121,275-sample hop), 48,510-sample linear fade, reflect border for
long inputs, and reflect/constant tail padding. Each completed segment is
accumulated with its crossfade weights and the original timeline is normalized
by accumulated weight. After each segment the helper emits real 480-bin
min/max envelopes for the four accumulated stems, followed by monotonic
progress and chunk messages. Environment/complete events and manifests report
`device: "mlx-metal"`, MLX `0.33.0`, `nativeHelper: true`, and chunk count.

One existing native preview issue was found and fixed while exercising the
multi-chunk path: `emitWaveformMulti` indexed every channel plane using the
total timeline length even though live partial vectors carry only the covered
prefix. This caused an out-of-bounds read for partial previews whose covered
length was smaller than the total. The emitter now derives the channel-plane
stride from each stereo lane's actual length. Final stem events and SCNet
partial previews benefit from the same fix.

Validation of the job path:

- one-second model-rate native job versus Python `demix_mlx`: drums, bass,
  other and vocals relative RMS **1.24e-6, 2.59e-7, 6.62e-7, 8.96e-6**,
  correlation effectively 1.0 for all four;
- a 500,000-sample probe produced **five chunks** and emitted progressive real
  partial envelopes and monotonic progress (`chunk 1 of 5` through
  `chunk 5 of 5`). Native versus Python `demix_mlx` overall stem relative RMS
  was **1.36e-6, 1.87e-7, 5.21e-7 and 5.92e-5** respectively; every crossfade
  region of every stem was checked. The larger vocal figure is a near-silent
  stem at about 2.0e-4 RMS;
- native timings on this 16 GB M4 are observations on synthetic fixtures:
  standalone forward on one full 485,100-sample segment took about 1.6 s wall
  with roughly 3.8 GB peak memory footprint; a one-second 48 kHz native job
  took about 2.0 s wall; the five-chunk 500,000-sample job took about 4.5 s
  wall. These are not performance claims or long-track memory measurements.

**Installed product and REAPER.** The converted checkpoint is staged as
`build/native/htdemucs-4.safetensors` and installed as
`models/htdemucs-4/native.safetensors`. The installer no longer copies or
keeps the old ggml CPU weight. `SeparationJob` looks for sibling
`native.safetensors` for every architecture and launches the unified helper.
The installed runtime was audited at **244 MB**, with no Python interpreter,
worker, site-packages or MSST fork. Under `env -i` with only system paths, the
installed helper and installed weights completed `--ht-job` on `mlx-metal`
with an empty stderr log.

The rebuilt AU/VST3 were installed and opened in REAPER 7.86. The existing
`StemlineTest.rpp` first restored its cached stems. Pressing **Separate again**
launched a fresh installed-helper job on the 5 s synthetic stereo clip:

- REAPER job `ec8f1adbd36f4fb09cf8d8af2a93a416`;
- manifest: helper `0.4.0-native`, model `htdemucs-4`, `device: "mlx-metal"`,
  `mlxVersion: "0.33.0"`, `nativeHelper: true`, 2 overlap chunks, source
  44.1 kHz / 220,500 frames → renderer 48 kHz / 240,000 frames;
- four float32 stereo WAVs (`drums`, `bass`, `other`, `vocals`), each 240,000
  frames / 1,920,044 bytes, all finite and non-silent; peaks 1.127143,
  0.194393, 0.271550 and 0.062159; stderr empty;
- 28 structured events: environment, source waveform, two real partial
  waveform updates, monotonic progress from 0.06 to 0.98 with helper stages
  `spectrogram`, `encoder done`, `cross transformer`, `decoder`, `synthesis`
  and chunk messages, four stem events and complete;
- the editor showed `Metal / working`, footer `Separating on Metal /
  HTDemucs cross transformer`, real source lane and source-derived coloured
  silhouettes while the first pass was running, then settled real four-stem
  waveforms and `Stems ready`. Captures are saved as
  `docs/images/stemline-htdemucs-mlx-live.webp` and
  `docs/images/stemline-htdemucs-mlx-ready.webp`.

REAPER was closed without saving the job-modified project; the prior on-disk
project remains the cached baseline for future reopen tests. No backend
process was left running after the job completed.

**Tests.** `tests/test_native_mlx.py` gained isolated time-decoder tests for all
four layers, a complete cross-transformer parity test, a complete hybrid
forward parity test, the native MLX job contract test and a native-versus-
Python `demix_mlx` parity regression. At this HTDemucs milestone the opt-in native suite contained **31 tests**, all passing, while the then-existing fast non-GPU suite had **17/17** passing. Detailed test notes are in the [development log](development-log.md#tests-and-developer-commands).

**Remaining limits.** This completes the HTDemucs native MLX implementation and
its installed product path; it is still an engineering prototype, not a sound
quality or performance evaluation. Real music, long tracks, memory pressure
over many chunks, thermal behavior and cancellation latency with the new MLX
HTDemucs helper remain to be characterized. Output intentionally follows the
fork's clean-sheet MLX HTDemucs graph rather than the removed random-shift CPU
implementation, so parity is established against that Python MLX reference.
SCNet's small resampler-only 48 kHz difference remains. Binaries are ad-hoc
signed, not Developer ID signed or notarized. Stemline's own code is now
licensed under AGPLv3 (see [LICENSE](../LICENSE)); model-weight redistribution
and Developer ID signing remain separate open questions.

### Native C++ model preparation: downloaded originals become runnable without Python

The public-product gap identified after the MLX port was model preparation:
the app downloaded and verified the original `.th`/`.ckpt` files, but the
native helpers read `native.safetensors` files that were previously produced
only by developer Python scripts. A fresh user had no converter installed.
That gap is now closed by a pure C++ tool and plug-in integration.

**`native/model_convert.cpp` / `stemline-model-convert`.** This standalone
C++20 executable links no MLX, PyTorch, NumPy, Python or network library. It
reads the original Torch ZIP archive with a read-only memory map, parses the
central directory (all entries in these checkpoints are stored uncompressed),
decodes the protocol-2 pickle tensor index and resolves
`torch._utils._rebuild_tensor_v2(storage, offset, shape, stride, ...)` against
the raw storage entries. The unpickler supports exactly the opcodes and
storage types present in the three pinned checkpoints and rejects unsupported
formats rather than guessing. It then applies architecture-specific mappings:

- **HTDemucs:** the original `.th` is a legacy pickled training object whose
  `state` dictionary contains 533 F16 tensors. The converter maps
  `encoder.i`/`tencoder.i`/`decoder.i`/`tdecoder.i` convolution layouts,
  renames DConv parameters (`conv1`, `norm1`, `conv2`, `norm2`,
  `scale.scale`), splits odd cross-attention `in_proj_weight`/`in_proj_bias`
  into Q/K/V projections, renames gamma scales and Linear projections, drops
  the trailing singleton on the four channel-sampler weights, and maps
  `freq_emb.embedding.weight` to `freq_emb.weight`. Output: **549 F16
  tensors, 84,026,312 bytes**.
- **SCNet Small:** the original checkpoint is an OrderedDict of 372 F32
  tensors. The converter mirrors the fork loader's renaming and transposes:
  encoder SD-layer and global convolutions, six SE/DConv blocks across three
  scales, fused dual-path LSTM biases (`bias_ih_l0 + bias_hh_l0` in F32 before
  rounding), linear/norm projections, and decoder fusion/upsample tensors.
  Encoder and separation tensors are cast to F16; all **24 decoder tensors
  remain F32**. Output: **348 tensors (324 F16 + 24 F32), 23,203,536 bytes**.
- **BS-RoFormer Vocals:** the original OrderedDict contains 699 F32 tensors;
  the converter selects the same 675 inference tensors as the reference
  (all except the 24 rotary frequency buffers) and rounds F32 to F16 with
  IEEE round-to-nearest-even. Output: **675 F16 tensors, 319,587,088 bytes**.

Output is deterministic sorted-key safetensors JSON with little-endian raw
tensor planes, written to `OUTPUT.partial` and atomically renamed on success.
Stdout is line-oriented progress (`PROGRESS <fraction> <stage>`) followed by a
`COMPLETE {...}` summary; errors go to stderr with a nonzero exit code.

**Byte-exact parity.** The C++ tool was run against the installed original
downloads and its output compared to the reference safetensors produced by
the Python converters. All three outputs are **byte-for-byte identical**:

| Model | Tensors | Output bytes | SHA-256 (native C++ == Python reference) | Native wall time |
|---|---:|---:|---|---:|
| HTDemucs 4 | 549 | 84,026,312 | `5196560216d3a7d6fefbbf7ec0ffc0cbd36187806403bb96ae99190df165ad7d` | ~0.7 s |
| SCNet Small | 348 | 23,203,536 | `7bd7a5fed8c0179bd257ab8d6a6c91c8aee29b0deb14dc1db5104ad156e894b8` | ~0.15 s |
| BS-RoFormer Vocals | 675 | 319,587,088 | `93675a0193520dbbf4348d7d4f4736b9bd78ba02868f8a33cfc66d361274ea1d` | ~2.2–3.4 s |

Observed peak RSS for the converter was about 176 MB (HTDemucs), 71 MB
(SCNet) and 968 MB (BS-RoFormer, including mapped F32 source pages and the
F16 output buffer). These are single-machine synthetic-fixture observations,
not broad performance claims. The developer Python converters in `native/`
remain reference fixtures only; the default installed runtime never runs
them.

**Plug-in integration.** `ModelManager` now has explicit `Preparing` state
and `ModelView::preparing`. After a download passes size and SHA-256
verification, or when the app refreshes and finds a verified original without
its converted sibling, it launches the sibling helper
`runtime/app/native/bin/stemline-model-convert --arch ARCH --input ORIGINAL
--output native.safetensors` in a tracked native child process. Worker
threads read progress, update the tab/button/footer (`Preparing native
weights`, percentage progress, disabled primary button) and log start/exit/
failure to `logs/model-conversion.log`. The model becomes `installed` only
when both original and converted files exist. Failure leaves the verified
original in place and offers **Retry preparation**, which retries conversion
without redownloading. Removing a model cancels and joins its conversion
thread before deleting the directory. Conversion progress is also shown by a
moving accent line on the selected model tab. `SeparationJob` remains
unchanged and still launches only native helpers.

During REAPER integration testing the first BS-RoFormer attempt exposed an
architecture-name mismatch (`bs_roformer` from the catalog versus
`bs-roformer` in the converter CLI). The converter now accepts both aliases;
the installed diagnostic log records the original failure and the later
successful conversion. This is why conversion failures are logged rather than
silently swallowed.

**Fresh-user validation in REAPER.** The rebuilt plug-ins and runtime were
installed. All three locally generated `native.safetensors` files were moved
out to a temporary backup, leaving only the original downloaded checkpoints
and configs in `~/Library/Application Support/Stemline/models`. The installed
runtime did not contain pre-converted weights.

- On launching the saved REAPER project, the installed plug-in detected the
  missing native caches and automatically launched the installed converter:
  `scnet-small` exited 0 after ~0.32 s, `htdemucs-4` after ~0.82 s and
  `bs-roformer-vocals` after ~3.45 s (three native processes ran concurrently).
  All three regenerated files matched the reference SHA-256 values above.
  `logs/model-conversion.log` contains the final successful START/EXIT lines;
  the earlier BS architecture-alias failure is retained as history.
- A self-heal probe while the plug-in was already running moved all three
  caches aside again. The UI polling detected each missing cache and
  relaunched conversion without restarting REAPER; all three regenerated
  successfully with the same byte counts.
- Pressing **Separate again** then produced job
  `cfe752c140c34b47b0cfae8cd95b65dd`: `device: "mlx-metal"`, MLX `0.33.0`,
  two chunks, four finite 48 kHz stems (240,000 frames each), real partial
  waveform events and monotonic progress, settling to `Stems ready`. The
  stems/peaks matched the earlier native MLX job, confirming that the locally
  converted weights feed the Metal inference path directly.

The installer (`scripts/install_local.sh`) no longer copies converted weights
from `build/native`; packaging includes the converter binary and notices.
Original weights are still fetched from their publishers and never bundled.
The native runtime stays about 244 MB before weights, and Python is not
installed or required to download, convert or separate on Apple Silicon.

**Tests.** `tests/test_native_mlx.py` gained
`NativeModelConverterTests.test_native_converter_reproduces_reference_weights`,
which runs the C++ converter on the locally downloaded originals, validates
monotonic progress, counts and payload bytes, and requires exact SHA-256
equality with the reference safetensors. The native opt-in suite is now
**32 tests**, all passing in about 45 s; the fast non-GPU suite remains
**17/17**, including installed converter/runtime guards. These milestone
counts are historical; detailed test notes are in the [development log](development-log.md#tests-and-developer-commands). Stemline's original
code is now licensed under AGPLv3 (see [LICENSE](../LICENSE)), which does not
grant model redistribution rights; the weights remain local upstream downloads
processed on the user's machine.

### True clean-directory re-download validation

To verify the complete end-user path rather than only a cache self-heal, the
entire `~/Library/Application Support/Stemline/models` directory and the old
conversion log were moved to a temporary `/tmp` backup, leaving the live model
directory empty. The installed runtime, plug-in and configs were untouched;
the backup was deleted after validation. All downloads were initiated by
clicking the installed VST3's own **Download model** button in REAPER 7.86.

| Model | UI action | Fresh original size | Original SHA-256 (matches catalog) | Auto-conversion from log | Native output size / SHA-256 |
|---|---|---:|---|---|---|
| HTDemucs 4 | selected default tab, **Download model** | 84,141,911 B | `8726e21a993978c7ba086d3872e7608d7d5bfca646ca4aca459ffda844faa8b4` | START 19:50:35.183 → EXIT 19:50:35.933 = **0.75 s**, code 0 | 84,026,312 B / `5196560216d3a7d6fefbbf7ec0ffc0cbd36187806403bb96ae99190df165ad7d` |
| SCNet Small | selected **SCNet Small**, **Download model** | 42,434,986 B | `1bc0d1abb20bfdf966dcd07637bafd03e4bc13653d09ef18bc9b3e342eafe2aa` | START 19:50:57.387 → EXIT 19:50:57.608 = **0.22 s**, code 0 | 23,203,536 B / `7bd7a5fed8c0179bd257ab8d6a6c91c8aee29b0deb14dc1db5104ad156e894b8` |
| BS-RoFormer Vocals | selected **BS-RoFormer Vocals**, **Download model** | 639,331,213 B | `5b84f37e8d444c8cb30c79d77f613a41c05868ff9c9ac6c7049c00aefae115aa` | START 19:51:38.534 → EXIT 19:51:40.893 = **2.36 s**, code 0 | 319,587,088 B / `93675a0193520dbbf4348d7d4f4736b9bd78ba02868f8a33cfc66d361274ea1d` |

Observed download behavior: HTDemucs and SCNet completed quickly on this
connection. The BS-RoFormer `.part` file was observed growing from about
223 MB to the full 639,331,213 bytes over roughly 14 seconds, with the model
tab progress line active and the primary action showing **Cancel download**.
Once the complete bytes arrived, SHA-256 verification passed and the
conversion log showed the installed `stemline-model-convert` starting
immediately; the UI then offered **Separate clip**. Every freshly downloaded
original and every generated native file was also `cmp`-identical to its
pre-download backup. The final conversion log contains only these three clean
START/EXIT pairs.

Each freshly prepared model was then run in REAPER on the same 5 s clip:

- **HTDemucs 4:** job `5e7e9492f1364a4a84e0d6f0724ca04b`, `mlx-metal`, two
  chunks, four finite 48 kHz stereo stems (240,000 frames). The UI showed
  `Metal / working`, the animated source-derived silhouettes and then
  `Stems ready`; stdout contained environment, source/real partial waveform
  events, per-stage/chunk progress, four stem events and complete; stderr was
  empty.
- **SCNet Small:** job `e6a55cb5e97f4b75bcf65478989c128b`, `mlx-metal`, four
  finite stems, stderr empty. Mid-run capture showed the real partial stem
  curves replacing silhouettes around the moving scan front at 48%; the model
  settled to `SCNet Small / 4 stems` with `Stems ready`.
- **BS-RoFormer Vocals:** job `557e4c46002e4635b449c854bfb16dad`, `mlx-metal`,
  two stems `vocals` and `other` (the complement), both finite 48 kHz stereo
  WAVs. On this synthetic mostly-instrumental fixture the model's raw vocals
  prediction is near silent (peak 2.59e-5) and the complement carries the
  signal (peak 1.016955), consistent with earlier validation. The helper
  writes two informational progress lines to stderr (`[native] completed
  chunk 0/1 at ...`); exit and job completion succeeded and the UI settled to
  `BS-RoFormer Vocals / 2 stems`, `Stems ready`. The live-progress model
  manifest does not carry an `mlxVersion` field for this helper, while its
  environment event does report MLX `0.33.0`.

The clean-run interface captures are saved as
`docs/images/stemline-fresh-models-scnet-live.webp` and
`docs/images/stemline-fresh-models-bs-roformer-ready.webp`. The installed
models now present in Application Support are the ones freshly downloaded and
converted during this run. REAPER was closed without saving the job-modified
project. One transient automation caveat: after REAPER's window had been
minimized/restored by the desktop harness, an attempted separation reported
the host's ARA sample-access warning; relaunching REAPER normally resolved it
and all three final fresh-download jobs above completed. No Stemline crash,
backend error or conversion failure occurred in this clean run.

## Update: parameterised BS-RoFormer graph and four-stem MUSDB model

The earlier notes above describe the original three-model payload. The
BS-RoFormer helper has since been generalised and a fourth catalog model,
**BS-RoFormer 4-Stem** (`bs-roformer-4`), was added and installed locally.
The history above is retained as the record of that earlier pass.

- `inferBsArch()` in `native/mlx_bs_roformer.cpp` recovers `dim`, transformer
  depth and layer counts, heads, head dimension, band input widths and
  `num_stems` from the converted safetensors shapes. Attention shapes, RoPE
  width, attention scale, band projections, mask estimators, per-stem mask
  stacking, DC zeroing and inverse STFT now use those values instead of the
  vocal checkpoint's former constants.
- `variantFor()` pins only what tensor shapes cannot express: hop 441, chunk
  352,800 and overlap 2 for `bs-roformer-vocals`; hop 441, chunk 485,100 and
  overlap 2 for `bs-roformer-4`. The four-stem checkpoint's mask-head order is
  drums, bass, other, vocals; its job publishes canonical order vocals, drums,
  bass, other. A mismatched id/shape fails closed.
- `stemline-model-convert` keeps its generic BS-RoFormer tensor mapping (all
  non-rotary tensors, identity layout, float16) and now accepts the pinned
  four-stem recipe count of 1,339 in addition to the vocal model's 675.
  Converted four-stem payload: 263,408,200 bytes / 1,339 tensors.
- `SeparationJob` passes the catalog model id to `--bs-job` for BS-RoFormer
  runs, both for single-model and ensemble execution. Existing seven-argument
  helper invocations default to `bs-roformer-vocals`, so the original native
  contract tests are unchanged.
- The helper emits one partial waveform event containing real envelopes for
  all predicted mask heads. For the vocal model that remains the single
  `vocals` lane; for the four-stem model it is drums, bass, other and vocals.

Measured on the M4 / 16 GB machine:

- Python MLX float16 reference versus native complete forward on the 1 s
  fixture: overall relative RMS `1.92e-4`, max absolute `1.05e-4`, per-stem
  correlation above `0.999999`.
- Native chunked `--bs-separate` versus Python `demix_mlx` on that fixture:
  overall relative RMS `3.82e-4`, max absolute `2.74e-4`.
- 15 s stereo fixture, five overlapping 485,100-sample chunks with reflected
  borders and crossfades: overall relative RMS `4.59e-5`, max absolute
  `5.71e-5`; the three non-silent stems correlate above `0.9999999`.
- Five-second synthetic clip through `--bs-job` (44.1 kHz -> 48 kHz): 6.14 s
  wall, peak memory footprint about 4.02 GB, four finite 240,000-frame float
  stems, real four-lane partial waveform event.
- Native ensemble `BS-RoFormer 4-Stem + SCNet Small`: 9.42 s inference,
  4 ms blend, exact 50/50 residual 0; cached 75/25 re-blend 3 ms, residual
  `5.96e-8`. Default HTDemucs 4 + SCNet Small still passes at 7.04 s.
- The installed converter regenerated the four-stem native file in 2.09 s and
  the installed helper separated the 5 s clip under `env -i` from Application
  Support weights only.

At that stage the opt-in native suite had 38 tests: the original 32 plus six
four-stem tests (converter, forward, chunked, overlap, job contract and
named-stem identity). It has since grown to 44 with the MDX23C tests below. The
new tab has not yet been driven through the REAPER GUI.

For the other MSST families requested (drum separation, de-reverb and
de-noise), see [model-expansion-feasibility.md](model-expansion-feasibility.md).
MelBand RoFormer restoration models need a new native architecture port;
the HDemucs DrumSep variant is not implemented. The original MDX23C download
links were dead, but a follow-up
[MDX23C Metal survey](mdx23c-metal-survey.md) found external working
implementations: `stems.cpp` runs the six-stem MDX23C DrumSep checkpoint on
C++/ggml Metal, and `mlx-audio-separator` has an MLX-native Python graph. The
original jarredou release is gone, but the weights are mirrored on Hugging
Face.

## Update: native C++ MLX MDX23C DrumSep

Stemline now implements MDX23C (TFC-TDF v3) directly in C++ MLX rather than
adopting the ggml runtime. Full details are in
[native-mlx-mdx23c.md](native-mlx-mdx23c.md).

- New helper `stemline-mlx-mdx23c` (`native/mlx_mdx23c.cpp`) with `--mdx-job`,
  `--mdx-forward` and `--mdx-separate`. It uses only `mlx::core`: NHWC
  conv2d/conv_transpose2d, manual InstanceNorm over spatial axes, exact GELU,
  frequency-axis linear bottlenecks, periodic-Hann STFT/iSTFT and a six-stem
  generic-demix overlap-add (130,560-sample chunks, four-way overlap, linear
  tenth-chunk fades, reflected outer borders and reflect/zero short-chunk
  padding).
- `stemline-model-convert --arch mdx23c` maps the 319-tensor float32
  checkpoint to OHWI convolution layouts, 437,514,496 payload bytes. The
  catalog pins the Hugging Face `Sucial/MSST-WebUI` mirror because the
  original jarredou release is gone; weights declare no licence.
- Native parity against float32 PyTorch `demix`: overall relative RMS `9.82e-7`
  for one forward chunk, `7.64e-7` for a 1 s two-chunk clip and `6.58e-7` for
  the 5 s synthetic mix across 13 reflected-overlap chunks; maximum absolute
  error stayed below `1e-6`. The Python MLX reference itself matched PyTorch at
  `1.05e-6`.
- Installed job on the 5 s clip at 48 kHz: 8.92 s helper wall, ~3.13 GB peak,
  six finite 240,000-frame stems. Installed clean-environment job: 9.50 s,
  ~3.15 GB. Native engine `stemline_model_e2e` also passed through
  `SeparationJob`, `RenderCache` and the final waveform overview.
- The canonical stem registry and UI gained `kick`, `snare`, `toms`, `hh`,
  `ride`, `crash` with six distinct colours. The model is not eligible for
  the four-stem ensemble. The new tab has not been driven through the REAPER
  GUI.
- At this MDX23C milestone the opt-in native suite had 44 tests (the previous
  38 plus six MDX23C tests) and passed in about 117 s on the M4. Detailed test
  notes are in the [development log](development-log.md#tests-and-developer-commands).

## MelBand RoFormer restoration backend

`native/mlx_melband_roformer.cpp` is the native C++ MLX port for MelBand
RoFormer restoration utilities, compiled as `stemline-mlx-melband`. It adds
librosa-compatible Slaney mel-band gathering/scatter-add, three-linear-layer
Tanh mask MLPs and branch output RMSNorms on top of the shared rotary
transformer/STFT scaffolding, with no Python or PyTorch runtime.

- `native/model_convert.cpp --arch mel_band_roformer` converts the anvuew
  de-reverb and aufr33 de-noise originals to 672 float16 tensors /
  456,405,576 payload bytes each, byte-identical to
  `native/convert_melband.py`.
- Native versus MSST PyTorch parity: de-reverb forward relative RMS 2.15e-5
  (max absolute 3.10e-5); de-noise forward relative RMS 4.91e-4 (max
  absolute 4.50e-4). Chunked separation on 1 s and 5 s clips matched at
  1.60e-3 / 1.61e-3 (de-reverb) and 2.46e-4 / 1.86e-4 (de-noise), with all
  correlations above 0.99999.
- `SeparationJob` selects `stemline-mlx-melband --mb-job` for
  `mel_band_roformer` catalog entries. De-Reverb publishes `noreverb` + `reverb`;
  De-Noise publishes `dry` + `noise`. Both are solo-only and not
  ensemble-eligible.
- The helper job and native single-model engine passed on both models. The
  new tabs have not yet been driven through the REAPER GUI. See
  [native-mlx-melband.md](native-mlx-melband.md) for details.
