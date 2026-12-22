# Stemline backend packaging research

> **Historical research note (2026-12-21).** This analysis predates the
> native-only runtime that Stemline now ships. Its size measurements describe
> the earlier optional Python/MLX payload, not the current installed runtime
> (about 245 MB of native helpers, libraries and licences, with no Python).
> For current packaging and build steps, see [README.md](../README.md).

Research date: 2026-12-21. Scope: how audio software ships ML inference without
requiring a developer Python environment, and which option fits Stemline's
native MLX fork.

## Conclusion

There is no widely used "Python runtime packer for audio plug-ins" that turns
an MLX/PyTorch Python stack into a small VST3. Audio software generally keeps
Python in training/export tooling and ships a **native inference runtime** in
or alongside the plug-in.

The installed Stemline 0.3.0 runtime is about **1.2 GB on disk**. The largest
measured parts are:

| Component | Installed size | Why it is there |
|---|---:|---|
| `torch` | 544 MB | Only to unpickle original checkpoints with `torch.load` in the MLX loaders |
| `mlx` | 250 MB | The actual Metal inference engine and its compiled Metal library |
| `llvmlite` + `numba` + `scipy` + `scikit-learn` + `sympy` + `networkx` | about 284 MB combined | Mostly the librosa analysis/resampling dependency chain |
| `numpy` | 26 MB | Array interchange used by MLX loader/worker |
| Standalone CPython | 55 MB | Python interpreter and stdlib |
| `soundfile`, librosa itself, YAML, tqdm, etc. | remainder | Audio file I/O and worker plumbing |

`torch` alone is roughly 45% of the installed footprint and does not execute
the separation model. These measurements explain why changing only the
packager cannot produce a small plug-in.

## What generic Python packaging tools do

| Tool | What it actually solves | Fit for Stemline |
|---|---|---|
| **PyInstaller** | Copies the interpreter, imported packages and native libraries into a folder, or into a self-extracting single file. Its docs explicitly describe one-file mode as slower because it extracts into a temporary directory at launch. | Good generic sidecar automation, **not size reduction**. A one-folder build would still contain torch/MLX/librosa. One-file mode is a poor default for a plug-in that a host launches, and macOS signing must cover embedded binaries. |
| **Nuitka** | Translates Python modules to C and ships a standalone folder or one-file executable. Extension modules and large binary dependencies are still needed. Standalone builds require careful import/data configuration. Nuitka is AGPLv3 with a runtime exception. | Could make the worker harder to read/decompile and may reduce some Python overhead, but will not eliminate the 544 MB torch wheel or 224 MB Metal library. Adds compilation complexity. Not a footprint fix. |
| **Briefcase** | Converts a Python project into a native standalone application bundle for macOS and other app platforms, including signing/packaging workflow. | Designed for applications, not VST3/AU plug-ins; Stemline already has a JUCE native host and only needs an inference helper. Doesn't slim ML dependencies. |
| **PyOxidizer** | Embeds Python and resources in a Rust-built executable, with options for in-memory imports. Its own project-status documentation lists missing/incomplete areas, including native extension handling; the published 0.23 docs list Python 3.8–3.10 support. | Interesting research project, but poorly matched to a large prebuilt ML wheel stack. Evaluate maintenance and extension compatibility before relying on it. |
| **uv + python-build-standalone** | Installs/provisions a self-contained CPython distribution and manages environments. uv's own docs note these standalone distributions come from Astral's `python-build-standalone`. | This is what Stemline's `package_backend.sh` already uses for the interpreter. It solves interpreter provisioning, not dependencies or final plug-in architecture. |
| **Shiv / PEX / zipapps** | Package Python code into an archive, but require a compatible Python on the target machine. | Not standalone; unsuitable for end users. |

Sources: [PyInstaller operating modes](https://pyinstaller.org/en/stable/operating-mode.html),
[PyInstaller macOS signing notes](https://pyinstaller.org/en/stable/feature-notes.html),
[Nuitka user manual](https://nuitka.net/user-documentation/user-manual.html),
[Briefcase](https://github.com/beeware/briefcase),
[PyOxidizer status](https://pyoxidizer.readthedocs.io/en/stable/pyoxidizer_status.html),
[PyOxidizer comparisons](https://pyoxidizer.readthedocs.io/en/stable/pyoxidizer_comparisons.html),
[uv Python management](https://docs.astral.sh/uv/guides/install-python/).

## What audio projects actually do

### Native inference implementation inside or beside the plug-in

- **demucs.cpp** is a C++17 library implementing Demucs v3/v4 hybrid transformer
  inference using Eigen and ggml-format weights. It is a direct precedent for
  stem separation without Python at run time. Its weight conversion uses Python
  tooling at build/preparation time; the deployed inference path is C++. It
  supports Demucs architectures, not Stemline's SCNet or BS-RoFormer catalog.
  The repository is MIT licensed; original model/weight licences still apply.
  See [demucs.cpp](https://github.com/sevagh/demucs.cpp).
- **RTNeural** is a lightweight C++ inference engine made for real-time audio,
  used by several native audio plug-ins. It supports a focused set of layers
  (dense, recurrent, convolution layers) and exports trained weights from
  Python to runtime files. It is not a drop-in implementation for arbitrary
  transformer/spectrogram separation graphs, but it demonstrates the normal
  audio-industry split: Python for training/export, C++ for deployment.
  See [RTNeural](https://github.com/jatinchowdhury18/RTNeural).
- **Spotify Pedalboard** is the reverse relationship from Stemline: a native
  JUCE/C++ audio engine delivered as Python wheels, so Python calls native DSP
  rather than an audio plug-in embedding CPython. It does not need to pack a
  Python training stack inside its VST/AU. See
  [Pedalboard](https://github.com/spotify/pedalboard).

The common pattern is not "freeze a Python app into a VST". It is to put real
time or bulk inference in a compiled native runtime, and leave the Python
ecosystem in the conversion/export reference path.

### Specialized portable inference runtimes

- **MLX C/C++** exposes the same MLX family from native code; MLX C is the
  bridge used by MLX Swift and other language bindings. This is the closest
  native runtime to Stemline's engine, so a native port would still execute
  through MLX/Metal rather than introducing another model framework.
  See [MLX](https://github.com/ml-explore/mlx) and
  [MLX C](https://github.com/ml-explore/mlx-c).
- **ExecuTorch** is PyTorch's on-device runtime, with an experimental MLX
  delegate and a Core ML delegate. Its MLX backend docs describe ahead-of-time
  lowering to a `.pte` program and a C++ runtime, but explicitly call the MLX
  delegate experimental and primarily aimed at LLM/generative workloads.
  Core ML delegation supports CPU/GPU/ANE with fp16/fp32, subject to op and
  dynamic-shape support. Exporting all three Stemline architectures and their
  chunk/STFT logic would require a model-export spike, not merely packaging.
  See [ExecuTorch overview](https://docs.pytorch.org/executorch/stable/intro-overview.html),
  [ExecuTorch MLX backend](https://docs.pytorch.org/executorch/stable/backends/mlx/mlx-overview.html),
  [ExecuTorch Core ML backend](https://docs.pytorch.org/executorch/stable/backends/coreml/coreml-overview.html).
- **ONNX Runtime C++ with CoreML execution provider** is another native route:
  export each model to ONNX once, then use ORT's C++ API and CoreML EP.
  Operator coverage, dynamic shapes and conversion parity must be checked
  per architecture. See [ONNX Runtime CoreML EP](https://onnxruntime.ai/docs/execution-providers/CoreML-ExecutionProvider.html).

All of these still ship native compute libraries and model weights. "Native"
does not mean a few megabytes: for Stemline, MLX itself is about 250 MB before
any Python packages.

## Recommended route for Stemline

### 1. Do not start by replacing the installer with PyInstaller/Nuitka

That repackages the same ML libraries. It does not address the footprint, the
host-launched helper process, or macOS signing of every native library. The
current manual package already works and is auditable. Keep it only as the
packaging mechanism while choosing a runtime strategy.

### 2. Quick, low-risk reduction: remove unused dependency chains

First target **Torch as an execution dependency**. It is already used only to
deserialize original checkpoints. At model installation/build time, convert
weights to a format read by a small native unpickler (for example a documented
tensor container such as safetensors, or a pinned minimal format). Validate
every checkpoint against current MLX loaders and compare outputs numerically.
This can remove roughly **544 MB**, subject to implementation and licence
checks on converted weight copies.

Replace librosa's load/resample use in the worker with a small native audio
helper or C++ implementation using libraries already suitable for plug-ins
(soundfile/libsndfile and soxr, or JUCE's file readers plus a resampler).
That can remove the Numba/LLVM/SciPy/scikit-learn group, roughly another
**250–300 MB**, while keeping the worker's Python logic. The Metal shaders and
`mlx` package (~250 MB) remain.

This path could plausibly reduce the packaged runtime from ~1.2 GB to roughly
**350–450 MB** without rewriting inference, but that is an estimate requiring a
measured prototype. It still ships CPython.

### 3. Preferred end-state: native MLX C++ inference helper

Port the narrow inference surface to C++ using MLX's C/C++ API:

- model loading from the simplified weight container;
- the existing MLX graph implementations for HTDemucs, SCNet and BS-RoFormer;
- chunk/overlap orchestration and the preview hook;
- audio load/resample/write through native audio libraries.

Run that native helper asynchronously from the JUCE plug-in, or link the
inference library if isolation/lifecycle requirements permit. This preserves
the MLX backend and avoids CPython, Torch, librosa and their transitive
packages. Expected footprint is dominated by MLX (~250 MB), native audio code
and the weight files, not a gigabyte virtual environment. Exact size and speed
need a prototype. The main cost is porting and validating three model/family
loaders and keeping parity with the fork's numerical results.

Specialized alternatives (ExecuTorch/ONNX/Core ML, or per-architecture ports
like demucs.cpp) are worth time-boxed export feasibility tests, but none is a
generic packer or a guaranteed replacement for all three current models.

## Suggested next step

Run a short footprint spike before committing to a large port:

1. Measure import/lib usage for each model and decide how much of Torch and
   librosa can be removed.
2. Prototype a native MLX C++ loader for the smallest/common path and compare
   output against the reference worker.
3. Keep the packaged Python backend as the reference implementation until the
   native candidate matches output shapes, waveform envelopes, timing and
   cancellation behavior.

The key finding is that packaging tools solve distribution mechanics, while
the size and architecture problem requires changing the runtime or its
dependencies.
