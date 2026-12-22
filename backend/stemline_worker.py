#!/usr/bin/env python3
"""Stemline's isolated inference worker.

This file is deliberately a small adapter, not a second separator. It calls the
native Apple MLX engine exposed by lucianodato/Music-Source-Separation-Training,
writes float WAV stems, and reports machine-readable progress to the JUCE plug-in
on stdout. It never falls back to CPU, PyTorch/MPS, a cloud service, or a
different model: if Metal/MLX inference is unavailable, the job fails loudly.
"""

from __future__ import annotations

import argparse
import base64
import inspect
import json
import os
import platform
import sys
import time
import traceback
from pathlib import Path
from typing import Any

# Packaged builds ship their interpreter and dependencies in
# StemlineRuntime/{python,app/site-packages}. The worker lives in app/ and
# stays launchable from any location because packages are resolved relative to
# this file, never from a developer checkout or a virtualenv on PATH.
_BUNDLED_SITE_PACKAGES = Path(__file__).resolve().parent / "site-packages"
if _BUNDLED_SITE_PACKAGES.is_dir():
    sys.path.insert(0, str(_BUNDLED_SITE_PACKAGES))

EVENT_PREFIX = "STEMLINE_EVENT "
WORKER_VERSION = "0.3.0"
WAVEFORM_BINS = 480
REQUIRED_ARCHITECTURES = {"htdemucs", "scnet", "bs_roformer"}

# Kept short and independent of the heavy UI applications in the fork. The
# native MLX loaders only use torch.load to unpickle PyTorch checkpoints; no
# PyTorch tensor computation is performed by this worker.
LABELS = {
    "vocals": "Vocals",
    "drums": "Drums",
    "bass": "Bass",
    "other": "Other",
    "guitar": "Guitar",
    "piano": "Piano",
    "instrumental": "Instrumental",
}


def emit(event_type: str, **payload: Any) -> None:
    data = {"type": event_type, "workerVersion": WORKER_VERSION, **payload}
    print(EVENT_PREFIX + json.dumps(data, ensure_ascii=True), flush=True)


def emit_progress(stage: str, progress: float, message: str) -> None:
    emit(
        "progress",
        stage=stage,
        progress=max(0.0, min(1.0, float(progress))),
        message=message,
    )


class _ProgressState:
    outer_index = 0
    outer_total = 1
    current_stage = "separating"
    started = 0.0
    last_emit = 0.0
    last_fraction = -1.0


_STATE = _ProgressState()


class _MLXProgress:
    """Drop-in replacement for tqdm.auto.tqdm used to observe fork progress.

    demix_mlx and bigshifts_wrapper_mlx import tqdm.auto internally and report
    their work through update() and iteration. Observing those calls avoids
    copying or forking the inference loop merely to add a progress callback.
    """

    def __init__(self, iterable=None, total=None, desc=None, leave=None, **kwargs):
        self._iterable = iterable
        self._total = total
        self._desc = str(desc or "")
        self._value = 0.0
        if iterable is not None:
            try:
                self._total = len(iterable)
            except TypeError:
                self._total = None
            _STATE.outer_total = max(1, int(self._total or 1))

    def __iter__(self):
        if self._iterable is None:
            return iter(())
        return self._iterate()

    def _iterate(self):
        for index, item in enumerate(self._iterable):
            _STATE.outer_index = index
            yield item

    def update(self, n: float = 1) -> None:
        self._value += float(n)
        total = float(self._total or 0)
        inner = min(1.0, self._value / total) if total > 0 else 0.0
        outer_total = max(1, int(_STATE.outer_total))
        fraction = (_STATE.outer_index + inner) / outer_total
        fraction = max(0.0, min(1.0, fraction))
        now = time.monotonic()
        if fraction - _STATE.last_fraction >= 0.003 or now - _STATE.last_emit >= 0.75:
            _STATE.last_fraction = fraction
            _STATE.last_emit = now
            elapsed = now - _STATE.started
            percent = int(round(fraction * 100))
            emit_progress(
                _STATE.current_stage,
                0.12 + 0.80 * fraction,
                f"Separating on Metal  ·  {percent}%  ·  {elapsed:.0f}s elapsed",
            )

    def close(self) -> None:
        pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, tb):
        return False


def _load_request(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        request = json.load(handle)
    if not isinstance(request, dict):
        raise ValueError("The worker request must be a JSON object.")
    required = ("jobId", "jobDir", "inputPath", "configPath", "checkpointPath", "modelId", "modelType")
    missing = [key for key in required if not isinstance(request.get(key), str) or not request[key]]
    if missing:
        raise ValueError("Worker request is missing required fields: " + ", ".join(missing))
    return request


def _write_error(job_dir: Path, message: str, detail: str) -> None:
    try:
        job_dir.mkdir(parents=True, exist_ok=True)
        (job_dir / "error.json").write_text(
            json.dumps({"message": message, "detail": detail}, ensure_ascii=True), encoding="utf-8"
        )
    except OSError:
        pass


def _denormalize(audio, params):
    import numpy as np

    return audio * np.float32(params["std"]) + np.float32(params["mean"])


def _fit_frames(audio, frames: int | None):
    import numpy as np

    if frames is None or frames <= 0 or audio.shape[-1] == frames:
        return audio
    if audio.shape[-1] > frames:
        return np.ascontiguousarray(audio[..., :frames])
    missing = frames - audio.shape[-1]
    return np.pad(audio, ((0, 0), (0, missing)), mode="constant").astype(np.float32, copy=False)


def _peak_envelope_lanes(
    estimates: dict[str, Any],
    bins: int,
    total_samples: int,
    covered_samples: int | None = None,
) -> list[dict[str, Any]]:
    """Encode compact per-stem min/max envelopes for the plug-in's waveform view.

    Each lane carries ``2 * bins`` signed int8 values, interleaved (min, max),
    normalized to that lane's peak and then base64 encoded. Keeping this in the
    worker keeps transport tiny and avoids streaming raw float audio to the UI.
    The envelope bins always describe the full clip; only bins up to
    ``covered_samples`` contain data, which lets the plug-in draw real partial
    waveforms while the fork is still working through later chunks.
    """
    import numpy as np

    total_samples = max(1, int(total_samples))
    covered = total_samples if covered_samples is None else max(0, min(total_samples, int(covered_samples)))
    bins = max(1, min(int(bins), total_samples))
    starts = (np.arange(bins, dtype=np.int64) * total_samples) // bins
    ends = ((np.arange(bins, dtype=np.int64) + 1) * total_samples) // bins
    # Only relevant for clips shorter than the requested bin count.
    ends = np.maximum(ends, starts + 1)
    ends = np.minimum(ends, total_samples)

    lanes: list[dict[str, Any]] = []
    for stem_id, raw in estimates.items():
        audio = np.asarray(raw, dtype=np.float32)
        if audio.ndim == 1:
            audio = audio[np.newaxis, :]
        if audio.ndim != 2 or audio.shape[-1] < covered:
            raise ValueError(f"Cannot build waveform preview for '{stem_id}': malformed partial audio.")
        audio = audio[:2]
        minima = np.full(bins, np.inf, dtype=np.float32)
        maxima = np.full(bins, -np.inf, dtype=np.float32)
        if covered > 0:
            complete = int(np.searchsorted(ends, covered, side="right"))
            complete = min(complete, bins)
            if complete > 0:
                stop = int(ends[complete - 1])
                for channel in range(audio.shape[0]):
                    segment = audio[channel, :stop]
                    channel_min = np.minimum.reduceat(segment, starts[:complete])
                    channel_max = np.maximum.reduceat(segment, starts[:complete])
                    if channel == 0:
                        minima[:complete] = channel_min
                        maxima[:complete] = channel_max
                    else:
                        minima[:complete] = np.minimum(minima[:complete], channel_min)
                        maxima[:complete] = np.maximum(maxima[:complete], channel_max)
        minima = np.where(np.isfinite(minima), minima, 0.0).astype(np.float32)
        maxima = np.where(np.isfinite(maxima), maxima, 0.0).astype(np.float32)
        peak = float(max(np.max(np.abs(minima)), np.max(np.abs(maxima)))) if bins else 0.0
        scale = peak if np.isfinite(peak) and peak > 1.0e-12 else 1.0
        q_min = np.rint(np.clip(minima / scale, -1.0, 1.0) * 127.0).astype(np.int8)
        q_max = np.rint(np.clip(maxima / scale, -1.0, 1.0) * 127.0).astype(np.int8)
        interleaved = np.empty(bins * 2, dtype=np.int8)
        interleaved[0::2] = q_min
        interleaved[1::2] = q_max
        lanes.append({"id": str(stem_id), "data": base64.b64encode(interleaved.tobytes()).decode("ascii")})
    return lanes


def run_job(request: dict[str, Any]) -> int:
    job_dir = Path(request["jobDir"]).expanduser().resolve()
    input_path = Path(request["inputPath"]).expanduser().resolve()
    config_path = Path(request["configPath"]).expanduser().resolve()
    checkpoint_path = Path(request["checkpointPath"]).expanduser().resolve()
    model_id = request["modelId"]
    model_type = request["modelType"].lower().strip()
    job_id = request["jobId"]

    job_dir.mkdir(parents=True, exist_ok=True)
    _STATE.started = time.monotonic()
    _STATE.last_fraction = -1.0
    _STATE.last_emit = 0.0
    _STATE.current_stage = "validating"

    if platform.system() != "Darwin" or platform.machine() != "arm64":
        raise RuntimeError("Native MLX inference requires an Apple Silicon Mac (macOS arm64).")
    if model_type not in REQUIRED_ARCHITECTURES:
        raise ValueError(
            f"Architecture '{model_type}' is not enabled in this Stemline build. "
            f"Enabled native MLX architectures: {', '.join(sorted(REQUIRED_ARCHITECTURES))}."
        )
    for label, path in (("Input audio", input_path), ("Model config", config_path), ("Model weights", checkpoint_path)):
        if not path.is_file():
            raise FileNotFoundError(f"{label} not found: {path}")

    emit_progress("validating", 0.01, "Checking Apple Silicon and model files")
    import mlx.core as mx

    if not mx.metal.is_available():
        raise RuntimeError("MLX cannot access the Metal GPU on this Mac.")
    emit("environment", platform="macOS", architecture="arm64", device="mlx-metal", mlxVersion=mx.__version__)

    # Import the user's fork directly. No fork source is copied into Stemline.
    fork_root = Path(request.get("forkPath") or os.environ.get("STEMLINE_MSST_PATH") or "").expanduser().resolve()
    if not (fork_root / "utils" / "mlx_engine.py").is_file():
        raise FileNotFoundError(
            "The MSST fork could not be imported. Set forkPath to lucianodato/Music-Source-Separation-Training."
        )
    sys.path.insert(0, str(fork_root))

    import numpy as np
    import soundfile as sf
    import yaml
    import librosa
    from tqdm import auto as _tqdm_auto

    with config_path.open("r", encoding="utf-8") as handle:
        config: dict[str, Any] = yaml.unsafe_load(handle)
    if not isinstance(config, dict):
        raise ValueError("The model configuration is not a YAML mapping.")

    # The model packages' __init__.py files eagerly import their PyTorch
    # training implementations. The native *_mlx modules do not need them, so
    # expose namespace packages pointing at the fork's directories and let
    # load_mlx_model import only the native MLX module. This keeps the worker
    # dependency-light without editing the user's fork.
    import types

    for package_name, relative_dir in (
        ("models", "models"),
        ("models.bs_roformer", "models/bs_roformer"),
        ("models.scnet", "models/scnet"),
    ):
        if package_name not in sys.modules:
            package = types.ModuleType(package_name)
            package.__path__ = [str(fork_root / relative_dir)]
            package.__package__ = package_name
            sys.modules[package_name] = package

    from utils.mlx_engine import bigshifts_wrapper_mlx, is_mlx_available, load_mlx_model

    if not is_mlx_available():
        raise RuntimeError("MLX is not available in this Python environment.")

    audio_cfg = config.get("audio", {}) or {}
    training_cfg = config.get("training", {}) or {}
    inference_cfg = config.get("inference", {}) or {}
    model_sr = int(audio_cfg.get("sample_rate", 44100))
    output_sr = int(request.get("outputSampleRate") or model_sr)
    target_frames = request.get("frameCount")
    target_frames = int(target_frames) if isinstance(target_frames, (int, float)) and int(target_frames) > 0 else None
    declared_source_frames = request.get("sourceFrameCount")
    declared_source_frames = (
        int(declared_source_frames)
        if isinstance(declared_source_frames, (int, float)) and int(declared_source_frames) > 0
        else None
    )
    bigshifts = max(1, min(8, int(request.get("bigshifts") or 1)))
    overlap = request.get("overlap")
    overlap = max(1, int(overlap)) if isinstance(overlap, (int, float)) and overlap else None
    chunk_size = request.get("chunkSize")
    chunk_size = max(1, int(chunk_size)) if isinstance(chunk_size, (int, float)) and chunk_size else None

    emit_progress("loading_audio", 0.03, f"Reading {input_path.name} at {model_sr / 1000:g} kHz")
    mix, loaded_sr = librosa.load(str(input_path), sr=model_sr, mono=False)
    mix = np.asarray(mix, dtype=np.float32)
    if mix.ndim == 1:
        mix = np.stack([mix, mix], axis=0)
    if mix.shape[0] == 1:
        mix = np.repeat(mix, 2, axis=0)
    if mix.shape[0] > 2:
        mix = mix[:2]
    if mix.shape[-1] == 0:
        raise ValueError("The input clip contains no audio frames.")
    mix_orig = mix.copy()
    if not np.isfinite(mix).all():
        raise ValueError("The input clip contains non-finite audio samples.")
    preview_bins = max(64, min(2048, int(request.get("previewBins") or WAVEFORM_BINS)))
    # The source overview arrives before weights load, so the UI can show the
    # real clip immediately and then reveal colored predictions over it.
    emit(
        "waveform",
        phase="source",
        bins=preview_bins,
        coveredFraction=1.0,
        coveredSamples=int(mix_orig.shape[-1]),
        totalSamples=int(mix_orig.shape[-1]),
        lanes=_peak_envelope_lanes({"mix": mix_orig}, preview_bins, mix_orig.shape[-1]),
    )

    norm_params = None
    if inference_cfg.get("normalize") is True:
        mono = mix.mean(axis=0)
        mean = mono.mean()
        std = mono.std()
        if not np.isfinite(std) or std < 1e-8:
            raise ValueError("The input clip is silent or too quiet to normalize safely.")
        mix = ((mix - mean) / std).astype(np.float32, copy=False)
        norm_params = {"mean": float(mean), "std": float(std)}

    emit_progress("loading_model", 0.06, f"Loading {request.get('modelName') or model_id} weights for Metal")
    model, loaded_config, resolved_type = load_mlx_model(model_type, str(config_path), str(checkpoint_path))
    if resolved_type not in REQUIRED_ARCHITECTURES:
        raise RuntimeError(f"Unexpected MLX architecture resolved: {resolved_type}")
    if isinstance(loaded_config, dict):
        config = loaded_config
        training_cfg = config.get("training", {}) or {}
        inference_cfg = config.get("inference", {}) or {}

    target_instrument = training_cfg.get("target_instrument")
    instruments = [target_instrument] if target_instrument else list(
        training_cfg.get("instruments", ["vocals", "bass", "drums", "other"])
    )
    if not instruments:
        raise ValueError("The model configuration names no output stems.")
    emit("model_loaded", architecture=resolved_type, stems=instruments, modelSampleRate=model_sr, elapsedSeconds=time.monotonic() - _STATE.started)

    # Observe the fork's own tqdm progress without changing its source tree.
    _tqdm_auto.tqdm = _MLXProgress
    _STATE.outer_index = 0
    _STATE.outer_total = bigshifts
    _STATE.current_stage = "separating"
    emit_progress("separating", 0.12, f"Separating on Metal  ·  {bigshifts} pass{'es' if bigshifts != 1 else ''}")

    def emit_live_waveform(partial: dict[str, Any], covered: int, total: int) -> None:
        if not isinstance(partial, dict) or not partial:
            return
        emit(
            "waveform",
            phase="partial",
            bins=preview_bins,
            coveredFraction=round(float(covered) / max(1.0, float(total)), 5),
            coveredSamples=int(covered),
            totalSamples=int(total),
            lanes=_peak_envelope_lanes(partial, preview_bins, int(total), int(covered)),
        )

    # The vendored fork carries the small optional preview hook in
    # patches/msst-waveform-preview.patch. If STEMLINE_MSST_PATH points at an older,
    # unmodified checkout, inference still runs: the UI falls back to its
    # progress scan/placeholder until final envelopes are built from the stems.
    supports_preview = "preview_callback" in inspect.signature(bigshifts_wrapper_mlx).parameters
    preview_kwargs: dict[str, Any] = {}
    if supports_preview:
        preview_kwargs = {
            "preview_callback": emit_live_waveform if bigshifts == 1 else None,
            "preview_stride": 1,
        }

    predicted = bigshifts_wrapper_mlx(
        config,
        model,
        mix,
        model_type=resolved_type,
        pbar=True,
        bigshifts=bigshifts,
        chunk_size=chunk_size,
        overlap=overlap,
        # Multi-pass averaging changes which samples have been touched; live
        # preview is emitted for the single-pass runs used by the catalog.
        **preview_kwargs,
    )
    if not isinstance(predicted, dict) or not predicted:
        raise RuntimeError("The MLX engine returned no stems.")
    if norm_params is not None:
        predicted = {name: _denormalize(value, norm_params) for name, value in predicted.items()}

    # Single-target models (for example a vocals-only BS-RoFormer) predict one
    # stem. Provide the complementary "other" stem as original minus target.
    if target_instrument and len(instruments) == 1 and target_instrument in predicted and "other" not in predicted:
        predicted["other"] = mix_orig - predicted[target_instrument]
        instruments.append("other")

    output_stems_dir = job_dir / "stems"
    output_stems_dir.mkdir(parents=True, exist_ok=True)
    stem_entries: list[dict[str, Any]] = []
    total_stems = max(1, len(instruments))
    for idx, name in enumerate(instruments):
        if name not in predicted:
            continue
        estimates = np.asarray(predicted[name], dtype=np.float32)
        if estimates.ndim != 2 or estimates.shape[0] < 1 or estimates.shape[-1] == 0:
            raise RuntimeError(f"Model returned malformed audio for stem '{name}'.")
        if estimates.shape[0] == 1:
            estimates = np.repeat(estimates, 2, axis=0)
        if estimates.shape[0] > 2:
            estimates = estimates[:2]
        if not np.isfinite(estimates).all():
            raise RuntimeError(f"Model produced non-finite samples in stem '{name}'.")
        if output_sr != model_sr:
            emit_progress("postprocessing", 0.92 + 0.05 * (idx / total_stems), f"Converting {LABELS.get(name, name.title())} to {output_sr / 1000:g} kHz")
            estimates = librosa.resample(
                estimates,
                orig_sr=model_sr,
                target_sr=output_sr,
                axis=-1,
                res_type="soxr_hq",
            ).astype(np.float32, copy=False)
        estimates = _fit_frames(np.ascontiguousarray(estimates, dtype=np.float32), target_frames)
        safe_name = "".join(ch for ch in name.lower() if ch.isalnum() or ch in "-_") or f"stem-{idx + 1}"
        relative_file = f"stems/{safe_name}.wav"
        output_path = job_dir / relative_file
        sf.write(str(output_path), estimates.T, output_sr, subtype="FLOAT", format="WAV")
        peak = float(np.max(np.abs(estimates))) if estimates.size else 0.0
        entry = {
            "id": safe_name,
            "label": LABELS.get(name, name.replace("_", " ").title()),
            "file": relative_file,
            "peak": peak,
            "frames": int(estimates.shape[-1]),
        }
        stem_entries.append(entry)
        emit("stem", **entry)

    if not stem_entries:
        raise RuntimeError("No output stems were written.")

    elapsed = time.monotonic() - _STATE.started
    manifest = {
        "schema": 1,
        "workerVersion": WORKER_VERSION,
        "jobId": job_id,
        "modelId": model_id,
        "modelName": request.get("modelName") or model_id,
        "modelType": resolved_type,
        "device": "mlx-metal",
        "bigshifts": bigshifts,
        "sampleRate": output_sr,
        "frameCount": stem_entries[0]["frames"],
        "channels": 2,
        "sourceSampleRate": loaded_sr,
        "sourceFrameCount": declared_source_frames or stem_entries[0]["frames"],
        "resampledOutput": output_sr != model_sr,
        "elapsedSeconds": round(elapsed, 3),
        "createdAt": int(time.time()),
        "stems": stem_entries,
    }
    manifest_path = job_dir / "manifest.json"
    tmp_path = job_dir / "manifest.json.tmp"
    tmp_path.write_text(json.dumps(manifest, ensure_ascii=True, indent=2), encoding="utf-8")
    os.replace(tmp_path, manifest_path)

    emit_progress("finalizing", 0.985, "Writing float WAV stems")
    emit("complete", progress=1.0, manifest=str(manifest_path), elapsedSeconds=round(elapsed, 3), device="mlx-metal", stems=stem_entries)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Stemline native MLX inference worker")
    parser.add_argument("--request", help="Path to a JSON job request")
    parser.add_argument("--version", action="store_true", help="Print the worker version and exit")
    args = parser.parse_args()
    if args.version:
        print(json.dumps({"workerVersion": WORKER_VERSION, "python": platform.python_version(), "platform": platform.platform()}))
        return 0
    if not args.request:
        parser.error("--request is required")
    job_dir: Path | None = None
    try:
        request = _load_request(Path(args.request).expanduser().resolve())
        job_dir = Path(request["jobDir"]).expanduser().resolve()
        return run_job(request)
    except Exception as exc:  # noqa: BLE001 - surfaced to the plug-in as structured diagnostics
        message = str(exc) or exc.__class__.__name__
        detail = traceback.format_exc()
        if job_dir is not None:
            _write_error(job_dir, message, detail)
        emit("error", message=message, detail=detail)
        print(detail, file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
