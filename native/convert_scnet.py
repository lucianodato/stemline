#!/usr/bin/env python3
"""Offline SCNet Small checkpoint -> float16 safetensors for a native MLX loader.

Uses the reference fork only at conversion/build time to resolve tensor layout
and parameter names. The shipped native helper will read safetensors directly.
"""
from __future__ import annotations

import argparse
import json
import sys
import types
from pathlib import Path

import mlx.core as mx
import yaml


def flatten(value, prefix="", out=None, preserve_float32=False):
    if out is None:
        out = {}
    if isinstance(value, dict):
        for key, child in value.items():
            flatten(child, f"{prefix}.{key}" if prefix else str(key), out, preserve_float32)
    elif isinstance(value, (list, tuple)):
        for index, child in enumerate(value):
            flatten(child, f"{prefix}.{index}" if prefix else str(index), out, preserve_float32)
    elif isinstance(value, mx.array):
        out[prefix] = value.astype(mx.float16) if value.dtype == mx.float32 and not preserve_float32 else value
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--fork", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    fork = Path(args.fork).resolve()
    sys.path.insert(0, str(fork))
    # Avoid the fork's training-only __init__ imports; only the *_mlx module is needed.
    for name, relative in (("models", "models"), ("models.scnet", "models/scnet"), ("models.bs_roformer", "models/bs_roformer")):
        package = types.ModuleType(name)
        package.__path__ = [str(fork / relative)]
        package.__package__ = name
        sys.modules[name] = package
    from models.scnet.scnet_mlx import load_scnet_mlx_from_ckpt

    config = yaml.unsafe_load(Path(args.config).read_text())
    model = load_scnet_mlx_from_ckpt(config, args.checkpoint)
    tensors = flatten(model.parameters())
    # MLX's generic parameters() traversal skips modules stored in tuples;
    # SCNet's decoder is a list of (FusionLayer, SUlayer) tuples, so collect
    # it explicitly to avoid shipping a converter file missing decoder weights.
    # Match the worker: its generic parameters() traversal casts encoder and
    # separation_net to float16 but leaves tuple-held decoder modules float32.
    tensors.update(flatten({"decoder": model.decoder}, preserve_float32=True))
    mx.eval(list(tensors.values()))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(output), tensors)
    print(json.dumps({"output": str(output), "tensors": len(tensors), "sampleKeys": list(tensors)[:12]}))


if __name__ == "__main__":
    main()
