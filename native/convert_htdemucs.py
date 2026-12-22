#!/usr/bin/env python3
"""Offline HTDemucs 4 checkpoint -> float32 MLX safetensors fixture."""
from __future__ import annotations
import argparse, json, sys, types
from pathlib import Path
import mlx.core as mx
import yaml


def flatten(value, prefix="", out=None):
    if out is None:
        out = {}
    if isinstance(value, dict):
        for k, v in value.items():
            flatten(v, f"{prefix}.{k}" if prefix else str(k), out)
    elif isinstance(value, (list, tuple)):
        for i, v in enumerate(value):
            flatten(v, f"{prefix}.{i}" if prefix else str(i), out)
    elif isinstance(value, mx.array) and value.dtype in (mx.float32, mx.float16):
        out[prefix] = value
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--fork", required=True)
    p.add_argument("--output", required=True)
    a = p.parse_args()
    fork = Path(a.fork).resolve(); sys.path.insert(0, str(fork))
    for n, d in (("models", "models"), ("models.bs_roformer", "models/bs_roformer"), ("models.scnet", "models/scnet")):
        m = types.ModuleType(n); m.__path__ = [str(fork / d)]; m.__package__ = n; sys.modules[n] = m
    from models.htdemucs_mlx import load_htdemucs_mlx_from_ckpt
    model = load_htdemucs_mlx_from_ckpt(yaml.unsafe_load(Path(a.config).read_text()), a.checkpoint)
    tensors = flatten(model.parameters())
    mx.eval(list(tensors.values()))
    out = Path(a.output); out.parent.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(out), tensors)
    print(json.dumps({"output": str(out), "tensors": len(tensors), "dtypes": sorted({str(v.dtype) for v in tensors.values()}), "sampleKeys": list(tensors)[:10]}))


if __name__ == "__main__":
    main()
