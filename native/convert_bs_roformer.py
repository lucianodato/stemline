#!/usr/bin/env python3
"""Offline BS-RoFormer checkpoint converter for Stemline's native MLX helper.

This is a build/installation-time tool only. It uses PyTorch to read the
original weights, selects the inference tensors and stores them as float16
safetensors. The shipped helper loads this file with MLX C++ and never imports
Python or Torch.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import mlx.core as mx
import numpy as np
import torch
import yaml


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    cfg = yaml.unsafe_load(Path(args.config).read_text())["model"]
    freqs_per_bands = tuple(cfg["freqs_per_bands"])
    depth = int(cfg["depth"])
    time_depth = int(cfg["time_transformer_depth"])
    freq_depth = int(cfg["freq_transformer_depth"])
    num_stems = int(cfg["num_stems"])
    raw = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    state = raw.get("state", raw.get("state_dict", raw.get("model_state_dict", raw))) if isinstance(raw, dict) else raw

    needed: list[str] = ["final_norm.gamma"]
    for band in range(len(freqs_per_bands)):
        needed += [
            f"band_split.to_features.{band}.0.gamma",
            f"band_split.to_features.{band}.1.weight",
            f"band_split.to_features.{band}.1.bias",
        ]
    for block in range(depth):
        for trans, layers in ((0, time_depth), (1, freq_depth)):
            for layer in range(layers):
                p = f"layers.{block}.{trans}.layers.{layer}"
                needed += [
                    p + ".0.norm.gamma", p + ".0.to_qkv.weight",
                    p + ".0.to_gates.weight", p + ".0.to_gates.bias", p + ".0.to_out.0.weight",
                    p + ".1.net.0.gamma", p + ".1.net.1.weight", p + ".1.net.1.bias",
                    p + ".1.net.4.weight", p + ".1.net.4.bias",
                ]
    for stem in range(num_stems):
        for band in range(len(freqs_per_bands)):
            p = f"mask_estimators.{stem}.to_freqs.{band}.0"
            needed += [p + ".0.weight", p + ".0.bias", p + ".2.weight", p + ".2.bias"]

    tensors: dict[str, mx.array] = {}
    total = 0
    for name in needed:
        if name not in state:
            raise KeyError(f"Missing checkpoint tensor: {name}")
        tensor = state[name]
        if tensor is None:
            raise ValueError(f"Unexpected null tensor: {name}")
        array = np.ascontiguousarray(tensor.detach().float().numpy(), dtype=np.float16)
        tensors[name] = mx.array(array)
        total += int(array.nbytes)
    mx.eval(list(tensors.values()))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(output), tensors)
    print(json.dumps({"output": str(output), "tensors": len(tensors), "float16Bytes": total}))


if __name__ == "__main__":
    main()
