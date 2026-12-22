#!/usr/bin/env python3
"""Offline MelBand RoFormer checkpoint converter for Stemline's native helper.

This is a build/installation-time reference tool only. It reads the original
PyTorch checkpoint, keeps every inference tensor (dropping the 12 rotary
frequency buffers) and stores float16 safetensors that the shipped C++ MLX
helper reads directly. The native helper never imports Python or Torch.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import mlx.core as mx
import numpy as np
import torch


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    raw = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    state = raw.get("state", raw.get("state_dict", raw.get("model_state_dict", raw))) if isinstance(raw, dict) else raw
    tensors: dict[str, mx.array] = {}
    total = 0
    for name in sorted(state):
        if "rotary_embed.freqs" in name:
            continue
        tensor = state[name]
        if tensor is None or not torch.is_tensor(tensor):
            raise ValueError(f"Unexpected non-tensor checkpoint entry: {name}")
        array = np.ascontiguousarray(tensor.detach().float().numpy(), dtype=np.float16)
        tensors[name] = mx.array(array)
        total += int(array.nbytes)
    if len(tensors) != 672:
        raise ValueError(f"Expected 672 MelBand inference tensors, found {len(tensors)}")
    mx.eval(list(tensors.values()))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(output), tensors)
    print(json.dumps({"output": str(output), "tensors": len(tensors), "float16Bytes": total}))


if __name__ == "__main__":
    main()
