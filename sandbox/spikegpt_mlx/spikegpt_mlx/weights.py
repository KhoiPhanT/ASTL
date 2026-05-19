"""Load / refine SpikeGPT flat weights (khớp model_run.__init__)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np
import torch

RWKV_RESCALE_LAYER_DEFAULT = 6


def load_torch_state_dict(path: Path) -> dict[str, torch.Tensor]:
    try:
        state = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        state = torch.load(path, map_location="cpu")
    if not isinstance(state, dict):
        raise TypeError(f"Expected dict checkpoint, got {type(state)}")
    return state


def refine_weights(
    w: dict[str, torch.Tensor],
    *,
    float_mode: str = "fp32",
    rwkv_rescale_layer: int = RWKV_RESCALE_LAYER_DEFAULT,
) -> dict[str, torch.Tensor]:
    """Áp dụng cùng logic refine như RWKV_RNN.__init__."""
    out: dict[str, torch.Tensor] = {}
    for key, tensor in w.items():
        t = tensor
        block_id = 0
        if "blocks." in key:
            block_id = int(key.split(".")[1])
        if "att.output.weight" in key:
            t = t / (2 ** int(block_id // rwkv_rescale_layer))
        if "ffn.value.weight" in key:
            t = t / (2 ** int(block_id // rwkv_rescale_layer))
        if ".time_" in key:
            t = t.squeeze()
        if ".time_decay" in key:
            t = -torch.exp(t.float())
        elif ".time_first" in key:
            t = t.float()
        else:
            if float_mode == "fp32":
                t = t.float()
            elif float_mode == "bf16":
                t = t.bfloat16()
            elif float_mode == "fp16":
                t = t.half()
            else:
                t = t.float()
        out[key] = t.detach().clone()
    return out


def load_weights_numpy(path: Path) -> dict[str, np.ndarray]:
    path = Path(path)
    if path.suffix == ".safetensors":
        from safetensors.numpy import load_file

        return dict(load_file(str(path)))
    if path.suffix == ".npz":
        data = np.load(path)
        return {k: data[k] for k in data.files}
    if path.suffix == ".pth":
        raw = load_torch_state_dict(path)
        return {k: v.float().cpu().numpy() for k, v in raw.items()}
    raise ValueError(f"Unsupported weights format: {path}")


def load_weights_mlx(
    path: Path,
    *,
    apply_refine: bool = True,
    float_mode: str = "fp32",
    rwkv_rescale_layer: int = RWKV_RESCALE_LAYER_DEFAULT,
) -> dict[str, mx.array]:
    if path.suffix == ".pth":
        raw = load_torch_state_dict(path)
        if apply_refine:
            raw = refine_weights(
                raw, float_mode=float_mode, rwkv_rescale_layer=rwkv_rescale_layer
            )
        return {k: mx.array(v.detach().cpu().numpy()) for k, v in raw.items()}

    np_weights = load_weights_numpy(path)
    if apply_refine:
        torch_w = {k: torch.from_numpy(v) for k, v in np_weights.items()}
        torch_w = refine_weights(
            torch_w, float_mode=float_mode, rwkv_rescale_layer=rwkv_rescale_layer
        )
        return {k: mx.array(v.detach().cpu().numpy()) for k, v in torch_w.items()}
    return {k: mx.array(v) for k, v in np_weights.items()}


def wget(w: dict[str, mx.array], key: str) -> mx.array:
    if key not in w:
        raise KeyError(key)
    return w[key]


def infer_n_layer(weights: dict[str, Any]) -> int:
    return len({int(k.split(".")[1]) for k in weights if k.startswith("blocks.")})
