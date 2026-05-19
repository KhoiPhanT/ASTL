"""RWKV RNN ops — port từ SpikeGPT model_run.py (SA, FF, LN)."""

from __future__ import annotations

import mlx.core as mx

from spikegpt_mlx.lif import LIFNodeMLX
from spikegpt_mlx.weights import wget


def layer_norm(x: mx.array, weight: mx.array, bias: mx.array, eps: float = 1e-5) -> mx.array:
    mean = mx.mean(x)
    var = mx.mean(mx.square(x - mean))
    return (x - mean) / mx.sqrt(var + eps) * weight + bias


def channel_mix_ff(
    x: mx.array,
    state: list[mx.array],
    layer_i: int,
    w: dict[str, mx.array],
    mem: LIFNodeMLX,
    *,
    float_mode: str = "fp32",
) -> mx.array:
    prefix = f"blocks.{layer_i}.ffn"
    time_mix_k = wget(w, f"{prefix}.time_mix_k")
    time_mix_r = wget(w, f"{prefix}.time_mix_r")
    kw = wget(w, f"{prefix}.key.weight")
    vw = wget(w, f"{prefix}.value.weight")
    rw = wget(w, f"{prefix}.receptance.weight")

    s0 = state[5 * layer_i + 0]
    xk = x * time_mix_k + s0 * (1.0 - time_mix_k)
    xr = x * time_mix_r + s0 * (1.0 - time_mix_r)
    state[5 * layer_i + 0] = x

    r = mx.sigmoid(mx.matmul(rw, xr))
    k = mx.square(mx.maximum(mx.matmul(kw, xk), 0.0))
    kv = mx.matmul(vw, k)
    return mem(r * kv)


def time_mix_sa(
    x: mx.array,
    state: list[mx.array],
    layer_i: int,
    w: dict[str, mx.array],
    mem: LIFNodeMLX,
    *,
    float_mode: str = "fp32",
) -> mx.array:
    prefix = f"blocks.{layer_i}.att"
    time_mix_k = wget(w, f"{prefix}.time_mix_k")
    time_mix_v = wget(w, f"{prefix}.time_mix_v")
    time_mix_r = wget(w, f"{prefix}.time_mix_r")
    time_first = wget(w, f"{prefix}.time_first")
    time_decay = wget(w, f"{prefix}.time_decay")
    kw = wget(w, f"{prefix}.key.weight")
    vw = wget(w, f"{prefix}.value.weight")
    rw = wget(w, f"{prefix}.receptance.weight")
    ow = wget(w, f"{prefix}.output.weight")

    s1 = state[5 * layer_i + 1]
    xk = x * time_mix_k + s1 * (1.0 - time_mix_k)
    xv = x * time_mix_v + s1 * (1.0 - time_mix_v)
    xr = x * time_mix_r + s1 * (1.0 - time_mix_r)
    state[5 * layer_i + 1] = x

    r = mx.sigmoid(mx.matmul(rw, xr))
    k = mx.matmul(kw, xk)
    v = mx.matmul(vw, xv)
    kk, vv = k, v

    aa = state[5 * layer_i + 2]
    bb = state[5 * layer_i + 3]
    pp = state[5 * layer_i + 4]

    ww = time_first + kk
    p = mx.maximum(pp, ww)
    e1 = mx.exp(pp - p)
    e2 = mx.exp(ww - p)
    a = e1 * aa + e2 * vv
    b = e1 * bb + e2

    ww2 = pp + time_decay
    p2 = mx.maximum(ww2, kk)
    e1b = mx.exp(ww2 - p2)
    e2b = mx.exp(kk - p2)
    state[5 * layer_i + 2] = e1b * aa + e2b * vv
    state[5 * layer_i + 3] = e1b * bb + e2b
    state[5 * layer_i + 4] = p2

    wkv = a / b
    return mem(mx.matmul(ow, r * wkv))
