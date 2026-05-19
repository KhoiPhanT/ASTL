"""
ASTL Super-Block — MLX native.

Cấu trúc 1 block:
  LN → TimeMix (RWKV SA) → ALIF_att → E/I → residual
  → LN → ChannelMix (RWKV FF) → ALIF_ffn → E/I → residual

Dựa trên RWKV ops đã chứng minh equiv trong sandbox/spikegpt_mlx,
nhưng thay LIF → ALIF và thêm E/I mask.

Ref: plan.md Phase A, idea.md §4
"""

from __future__ import annotations

import mlx.core as mx

from spike_llm.nn.alif import ALIFNeuron
from spike_llm.nn.ei_mask import EIMask


# ---------------------------------------------------------------------------
# Primitive ops (porting from sandbox rwkv_rnn_ops.py — pure MLX, no torch)
# ---------------------------------------------------------------------------

def layer_norm(x: mx.array, weight: mx.array, bias: mx.array, eps: float = 1e-5) -> mx.array:
    """Layer norm — 1-D vector (no batch dim for RNN single-step)."""
    mean = mx.mean(x)
    var = mx.mean(mx.square(x - mean))
    return (x - mean) / mx.sqrt(var + eps) * weight + bias


def _wget(w: dict[str, mx.array], key: str) -> mx.array:
    """Get weight by key, raise helpful error if missing."""
    if key not in w:
        raise KeyError(f"Weight key not found: {key}")
    return w[key]


# ---------------------------------------------------------------------------
# Time-Mix Self-Attention (RWKV-style)
# ---------------------------------------------------------------------------

def time_mix_sa(
    x: mx.array,
    state: list[mx.array],
    layer_i: int,
    w: dict[str, mx.array],
    mem: ALIFNeuron,
) -> mx.array:
    """
    RWKV Time-Mix Self-Attention — single timestep.
    State layout per layer: [ffn_prev, att_prev, att_aa, att_bb, att_pp]
    Indices: 5*i+0 ... 5*i+4
    """
    prefix = f"blocks.{layer_i}.att"
    time_mix_k = _wget(w, f"{prefix}.time_mix_k")
    time_mix_v = _wget(w, f"{prefix}.time_mix_v")
    time_mix_r = _wget(w, f"{prefix}.time_mix_r")
    time_first = _wget(w, f"{prefix}.time_first")
    time_decay = _wget(w, f"{prefix}.time_decay")
    kw = _wget(w, f"{prefix}.key.weight")
    vw = _wget(w, f"{prefix}.value.weight")
    rw = _wget(w, f"{prefix}.receptance.weight")
    ow = _wget(w, f"{prefix}.output.weight")

    s1 = state[5 * layer_i + 1]
    xk = x * time_mix_k + s1 * (1.0 - time_mix_k)
    xv = x * time_mix_v + s1 * (1.0 - time_mix_v)
    xr = x * time_mix_r + s1 * (1.0 - time_mix_r)
    state[5 * layer_i + 1] = x

    r = mx.sigmoid(mx.matmul(rw, xr))
    k = mx.matmul(kw, xk)
    v = mx.matmul(vw, xv)

    aa = state[5 * layer_i + 2]
    bb = state[5 * layer_i + 3]
    pp = state[5 * layer_i + 4]

    ww = time_first + k
    p = mx.maximum(pp, ww)
    e1 = mx.exp(pp - p)
    e2 = mx.exp(ww - p)
    a = e1 * aa + e2 * v
    b = e1 * bb + e2

    ww2 = pp + time_decay
    p2 = mx.maximum(ww2, k)
    e1b = mx.exp(ww2 - p2)
    e2b = mx.exp(k - p2)
    state[5 * layer_i + 2] = e1b * aa + e2b * v
    state[5 * layer_i + 3] = e1b * bb + e2b
    state[5 * layer_i + 4] = p2

    wkv = a / b
    return mem(mx.matmul(ow, r * wkv))


# ---------------------------------------------------------------------------
# Channel-Mix Feed-Forward (RWKV-style)
# ---------------------------------------------------------------------------

def channel_mix_ff(
    x: mx.array,
    state: list[mx.array],
    layer_i: int,
    w: dict[str, mx.array],
    mem: ALIFNeuron,
) -> mx.array:
    """RWKV Channel-Mix FFN — single timestep."""
    prefix = f"blocks.{layer_i}.ffn"
    time_mix_k = _wget(w, f"{prefix}.time_mix_k")
    time_mix_r = _wget(w, f"{prefix}.time_mix_r")
    kw = _wget(w, f"{prefix}.key.weight")
    vw = _wget(w, f"{prefix}.value.weight")
    rw = _wget(w, f"{prefix}.receptance.weight")

    s0 = state[5 * layer_i + 0]
    xk = x * time_mix_k + s0 * (1.0 - time_mix_k)
    xr = x * time_mix_r + s0 * (1.0 - time_mix_r)
    state[5 * layer_i + 0] = x

    r = mx.sigmoid(mx.matmul(rw, xr))
    k = mx.square(mx.maximum(mx.matmul(kw, xk), 0.0))
    kv = mx.matmul(vw, k)
    return mem(r * kv)


# ---------------------------------------------------------------------------
# ASTLBlock — 1 Super-Block
# ---------------------------------------------------------------------------

class ASTLBlock:
    """
    1 ASTL Super-Block = LN → TimeMix+ALIF → E/I → residual
                       → LN → ChannelMix+ALIF → E/I → residual

    Parameters
    ----------
    layer_idx : int
        Index của block (0-based).
    weights : dict[str, mx.array]
        Flat weight dict (key format: "blocks.{i}.xxx").
    dim : int
        Hidden dimension (D). Mặc định 6144.
    alif_kwargs : dict
        Override ALIF parameters (tau_rho, beta_adapt, etc.).
    inhibitory_ratio : float
        Tỷ lệ neurons ức chế. Mặc định 0.2.
    """

    def __init__(
        self,
        layer_idx: int,
        weights: dict[str, mx.array],
        dim: int = 6144,
        alif_kwargs: dict | None = None,
        inhibitory_ratio: float = 0.2,
    ) -> None:
        self.layer_idx = layer_idx
        self.w = weights
        self.dim = dim

        alif_kw = alif_kwargs or {}
        self.alif_att = ALIFNeuron(**alif_kw)
        self.alif_ffn = ALIFNeuron(**alif_kw)
        self.ei_mask = EIMask(dim, inhibitory_ratio)

    def reset_state(self) -> None:
        """Reset ALIF states."""
        self.alif_att.reset_state()
        self.alif_ffn.reset_state()

    def forward(
        self,
        x: mx.array,
        state: list[mx.array],
        *,
        spike_hook: object | None = None,
    ) -> mx.array:
        """
        Forward 1 timestep qua block.

        Parameters
        ----------
        x : mx.array, shape (D,)
            Input vector.
        state : list[mx.array]
            RNN state (5 entries per layer).
        spike_hook : optional
            ISALTracker — gọi on_layer_spike(layer_idx, spikes) nếu có.

        Returns
        -------
        x : mx.array, shape (D,)
            Output vector.
        """
        i = self.layer_idx

        # Layer norm 0 (chỉ block đầu tiên)
        if i == 0:
            ln0_w = _wget(self.w, f"blocks.{i}.ln0.weight")
            ln0_b = _wget(self.w, f"blocks.{i}.ln0.bias")
            x = layer_norm(x, ln0_w, ln0_b)

        # --- Time-Mix Self-Attention ---
        ln1_w = _wget(self.w, f"blocks.{i}.ln1.weight")
        ln1_b = _wget(self.w, f"blocks.{i}.ln1.bias")
        att = time_mix_sa(
            layer_norm(x, ln1_w, ln1_b),
            state, i, self.w, self.alif_att,
        )
        att = self.ei_mask(att)  # E/I balance
        x = x + att

        # Hook: ghi spike attention
        if spike_hook is not None:
            spike_hook.on_layer_spike(i, "att", self.alif_att)

        # --- Channel-Mix FFN ---
        ln2_w = _wget(self.w, f"blocks.{i}.ln2.weight")
        ln2_b = _wget(self.w, f"blocks.{i}.ln2.bias")
        ffn = channel_mix_ff(
            layer_norm(x, ln2_w, ln2_b),
            state, i, self.w, self.alif_ffn,
        )
        ffn = self.ei_mask(ffn)  # E/I balance
        x = x + ffn

        # Hook: ghi spike FFN
        if spike_hook is not None:
            spike_hook.on_layer_spike(i, "ffn", self.alif_ffn)

        return x
