"""
ASTLModel — Full ASTL model dạng mlx.nn.Module, sẵn sàng training.

Kiến trúc:
  Embedding(V, D) → [Block_0 ... Block_5] × Thalamic Gate → LN → Head(D, V)

Mỗi Block:
  LN → TimeMix(RWKV SA) → ALIF_att → E/I → residual
  → LN → ChannelMix(RWKV FF) → ALIF_ffn → E/I → residual

Thiết kế:
  - nn.Module: tất cả trainable weights tự động collected cho gradient.
  - ALIF + EIMask + Gate + Tracker: non-Module objects, managed riêng.
  - RNN mode: single-token forward (stateful).

Ref: plan.md Phase A — A1+A4+A5
"""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn

from spike_llm.nn.alif import ALIFNeuron
from spike_llm.nn.ei_mask import EIMask, LocalLateralInhibition
from spike_llm.nn.thalamic_gate import ThalamicGate
from spike_llm.isal.tracker import ISALTracker


# ─── Sub-modules ────────────────────────────────────────────────────

class RWKVTimeMix(nn.Module):
    """RWKV Time-Mix Self-Attention weights."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.key = nn.Linear(dim, dim, bias=False)
        self.value = nn.Linear(dim, dim, bias=False)
        self.receptance = nn.Linear(dim, dim, bias=False)
        self.output = nn.Linear(dim, dim, bias=False)
        # Time-mix interpolation params (learnable 1D vectors)
        self.time_mix_k = mx.ones((dim,)) * 0.5
        self.time_mix_v = mx.ones((dim,)) * 0.5
        self.time_mix_r = mx.ones((dim,)) * 0.5
        self.time_first = mx.zeros((dim,))
        self.time_decay = mx.full((dim,), -1.0)


class RWKVChannelMix(nn.Module):
    """RWKV Channel-Mix FFN weights."""

    def __init__(self, dim: int, ffn_dim: int) -> None:
        super().__init__()
        self.key = nn.Linear(dim, ffn_dim, bias=False)
        self.value = nn.Linear(ffn_dim, dim, bias=False)
        self.receptance = nn.Linear(dim, dim, bias=False)
        self.time_mix_k = mx.ones((dim,)) * 0.5
        self.time_mix_r = mx.ones((dim,)) * 0.5


class ASTLBlockModule(nn.Module):
    """1 ASTL Super-Block — nn.Module version for training."""

    def __init__(self, layer_idx: int, dim: int, ffn_dim: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx

        # Layer norms
        if layer_idx == 0:
            self.ln0 = nn.LayerNorm(dim)
        self.ln1 = nn.LayerNorm(dim)
        self.ln2 = nn.LayerNorm(dim)

        # Trainable weights
        self.att = RWKVTimeMix(dim)
        self.ffn = RWKVChannelMix(dim, ffn_dim)


# ─── RNN Forward Ops (pure functions, use Module weights) ───────────

def _time_mix_forward(
    x: mx.array,
    att: RWKVTimeMix,
    state_prev: mx.array,
    state_aa: mx.array,
    state_bb: mx.array,
    state_pp: mx.array,
) -> tuple[mx.array, mx.array, mx.array, mx.array, mx.array]:
    """
    RWKV Time-Mix SA — single timestep.
    WKV exp/log-sum-exp computed in float32 for numerical stability.
    Returns: (output, new_state_prev, new_aa, new_bb, new_pp)
    """
    xk = x * att.time_mix_k + state_prev * (1.0 - att.time_mix_k)
    xv = x * att.time_mix_v + state_prev * (1.0 - att.time_mix_v)
    xr = x * att.time_mix_r + state_prev * (1.0 - att.time_mix_r)

    r = mx.sigmoid(att.receptance(xr))
    k = att.key(xk)
    v = att.value(xv)

    # === WKV in float32 — exp() overflows in float16 ===
    k_f32 = k.astype(mx.float32)
    v_f32 = v.astype(mx.float32)
    tf_f32 = att.time_first.astype(mx.float32)
    td_f32 = att.time_decay.astype(mx.float32)
    aa_f32 = state_aa.astype(mx.float32)
    bb_f32 = state_bb.astype(mx.float32)
    pp_f32 = state_pp.astype(mx.float32)

    ww = tf_f32 + k_f32
    p = mx.maximum(pp_f32, ww)
    e1 = mx.exp(pp_f32 - p)
    e2 = mx.exp(ww - p)
    a = e1 * aa_f32 + e2 * v_f32
    b = e1 * bb_f32 + e2

    ww2 = pp_f32 + td_f32
    p2 = mx.maximum(ww2, k_f32)
    e1b = mx.exp(ww2 - p2)
    e2b = mx.exp(k_f32 - p2)
    new_aa = e1b * aa_f32 + e2b * v_f32
    new_bb = e1b * bb_f32 + e2b
    new_pp = p2
    # === End float32 WKV ===

    wkv = (a / b).astype(x.dtype)
    out = att.output(r * wkv)

    # Keep WKV state in float32 to prevent accumulation errors
    return out, x, new_aa, new_bb, new_pp


def _channel_mix_forward(
    x: mx.array,
    ffn: RWKVChannelMix,
    state_prev: mx.array,
) -> tuple[mx.array, mx.array]:
    """
    RWKV Channel-Mix FFN — single timestep.
    Returns: (output, new_state_prev)
    """
    xk = x * ffn.time_mix_k + state_prev * (1.0 - ffn.time_mix_k)
    xr = x * ffn.time_mix_r + state_prev * (1.0 - ffn.time_mix_r)

    r = mx.sigmoid(ffn.receptance(xr))
    k = mx.square(mx.maximum(ffn.key(xk), 0.0))
    kv = ffn.value(k)

    return r * kv, x

def _time_mix_forward_sequence(
    x_seq: mx.array,
    att: RWKVTimeMix,
    state_prev_att: mx.array,
    state_aa: mx.array,
    state_bb: mx.array,
    state_pp: mx.array,
) -> tuple[mx.array, mx.array, mx.array, mx.array, mx.array]:
    """Sequence mode time mix."""
    # x_seq: (T, D) or (B, T, D)
    is_batched = x_seq.ndim == 3
    if is_batched:
        B, T, D = x_seq.shape
        x_prev = mx.concatenate([state_prev_att[:, None, :], x_seq[:, :-1, :]], axis=1)
    else:
        T, D = x_seq.shape
        x_prev = mx.concatenate([state_prev_att[None, :], x_seq[:-1, :]], axis=0)

    xk = x_seq * att.time_mix_k + x_prev * (1.0 - att.time_mix_k)
    xv = x_seq * att.time_mix_v + x_prev * (1.0 - att.time_mix_v)
    xr = x_seq * att.time_mix_r + x_prev * (1.0 - att.time_mix_r)

    k_seq = att.key(xk)
    v_seq = att.value(xv)
    r_seq = mx.sigmoid(att.receptance(xr))

    out_list = []
    aa = state_aa.astype(mx.float32)
    bb = state_bb.astype(mx.float32)
    pp = state_pp.astype(mx.float32)

    tf = att.time_first.astype(mx.float32)
    td = att.time_decay.astype(mx.float32)

    for t in range(T):
        k_t = k_seq[:, t] if is_batched else k_seq[t]
        v_t = v_seq[:, t] if is_batched else v_seq[t]
        
        k_t = k_t.astype(mx.float32)
        v_t = v_t.astype(mx.float32)

        ww1 = pp + tf
        p1 = mx.maximum(ww1, k_t)
        e1 = mx.exp(ww1 - p1)
        e2 = mx.exp(k_t - p1)

        a = e1 * aa + e2 * v_t
        b = e1 * bb + e2
        wkv = (a / b).astype(x_seq.dtype)
        out_list.append(wkv)

        ww2 = pp + td
        p2 = mx.maximum(ww2, k_t)
        e1b = mx.exp(ww2 - p2)
        e2b = mx.exp(k_t - p2)
        aa = e1b * aa + e2b * v_t
        bb = e1b * bb + e2b
        pp = p2

    wkv_seq = mx.stack(out_list, axis=1 if is_batched else 0)
    out_seq = att.output(r_seq * wkv_seq)
    
    new_state_prev = x_seq[:, -1] if is_batched else x_seq[-1]
    return out_seq, new_state_prev, aa, bb, pp


def _channel_mix_forward_sequence(
    x_seq: mx.array,
    ffn: RWKVChannelMix,
    state_prev: mx.array,
) -> tuple[mx.array, mx.array]:
    """Sequence mode channel mix."""
    is_batched = x_seq.ndim == 3
    if is_batched:
        x_prev = mx.concatenate([state_prev[:, None, :], x_seq[:, :-1, :]], axis=1)
    else:
        x_prev = mx.concatenate([state_prev[None, :], x_seq[:-1, :]], axis=0)

    xk = x_seq * ffn.time_mix_k + x_prev * (1.0 - ffn.time_mix_k)
    xr = x_seq * ffn.time_mix_r + x_prev * (1.0 - ffn.time_mix_r)

    r = mx.sigmoid(ffn.receptance(xr))
    k = mx.square(mx.maximum(ffn.key(xk), 0.0))
    kv = ffn.value(k)

    new_state_prev = x_seq[:, -1] if is_batched else x_seq[-1]
    return r * kv, new_state_prev


# ─── RNN State Management ──────────────────────────────────────────

def init_rnn_state(n_layers: int, dim: int, dtype: mx.Dtype = mx.float32) -> list[mx.array]:
    """
    Tạo RNN state ban đầu.
    Mỗi layer cần 5 state arrays: [ffn_prev, att_prev, att_aa, att_bb, att_pp]
    """
    state = []
    for _ in range(n_layers):
        state.append(mx.zeros((dim,), dtype=dtype))         # ffn_prev
        state.append(mx.zeros((dim,), dtype=dtype))         # att_prev
        state.append(mx.zeros((dim,), dtype=mx.float32))    # att_aa (keep float32 for WKV stability)
        state.append(mx.zeros((dim,), dtype=mx.float32))    # att_bb (keep float32 for WKV stability)
        state.append(mx.full((dim,), -1e30, dtype=mx.float32)) # att_pp (init very negative)
    return state


# ─── ASTLModel ──────────────────────────────────────────────────────

class ASTLModel(nn.Module):
    """
    ASTL — Asynchronous Spatiotemporal Ledger.

    6-Layer, D=6144, FFN 4×, ~3.6B params (float32).
    Training-ready with mlx.nn.Module.

    Parameters
    ----------
    config : dict
        Must contain: n_layer, n_embd, ffn_ratio, vocab_size.
        Optional: alif_kwargs, gate_kwargs, ei_ratio.
    """

    def __init__(self, config: dict) -> None:
        super().__init__()
        self.config = config
        self.n_layer = config["n_layer"]
        self.n_embd = config["n_embd"]
        self.vocab_size = config["vocab_size"]
        ffn_dim = self.n_embd * config.get("ffn_ratio", 4)

        # ─── Trainable ───
        self.emb = nn.Embedding(self.vocab_size, self.n_embd)
        self.blocks = [
            ASTLBlockModule(i, self.n_embd, ffn_dim)
            for i in range(self.n_layer)
        ]
        self.ln_out = nn.LayerNorm(self.n_embd)
        self.head = nn.Linear(self.n_embd, self.vocab_size, bias=False)

        # ─── Non-trainable (ALIF, E/I, Gate, Tracker) ───
        alif_kw = config.get("alif_kwargs", {
            "tau": 2.0, "tau_rho": 20.0, "beta_adapt": 0.3,
        })
        ei_ratio = config.get("ei_ratio", 0.2)

        # Helper to process single float or list of floats per layer
        def _process_layer_param(param_name, default_val):
            val = alif_kw.get(param_name, default_val)
            if isinstance(val, (int, float)):
                return [float(val)] * self.n_layer
            elif isinstance(val, list):
                if len(val) != self.n_layer:
                    raise ValueError(
                        f"Length of '{param_name}' ({len(val)}) must match n_layer ({self.n_layer})!"
                    )
                return [float(x) for x in val]
            else:
                raise TypeError(
                    f"Invalid type for '{param_name}': {type(val)}. Expected float or list of floats."
                )

        threshold_default = alif_kw.get("v_threshold_base", 1.0)
        beta_default = alif_kw.get("beta_adapt", 0.3)
        v_threshold_att = _process_layer_param("v_threshold_base_att", threshold_default)
        if "v_threshold_base_ffn" in alif_kw:
            v_threshold_ffn = _process_layer_param("v_threshold_base_ffn", threshold_default)
        else:
            ffn_multiplier = float(alif_kw.get("ffn_threshold_multiplier", 1.125))
            v_threshold_ffn = [x * ffn_multiplier for x in v_threshold_att]

        beta_adapt_att = _process_layer_param("beta_adapt_att", beta_default)
        beta_adapt_ffn = _process_layer_param("beta_adapt_ffn", beta_default)

        # Extract other common parameters
        tau = float(alif_kw.get("tau", 2.0))
        tau_rho = float(alif_kw.get("tau_rho", 20.0))
        v_reset = float(alif_kw.get("v_reset", 0.0))
        decay_input = bool(alif_kw.get("decay_input", True))
        self.spike_gain_att = float(config.get("spike_gain_att", alif_kw.get("spike_gain_att", 1.0)))
        self.spike_gain_ffn = float(config.get("spike_gain_ffn", alif_kw.get("spike_gain_ffn", 1.0)))
        att_ceiling_default = config.get("inhibition_ceiling_att", alif_kw.get("inhibition_ceiling_att", None))
        ffn_ceiling_default = config.get("inhibition_ceiling_ffn", alif_kw.get("inhibition_ceiling_ffn", None))
        self.inhibition_ceiling_att = self._process_optional_layer_float(
            att_ceiling_default, self.n_layer
        )
        self.inhibition_ceiling_ffn = self._process_optional_layer_float(
            ffn_ceiling_default, self.n_layer
        )
        firing_reg_cfg = config.get("firing_regularization", {}) or {}
        self.firing_reg_enabled = bool(firing_reg_cfg.get("enabled", False))
        self.firing_reg_weight = float(firing_reg_cfg.get("weight", 0.0))
        self.firing_reg_ideal_att = self._process_layer_float(
            firing_reg_cfg.get(
                "ideal_att_by_layer",
                firing_reg_cfg.get("ideal_att", firing_reg_cfg.get("target_att", 0.12)),
            ),
            self.n_layer,
        )
        self.firing_reg_ideal_ffn = self._process_layer_float(
            firing_reg_cfg.get(
                "ideal_ffn_by_layer",
                firing_reg_cfg.get("ideal_ffn", firing_reg_cfg.get("target_ffn", 0.14)),
            ),
            self.n_layer,
        )
        self.firing_reg_min_att = self._process_layer_float(
            firing_reg_cfg.get("min_att_by_layer", firing_reg_cfg.get("min_att", 0.07)),
            self.n_layer,
        )
        self.firing_reg_min_ffn = self._process_layer_float(
            firing_reg_cfg.get("min_ffn_by_layer", firing_reg_cfg.get("min_ffn", 0.08)),
            self.n_layer,
        )
        self.firing_reg_max_att = self._process_layer_float(
            firing_reg_cfg.get("max_att_by_layer", firing_reg_cfg.get("max_att", 0.15)),
            self.n_layer,
        )
        self.firing_reg_max_ffn = self._process_layer_float(
            firing_reg_cfg.get("max_ffn_by_layer", firing_reg_cfg.get("max_ffn", 0.17)),
            self.n_layer,
        )
        self.firing_reg_low_weight = float(firing_reg_cfg.get("low_weight", 0.35))
        self.firing_reg_high_weight = float(firing_reg_cfg.get("high_weight", 1.0))
        self.firing_reg_component_weight_att = float(firing_reg_cfg.get("component_weight_att", 0.8))
        self.firing_reg_component_weight_ffn = float(firing_reg_cfg.get("component_weight_ffn", 1.2))
        self._firing_reg_terms: list[mx.array] = []
        self._firing_reg_low_terms: list[mx.array] = []
        self._firing_reg_high_terms: list[mx.array] = []

        local_cfg = config.get("local_inhibition", alif_kw.get("local_inhibition", {})) or {}
        self.local_inhibition_enabled = bool(local_cfg.get("enabled", False))
        local_group_size = int(local_cfg.get("group_size", 32))

        # 2 ALIF neurons per block (att + ffn) with layer-wise parameters
        self._alif_att = []
        self._alif_ffn = []
        for i in range(self.n_layer):
            common_kw = {
                "tau": tau,
                "tau_rho": tau_rho,
                "v_reset": v_reset,
                "decay_input": decay_input,
            }
            self._alif_att.append(ALIFNeuron(
                **common_kw,
                v_threshold_base=v_threshold_att[i],
                beta_adapt=beta_adapt_att[i],
                refractory_steps=int(alif_kw.get("refractory_steps_att", alif_kw.get("refractory_steps", 0))),
            ))
            self._alif_ffn.append(ALIFNeuron(
                **common_kw,
                v_threshold_base=v_threshold_ffn[i],
                beta_adapt=beta_adapt_ffn[i],
                refractory_steps=int(alif_kw.get("refractory_steps_ffn", alif_kw.get("refractory_steps", 0))),
            ))
        self._ei_mask = EIMask(
            self.n_embd,
            ei_ratio,
            group_size=local_group_size if self.local_inhibition_enabled else None,
        )

        self._local_att: list[LocalLateralInhibition | None] = [None] * self.n_layer
        self._local_ffn: list[LocalLateralInhibition | None] = [None] * self.n_layer
        if self.local_inhibition_enabled:
            target_att = self._process_layer_float(
                local_cfg.get("target_att_by_layer", local_cfg.get("target_att", 0.03)),
                self.n_layer,
            )
            target_ffn = self._process_layer_float(
                local_cfg.get("target_ffn_by_layer", local_cfg.get("target_ffn", 0.04)),
                self.n_layer,
            )
            trace_att = self._process_layer_float(
                local_cfg.get("trace_decay_att_by_layer", local_cfg.get("trace_decay_att", 0.80)),
                self.n_layer,
            )
            trace_ffn = self._process_layer_float(
                local_cfg.get("trace_decay_ffn_by_layer", local_cfg.get("trace_decay_ffn", 0.88)),
                self.n_layer,
            )
            inh_trace_att = self._process_layer_float(
                local_cfg.get(
                    "inhibitory_trace_decay_att_by_layer",
                    local_cfg.get("inhibitory_trace_decay_att", trace_att),
                ),
                self.n_layer,
            )
            inh_trace_ffn = self._process_layer_float(
                local_cfg.get(
                    "inhibitory_trace_decay_ffn_by_layer",
                    local_cfg.get("inhibitory_trace_decay_ffn", trace_ffn),
                ),
                self.n_layer,
            )
            fatigue_trace_att = self._process_layer_float(
                local_cfg.get(
                    "fatigue_trace_decay_att_by_layer",
                    local_cfg.get("fatigue_trace_decay_att", trace_att),
                ),
                self.n_layer,
            )
            fatigue_trace_ffn = self._process_layer_float(
                local_cfg.get(
                    "fatigue_trace_decay_ffn_by_layer",
                    local_cfg.get("fatigue_trace_decay_ffn", trace_ffn),
                ),
                self.n_layer,
            )
            gain_att = self._process_layer_float(
                local_cfg.get("threshold_gain_att_by_layer", local_cfg.get("threshold_gain_att", 1.8)),
                self.n_layer,
            )
            gain_ffn = self._process_layer_float(
                local_cfg.get("threshold_gain_ffn_by_layer", local_cfg.get("threshold_gain_ffn", 2.4)),
                self.n_layer,
            )
            max_off_att = self._process_layer_float(
                local_cfg.get("max_threshold_offset_att_by_layer", local_cfg.get("max_threshold_offset_att", 0.25)),
                self.n_layer,
            )
            max_off_ffn = self._process_layer_float(
                local_cfg.get("max_threshold_offset_ffn_by_layer", local_cfg.get("max_threshold_offset_ffn", 0.35)),
                self.n_layer,
            )
            scale_gain_att = self._process_layer_float(
                local_cfg.get("residual_scale_gain_att_by_layer", local_cfg.get("residual_scale_gain_att", 7.0)),
                self.n_layer,
            )
            scale_gain_ffn = self._process_layer_float(
                local_cfg.get("residual_scale_gain_ffn_by_layer", local_cfg.get("residual_scale_gain_ffn", 9.0)),
                self.n_layer,
            )
            recruit_att = self._process_layer_float(
                local_cfg.get(
                    "inhibitory_recruitment_gain_att_by_layer",
                    local_cfg.get("inhibitory_recruitment_gain_att", 1.0),
                ),
                self.n_layer,
            )
            recruit_ffn = self._process_layer_float(
                local_cfg.get(
                    "inhibitory_recruitment_gain_ffn_by_layer",
                    local_cfg.get("inhibitory_recruitment_gain_ffn", 1.0),
                ),
                self.n_layer,
            )
            fatigue_gain_att = self._process_layer_float(
                local_cfg.get("fatigue_gain_att_by_layer", local_cfg.get("fatigue_gain_att", 0.6)),
                self.n_layer,
            )
            fatigue_gain_ffn = self._process_layer_float(
                local_cfg.get("fatigue_gain_ffn_by_layer", local_cfg.get("fatigue_gain_ffn", 0.6)),
                self.n_layer,
            )
            floor_att = float(local_cfg.get("residual_floor_att", 0.40))
            floor_ffn = float(local_cfg.get("residual_floor_ffn", 0.30))
            ei_aware = bool(local_cfg.get("ei_aware", False))
            fatigue_target_multiplier = float(local_cfg.get("fatigue_target_multiplier", 1.15))
            self._local_att = [
                LocalLateralInhibition(
                    self.n_embd,
                    group_size=local_group_size,
                    target_rate=target_att[i],
                    trace_decay=trace_att[i],
                    inhibitory_trace_decay=inh_trace_att[i],
                    fatigue_trace_decay=fatigue_trace_att[i],
                    ei_mask=self._ei_mask.mask,
                    ei_aware=ei_aware,
                    inhibitory_recruitment_gain=recruit_att[i],
                    fatigue_gain=fatigue_gain_att[i],
                    fatigue_target_multiplier=fatigue_target_multiplier,
                    threshold_gain=gain_att[i],
                    max_threshold_offset=max_off_att[i],
                    residual_scale_gain=scale_gain_att[i],
                    residual_floor=floor_att,
                )
                for i in range(self.n_layer)
            ]
            self._local_ffn = [
                LocalLateralInhibition(
                    self.n_embd,
                    group_size=local_group_size,
                    target_rate=target_ffn[i],
                    trace_decay=trace_ffn[i],
                    inhibitory_trace_decay=inh_trace_ffn[i],
                    fatigue_trace_decay=fatigue_trace_ffn[i],
                    ei_mask=self._ei_mask.mask,
                    ei_aware=ei_aware,
                    inhibitory_recruitment_gain=recruit_ffn[i],
                    fatigue_gain=fatigue_gain_ffn[i],
                    fatigue_target_multiplier=fatigue_target_multiplier,
                    threshold_gain=gain_ffn[i],
                    max_threshold_offset=max_off_ffn[i],
                    residual_scale_gain=scale_gain_ffn[i],
                    residual_floor=floor_ffn,
                )
                for i in range(self.n_layer)
            ]

        gate_kw = config.get("gate_kwargs", {"threshold": 0.05, "max_passes": 4})
        self._gate = ThalamicGate(**gate_kw)
        self._tracker = ISALTracker(
            n_layers=self.n_layer, dim=self.n_embd
        )

        # RNN state
        self._state: list[mx.array] | None = None

    @staticmethod
    def _process_optional_layer_float(value, n_layer: int) -> list[float | None]:
        if value is None:
            return [None] * n_layer
        if isinstance(value, (int, float)):
            return [float(value)] * n_layer
        if isinstance(value, list):
            if len(value) != n_layer:
                raise ValueError("Layer-wise value length must match n_layer")
            return [None if v is None else float(v) for v in value]
        raise TypeError("Expected None, float, or list for layer-wise value")

    @staticmethod
    def _process_layer_float(value, n_layer: int) -> list[float]:
        if isinstance(value, (int, float)):
            return [float(value)] * n_layer
        if isinstance(value, list):
            if len(value) != n_layer:
                raise ValueError("Layer-wise value length must match n_layer")
            return [float(v) for v in value]
        raise TypeError("Expected float or list for layer-wise value")

    def reset_state(self) -> None:
        """Reset all stateful components for new sequence."""
        self._state = init_rnn_state(self.n_layer, self.n_embd, dtype=self.head.weight.dtype)
        for alif in self._alif_att + self._alif_ffn:
            alif.reset_state()
        for local in self._local_att + self._local_ffn:
            if local is not None:
                local.reset_state()
        self._firing_reg_terms = []
        self._firing_reg_low_terms = []
        self._firing_reg_high_terms = []
        self._gate.reset_metrics()
        self._tracker.reset_metrics()

    def eval_and_detach_state(self) -> None:
        """
        Evaluate and detach all state variables (RWKV + ALIF).
        CRITICAL to prevent memory leaks in MLX from unbound graph growth
        during TBPTT.
        """
        all_states = []
        if self._state is not None:
            all_states.extend(self._state)
            
        for alif in self._alif_att + self._alif_ffn:
            if alif.v is not None:
                all_states.append(alif.v)
            if alif.rho is not None:
                all_states.append(alif.rho)
        for local in self._local_att + self._local_ffn:
            if local is not None and local.trace is not None:
                all_states.append(local.trace)
                
        if all_states:
            mx.eval(*all_states)
            
        if self._state is not None:
            self._state = [mx.stop_gradient(s) for s in self._state]
            
        for alif in self._alif_att + self._alif_ffn:
            if alif.v is not None:
                alif.v = mx.stop_gradient(alif.v)
            if alif.rho is not None:
                alif.rho = mx.stop_gradient(alif.rho)
        for local in self._local_att + self._local_ffn:
            if local is not None and local.trace is not None:
                local.trace = mx.stop_gradient(local.trace)

    def set_homeostatic_offsets(
        self,
        att_offsets: list[float] | None = None,
        ffn_offsets: list[float] | None = None,
    ) -> None:
        """Apply non-trainable per-layer threshold offsets from homeostasis."""
        if att_offsets is not None:
            if len(att_offsets) != self.n_layer:
                raise ValueError("att_offsets length must match n_layer")
            for alif, offset in zip(self._alif_att, att_offsets):
                alif.set_homeostatic_offset(offset)
        if ffn_offsets is not None:
            if len(ffn_offsets) != self.n_layer:
                raise ValueError("ffn_offsets length must match n_layer")
            for alif, offset in zip(self._alif_ffn, ffn_offsets):
                alif.set_homeostatic_offset(offset)

    def _ensure_state(self) -> list[mx.array]:
        if self._state is None:
            self._state = init_rnn_state(self.n_layer, self.n_embd, dtype=self.head.weight.dtype)
        return self._state

    def _local_for(self, layer_idx: int, component: str) -> LocalLateralInhibition | None:
        return self._local_att[layer_idx] if component == "att" else self._local_ffn[layer_idx]

    def _gain_for(self, component: str) -> float:
        return self.spike_gain_att if component == "att" else self.spike_gain_ffn

    def _ceiling_for(self, layer_idx: int, component: str) -> float | None:
        if component == "att":
            return self.inhibition_ceiling_att[layer_idx]
        return self.inhibition_ceiling_ffn[layer_idx]

    def _alif_ei_step(
        self,
        alif: ALIFNeuron,
        current: mx.array,
        layer_idx: int,
        component: str,
    ) -> tuple[mx.array, mx.array]:
        local = self._local_for(layer_idx, component)
        threshold_offset = local.threshold_offset_for(current) if local is not None else None
        spike = alif(current, threshold_offset=threshold_offset)
        self._record_firing_regularization(spike, layer_idx, component)
        signed = self._ei_mask.signed_with_ceiling(
            spike,
            gain=self._gain_for(component),
            active_ceiling=self._ceiling_for(layer_idx, component),
        )
        if local is not None:
            signed = local.apply_and_update(signed, spike)
        return signed, spike

    def _record_firing_regularization(self, spike: mx.array, layer_idx: int, component: str) -> None:
        if not self.firing_reg_enabled or self.firing_reg_weight <= 0.0:
            return
        rate = mx.mean(spike.astype(mx.float32))
        if component == "att":
            min_rate = self.firing_reg_min_att[layer_idx]
            max_rate = self.firing_reg_max_att[layer_idx]
            comp_weight = self.firing_reg_component_weight_att
        else:
            min_rate = self.firing_reg_min_ffn[layer_idx]
            max_rate = self.firing_reg_max_ffn[layer_idx]
            comp_weight = self.firing_reg_component_weight_ffn
        low_excess = mx.maximum(min_rate - rate, 0.0) / (min_rate + 1e-6)
        high_excess = mx.maximum(rate - max_rate, 0.0) / (max_rate + 1e-6)
        low_penalty = comp_weight * self.firing_reg_low_weight * mx.square(low_excess)
        high_penalty = comp_weight * self.firing_reg_high_weight * mx.square(high_excess)
        self._firing_reg_low_terms.append(low_penalty)
        self._firing_reg_high_terms.append(high_penalty)
        self._firing_reg_terms.append(low_penalty + high_penalty)

    def firing_regularization_loss(self) -> mx.array:
        if not self._firing_reg_terms or self.firing_reg_weight <= 0.0:
            return mx.array(0.0, dtype=mx.float32)
        return self.firing_reg_weight * mx.mean(mx.stack(self._firing_reg_terms))

    def firing_regularization_components(self) -> tuple[mx.array, mx.array]:
        if self.firing_reg_weight <= 0.0:
            zero = mx.array(0.0, dtype=mx.float32)
            return zero, zero
        low = (
            self.firing_reg_weight * mx.mean(mx.stack(self._firing_reg_low_terms))
            if self._firing_reg_low_terms
            else mx.array(0.0, dtype=mx.float32)
        )
        high = (
            self.firing_reg_weight * mx.mean(mx.stack(self._firing_reg_high_terms))
            if self._firing_reg_high_terms
            else mx.array(0.0, dtype=mx.float32)
        )
        return low, high

    def _alif_ei_sequence(
        self,
        alif: ALIFNeuron,
        current_seq: mx.array,
        layer_idx: int,
        component: str,
    ) -> tuple[mx.array, mx.array]:
        T = current_seq.shape[0] if current_seq.ndim == 2 else current_seq.shape[1]
        signed_steps = []
        spike_steps = []
        for t in range(T):
            current = current_seq[t] if current_seq.ndim == 2 else current_seq[:, t]
            signed, spike = self._alif_ei_step(alif, current, layer_idx, component)
            signed_steps.append(signed)
            spike_steps.append(spike)
        axis = 0 if current_seq.ndim == 2 else 1
        return mx.stack(signed_steps, axis=axis), mx.stack(spike_steps, axis=axis)

    def get_local_inhibition_stats(self) -> dict[str, float]:
        def _as_float(value) -> float:
            if hasattr(value, "item"):
                mx.eval(value)
                return float(value.item())
            return float(value)

        stats = {
            "att_offset_max": 0.0,
            "ffn_offset_max": 0.0,
            "att_trace_max": 0.0,
            "ffn_trace_max": 0.0,
            "att_inhibition_trace_max": 0.0,
            "ffn_inhibition_trace_max": 0.0,
            "att_fatigue_trace_max": 0.0,
            "ffn_fatigue_trace_max": 0.0,
            "att_exc_rate_max": 0.0,
            "ffn_exc_rate_max": 0.0,
            "att_inh_rate_max": 0.0,
            "ffn_inh_rate_max": 0.0,
        }
        for component, locals_ in (("att", self._local_att), ("ffn", self._local_ffn)):
            offset_key = f"{component}_offset_max"
            trace_key = f"{component}_trace_max"
            inhibition_trace_key = f"{component}_inhibition_trace_max"
            fatigue_trace_key = f"{component}_fatigue_trace_max"
            exc_rate_key = f"{component}_exc_rate_max"
            inh_rate_key = f"{component}_inh_rate_max"
            for local in locals_:
                if local is None:
                    continue
                stats[offset_key] = max(stats[offset_key], _as_float(local.last_offset_max))
                stats[trace_key] = max(stats[trace_key], _as_float(local.last_trace_max))
                stats[inhibition_trace_key] = max(
                    stats[inhibition_trace_key],
                    _as_float(local.last_inhibition_trace_max),
                )
                stats[fatigue_trace_key] = max(
                    stats[fatigue_trace_key],
                    _as_float(local.last_fatigue_trace_max),
                )
                stats[exc_rate_key] = max(stats[exc_rate_key], _as_float(local.last_exc_rate_max))
                stats[inh_rate_key] = max(stats[inh_rate_key], _as_float(local.last_inh_rate_max))
        return stats

    def _forward_block(self, x: mx.array, block_idx: int) -> mx.array:
        """Forward 1 token qua 1 block."""
        block = self.blocks[block_idx]
        state = self._ensure_state()
        i = block_idx

        # LN0 (only block 0)
        if i == 0 and hasattr(block, "ln0"):
            x = block.ln0(x)

        # ─── Time-Mix SA ───
        si = 5 * i  # state index offset
        att_out, new_att_prev, new_aa, new_bb, new_pp = _time_mix_forward(
            block.ln1(x),
            block.att,
            state[si + 1], state[si + 2], state[si + 3], state[si + 4],
        )

        # ALIF + E/I on attention output
        att_out, spike_att = self._alif_ei_step(self._alif_att[i], att_out, i, "att")
        x = x + att_out

        # Update state
        state[si + 1] = new_att_prev
        state[si + 2] = new_aa
        state[si + 3] = new_bb
        state[si + 4] = new_pp

        # Hook: spike tracking
        self._tracker.on_layer_spike(i, "att", self._alif_att[i])

        # ─── Channel-Mix FFN ───
        ffn_out, new_ffn_prev = _channel_mix_forward(
            block.ln2(x),
            block.ffn,
            state[si + 0],
        )

        # ALIF + E/I on FFN output
        ffn_out, spike_ffn = self._alif_ei_step(self._alif_ffn[i], ffn_out, i, "ffn")
        x = x + ffn_out

        state[si + 0] = new_ffn_prev
        self._tracker.on_layer_spike(i, "ffn", self._alif_ffn[i])

        return x

    def _forward_block_sequence(self, x_seq: mx.array, block_idx: int) -> mx.array:
        """Forward sequence qua 1 block (Sequence Mode)."""
        block = self.blocks[block_idx]
        state = self._ensure_state()
        i = block_idx

        # LN0 (only block 0)
        if i == 0 and hasattr(block, "ln0"):
            x_seq = block.ln0(x_seq)

        # ─── Time-Mix SA ───
        si = 5 * i  # state index offset
        att_out, new_att_prev, new_aa, new_bb, new_pp = _time_mix_forward_sequence(
            block.ln1(x_seq),
            block.att,
            state[si + 1], state[si + 2], state[si + 3], state[si + 4],
        )

        # ALIF + E/I on attention output
        att_out, spike_att = self._alif_ei_sequence(self._alif_att[i], att_out, i, "att")
        self._tracker.record_sequence_spikes(i, "att", spike_att)
        x_seq = x_seq + att_out

        # Update state
        state[si + 1] = new_att_prev
        state[si + 2] = new_aa
        state[si + 3] = new_bb
        state[si + 4] = new_pp

        # ─── Channel-Mix FFN ───
        ffn_out, new_ffn_prev = _channel_mix_forward_sequence(
            block.ln2(x_seq),
            block.ffn,
            state[si + 0],
        )

        # ALIF + E/I on FFN output
        ffn_out, spike_ffn = self._alif_ei_sequence(self._alif_ffn[i], ffn_out, i, "ffn")
        self._tracker.record_sequence_spikes(i, "ffn", spike_ffn)
        x_seq = x_seq + ffn_out

        state[si + 0] = new_ffn_prev

        return x_seq

    def forward_token(self, token_id: mx.array) -> mx.array:
        """
        Forward 1 token qua toàn bộ model, với Thalamic Gate.

        Parameters
        ----------
        token_id : mx.array, scalar int
            Token ID.

        Returns
        -------
        logits : mx.array, shape (vocab_size,)
        """
        self._tracker.begin_timestep()
        # Ép kiểu dữ liệu sang bfloat16 ngay sau Embedding để đi vào mạng SNN
        x = self.emb(token_id).astype(mx.bfloat16)

        # Nếu token_id là scalar, emb output là (D,)
        if x.ndim == 2:
            x = x.squeeze(0)

        x_prev = mx.zeros_like(x)

        for pass_i in range(self._gate.max_passes):
            # Forward qua 6 blocks
            for block_idx in range(self.n_layer):
                x = self._forward_block(x, block_idx)

            # Check convergence
            if not self._gate.should_continue(x, x_prev, pass_i):
                self._gate.record_pass_count(pass_i + 1)
                break
            x_prev = x
        else:
            # Dùng hết max_passes
            self._gate.record_pass_count(self._gate.max_passes)

        self._tracker.end_timestep()

        logits = self.head(self.ln_out(x))
        # Logits remain in bfloat16 to save memory; upcast to float32 happens in loss function
        return logits

    def __call__(self, token_ids: mx.array) -> mx.array:
        """
        Forward sequence (for training).

        Parameters
        ----------
        token_ids : mx.array, shape (T,) or (B, T)
            Token ID sequence.

        Returns
        -------
        logits : mx.array, shape (T, vocab_size) or (B, T, vocab_size)
        """
        if token_ids.ndim == 1:
            return self._forward_sequence(token_ids)
        else:
            # Batch: process each sequence independently
            # (RNN mode — no parallelism across batch for now)
            results = []
            for b in range(token_ids.shape[0]):
                self.reset_state()
                results.append(self._forward_sequence(token_ids[b]))
            return mx.stack(results)

    def _forward_sequence(self, token_ids: mx.array) -> mx.array:
        """Sequence mode forward (ignores Thalamic Gate, standard 1-pass execution)."""
        x_seq = self.emb(token_ids).astype(mx.bfloat16)
            
        for block_idx in range(self.n_layer):
            x_seq = self._forward_block_sequence(x_seq, block_idx)
            
        logits = self.head(self.ln_out(x_seq))
        return logits

    def count_params(self) -> int:
        """Đếm tổng trainable parameters."""
        total = 0
        for _, v in nn.utils.tree_flatten(self.parameters()):
            total += v.size
        return total
