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
from spike_llm.nn.predictive_coding import PredictiveCodingController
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


class CausalPCAdapter(nn.Module):
    """Low-rank learned causal residual from upper[t-1] to lower[t] hidden state."""

    def __init__(self, n_layers: int, dim: int, config: dict | None = None) -> None:
        super().__init__()
        cfg = config or {}
        self.enabled = bool(cfg.get("enabled", False)) and n_layers > 1
        self.n_layers = n_layers
        self.dim = dim
        self.rank = max(1, int(cfg.get("rank", 64)))
        self.detach_inputs = bool(cfg.get("detach_inputs", True))
        self.detach_targets = bool(cfg.get("detach_targets", True))
        self.seed_scale = float(cfg.get("seed_scale", 1.0))
        self.norm_scale_min = float(cfg.get("norm_scale_min", 0.05))
        self.norm_scale_max = float(cfg.get("norm_scale_max", 20.0))
        self.residual_mode = bool(cfg.get("residual_mode", True))
        self.delta_scale_max = float(cfg.get("delta_scale_max", 1.0))
        self.summary_loss_weight = float(cfg.get("summary_loss_weight", 0.35))
        self.improvement_loss_weight = float(cfg.get("improvement_loss_weight", 0.20))
        self.improvement_margin = float(cfg.get("improvement_margin", 0.0))
        pair_count = max(0, n_layers - 1) if self.enabled else 0
        self.down = [nn.Linear(dim, self.rank, bias=False) for _ in range(pair_count)]
        self.up = [nn.Linear(self.rank, dim, bias=False) for _ in range(pair_count)]
        init_delta = float(cfg.get("delta_scale_init", 0.10))
        self.delta_scale = mx.full((max(1, pair_count),), init_delta, dtype=mx.float32)

    @staticmethod
    def _rms(x: mx.array) -> mx.array:
        return mx.sqrt(mx.mean(mx.square(x.astype(mx.float32))) + 1e-6)

    def normalize_to(self, x: mx.array, target: mx.array) -> mx.array:
        scale = self._rms(target) / (self._rms(x) + 1e-6)
        scale = mx.clip(scale, self.norm_scale_min, self.norm_scale_max)
        return x.astype(mx.float32) * scale.astype(mx.float32)

    def shifted_upper(self, upper: mx.array) -> tuple[mx.array, float]:
        """Return upper[t-1] aligned to upper[t], with a zero cold first token."""
        if upper.ndim <= 1:
            return mx.zeros_like(upper), 0.0
        if upper.ndim == 2:
            if upper.shape[0] <= 1:
                return mx.zeros_like(upper), 0.0
            first = mx.zeros_like(upper[:1])
            shifted = mx.concatenate([first, upper[:-1]], axis=0)
            return shifted, float(upper.shape[0] - 1) / float(upper.shape[0])
        if upper.ndim == 3:
            if upper.shape[1] <= 1:
                return mx.zeros_like(upper), 0.0
            first = mx.zeros_like(upper[:, :1, :])
            shifted = mx.concatenate([first, upper[:, :-1, :]], axis=1)
            return shifted, float(upper.shape[1] - 1) / float(upper.shape[1])
        return mx.zeros_like(upper), 0.0

    def causal_valid_mask(self, upper: mx.array) -> mx.array:
        """Mask positions backed by a real previous upper token."""
        if upper.ndim <= 1:
            return mx.zeros_like(upper.astype(mx.float32))
        if upper.ndim == 2:
            mask = mx.ones((upper.shape[0], 1), dtype=mx.float32)
            if upper.shape[0] > 0:
                mask = mx.concatenate([mx.zeros((1, 1), dtype=mx.float32), mask[1:]], axis=0)
            return mask
        if upper.ndim == 3:
            mask = mx.ones((upper.shape[0], upper.shape[1], 1), dtype=mx.float32)
            if upper.shape[1] > 0:
                mask = mx.concatenate([mx.zeros((upper.shape[0], 1, 1), dtype=mx.float32), mask[:, 1:, :]], axis=1)
            return mask
        return mx.zeros_like(upper.astype(mx.float32))

    def __call__(
        self,
        layer_idx: int,
        upper_causal: mx.array,
        lower_target: mx.array | None = None,
        raw_seed: mx.array | None = None,
    ) -> mx.array:
        x = upper_causal.astype(mx.float32)
        if self.detach_inputs:
            x = mx.stop_gradient(x)
        delta = self.up[layer_idx](self.down[layer_idx](x)).astype(mx.float32)
        if self.residual_mode:
            if raw_seed is None:
                raw_seed = x
            scale = mx.clip(self.delta_scale[layer_idx].astype(mx.float32), -self.delta_scale_max, self.delta_scale_max)
            mapped = raw_seed.astype(mx.float32) + scale * delta
        else:
            mapped = delta
        if lower_target is not None:
            mapped = self.normalize_to(mapped, lower_target.astype(mx.float32))
        return (self.seed_scale * mapped).astype(upper_causal.dtype)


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
        pc_cfg = config.get("predictive_coding", {}) or {}
        self.pc_adapter = CausalPCAdapter(
            self.n_layer,
            self.n_embd,
            pc_cfg.get("causal_adapter", {}),
        )
        self._pc_adapter = self.pc_adapter
        self._pc_adapter_states: list[mx.array | None] = [None] * self.n_layer
        self._pc_adapter_loss_terms: list[mx.array] = []
        self._pc_adapter_hidden_loss_terms: list[mx.array] = []
        self._pc_adapter_summary_loss_terms: list[mx.array] = []
        self._pc_adapter_improvement_loss_terms: list[mx.array] = []
        self._pc_adapter_learned_errors: list[mx.array] = []
        self._pc_adapter_raw_errors: list[mx.array] = []
        self._pc_adapter_valid: list[mx.array] = []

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
            n_layers=self.n_layer,
            dim=self.n_embd,
            tcd_config=config.get("tcd_map", {}),
        )
        self._pc = PredictiveCodingController(
            n_layers=self.n_layer,
            dim=self.n_embd,
            config=pc_cfg,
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

    def reset_state(self, *, reset_predictive_coding: bool = True) -> None:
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
        self._reset_pc_adapter_forward_terms()
        self._gate.reset_metrics()
        self._tracker.reset_metrics()
        if reset_predictive_coding:
            self._pc.reset_state()
        else:
            self._pc.reset_sequence_state(preserve_controls=True, preserve_slow=True)

    def reset_for_training_chunk(self, *, preserve_predictive_slow: bool = True) -> None:
        """Reset sequence state for a new random chunk while keeping slow PC evidence."""
        self._state = init_rnn_state(self.n_layer, self.n_embd, dtype=self.head.weight.dtype)
        for alif in self._alif_att + self._alif_ffn:
            alif.reset_state()
        for local in self._local_att + self._local_ffn:
            if local is not None:
                local.reset_state()
        self._firing_reg_terms = []
        self._firing_reg_low_terms = []
        self._firing_reg_high_terms = []
        self._reset_pc_adapter_forward_terms()
        self._gate.reset_metrics()
        self._tracker.reset_metrics()
        self._pc.reset_sequence_state(
            preserve_controls=False,
            preserve_slow=preserve_predictive_slow,
        )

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
            if local is not None and local.inhibition_trace is not None:
                all_states.append(local.inhibition_trace)
            if local is not None and local.fatigue_trace is not None:
                all_states.append(local.fatigue_trace)
        all_states.extend(self._pc.tensors())
                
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
            if local is not None and local.inhibition_trace is not None:
                local.inhibition_trace = mx.stop_gradient(local.inhibition_trace)
            if local is not None and local.fatigue_trace is not None:
                local.fatigue_trace = mx.stop_gradient(local.fatigue_trace)
        self._pc.detach_state()

    def get_runtime_state(self, *, include_predictive_coding: bool = True) -> dict:
        """Snapshot short-lived runtime state for speculative inference probes."""
        local_state = []
        for local in self._local_att + self._local_ffn:
            if local is None:
                local_state.append(None)
            else:
                local_state.append(
                    {
                        "trace": local.trace,
                        "inhibition_trace": local.inhibition_trace,
                        "fatigue_trace": local.fatigue_trace,
                        "last_offset_max": local.last_offset_max,
                        "last_offset_mean": local.last_offset_mean,
                        "last_trace_mean": local.last_trace_mean,
                        "last_trace_max": local.last_trace_max,
                        "last_inhibition_trace_max": local.last_inhibition_trace_max,
                        "last_fatigue_trace_max": local.last_fatigue_trace_max,
                        "last_exc_rate_max": local.last_exc_rate_max,
                        "last_inh_rate_max": local.last_inh_rate_max,
                    }
                )
        state = {
            "rnn_state": list(self._state) if self._state is not None else None,
            "alif": [alif.get_state_dict() for alif in self._alif_att + self._alif_ffn],
            "local": local_state,
            "firing_reg_terms": list(self._firing_reg_terms),
            "firing_reg_low_terms": list(self._firing_reg_low_terms),
            "firing_reg_high_terms": list(self._firing_reg_high_terms),
        }
        if include_predictive_coding:
            state["predictive_coding"] = self._pc.runtime_state()
        return state

    def load_runtime_state(self, state: dict, *, include_predictive_coding: bool = True) -> None:
        """Restore short-lived runtime state saved by get_runtime_state()."""
        rnn_state = state.get("rnn_state")
        self._state = list(rnn_state) if rnn_state is not None else None
        for alif, alif_state in zip(self._alif_att + self._alif_ffn, state.get("alif", [])):
            alif.set_state_dict(alif_state)
        for local, local_state in zip(self._local_att + self._local_ffn, state.get("local", [])):
            if local is None or local_state is None:
                continue
            local.trace = local_state.get("trace")
            local.inhibition_trace = local_state.get("inhibition_trace")
            local.fatigue_trace = local_state.get("fatigue_trace")
            local.last_offset_max = local_state.get("last_offset_max", 0.0)
            local.last_offset_mean = local_state.get("last_offset_mean", 0.0)
            local.last_trace_mean = local_state.get("last_trace_mean", 0.0)
            local.last_trace_max = local_state.get("last_trace_max", 0.0)
            local.last_inhibition_trace_max = local_state.get("last_inhibition_trace_max", 0.0)
            local.last_fatigue_trace_max = local_state.get("last_fatigue_trace_max", 0.0)
            local.last_exc_rate_max = local_state.get("last_exc_rate_max", 0.0)
            local.last_inh_rate_max = local_state.get("last_inh_rate_max", 0.0)
        self._firing_reg_terms = list(state.get("firing_reg_terms", []))
        self._firing_reg_low_terms = list(state.get("firing_reg_low_terms", []))
        self._firing_reg_high_terms = list(state.get("firing_reg_high_terms", []))
        if include_predictive_coding and "predictive_coding" in state:
            self._pc.load_runtime_state(state["predictive_coding"])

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
        tcd_bias = self._tracker.threshold_bias(layer_idx, component)
        if tcd_bias is not None:
            threshold_offset = (
                tcd_bias.astype(mx.float32)
                if threshold_offset is None
                else threshold_offset + tcd_bias.astype(threshold_offset.dtype)
            )
        pc_bias = self._pc.threshold_bias(layer_idx, component)
        if pc_bias is not None:
            threshold_offset = (
                pc_bias.astype(mx.float32)
                if threshold_offset is None
                else threshold_offset + pc_bias.astype(threshold_offset.dtype)
            )
        spike = alif(current, threshold_offset=threshold_offset)
        self._record_firing_regularization(spike, layer_idx, component)
        signed = self._ei_mask.signed_with_ceiling(
            spike,
            gain=self._gain_for(component),
            active_ceiling=self._ceiling_for(layer_idx, component),
        )
        tcd_scale = self._tracker.residual_scale(layer_idx, component)
        if tcd_scale is not None:
            signed = signed * tcd_scale.astype(signed.dtype)
        pc_scale = self._pc.residual_scale(layer_idx, component)
        if pc_scale is not None:
            signed = signed * pc_scale.astype(signed.dtype)
        if local is not None:
            signed = local.apply_and_update(signed, spike)
        return signed, spike

    def _apply_pc_hidden_correction(self, layer_idx: int, x: mx.array) -> mx.array:
        correction = self._pc.hidden_correction(layer_idx)
        if correction is None:
            return x
        return x + correction.astype(x.dtype)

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

    def _reset_pc_adapter_forward_terms(self) -> None:
        self._pc_adapter_states = [None] * self.n_layer
        self._pc_adapter_loss_terms = []
        self._pc_adapter_hidden_loss_terms = []
        self._pc_adapter_summary_loss_terms = []
        self._pc_adapter_improvement_loss_terms = []
        self._pc_adapter_learned_errors = []
        self._pc_adapter_raw_errors = []
        self._pc_adapter_valid = []

    @staticmethod
    def _pc_rms(x: mx.array) -> mx.array:
        return mx.sqrt(mx.mean(mx.square(x.astype(mx.float32))) + 1e-6)

    @staticmethod
    def _masked_pc_rms(x: mx.array, mask: mx.array) -> mx.array:
        x32 = x.astype(mx.float32)
        m = mask.astype(mx.float32)
        return mx.sqrt(mx.sum(mx.square(x32) * m) / (mx.sum(m) * x32.shape[-1] + 1e-6) + 1e-6)

    def _prepare_pc_adapter_predictions(self) -> None:
        """Build learned causal seeds and adapter loss terms for the just-run forward."""
        if not self._pc_adapter.enabled:
            return
        states = self._pc_adapter_states
        if any(state is None for state in states):
            return
        for layer_idx in range(self.n_layer - 1):
            lower = states[layer_idx]
            upper = states[layer_idx + 1]
            if lower is None or upper is None or lower.shape != upper.shape:
                continue
            upper_causal, valid_fraction = self._pc_adapter.shifted_upper(upper)
            if valid_fraction <= 0.0:
                continue
            lower_target = mx.stop_gradient(lower) if self._pc_adapter.detach_targets else lower
            lower_f32 = lower_target.astype(mx.float32)
            raw_seed = self._pc_adapter.normalize_to(upper_causal.astype(mx.float32), lower_f32)
            mapped = self._pc_adapter(layer_idx, upper_causal, lower_target=lower_target, raw_seed=raw_seed)
            mapped_f32 = mapped.astype(mx.float32)
            valid_mask = self._pc_adapter.causal_valid_mask(upper)
            cur_rms = self._masked_pc_rms(lower_f32, valid_mask)
            learned_err = self._masked_pc_rms(lower_f32 - mapped_f32, valid_mask) / (cur_rms + 1e-6)
            raw_err = self._masked_pc_rms(lower_f32 - raw_seed.astype(mx.float32), valid_mask) / (cur_rms + 1e-6)
            hidden_loss = (
                mx.sum(mx.square(lower_f32 - mapped_f32) * valid_mask)
                / (mx.sum(valid_mask) * lower_f32.shape[-1] + 1e-6)
                / (mx.sum(mx.square(lower_f32) * valid_mask) / (mx.sum(valid_mask) * lower_f32.shape[-1] + 1e-6) + 1e-6)
            )
            lower_summary = self._pc.summarize_layer_state(lower_f32)
            mapped_summary = self._pc.summarize_layer_state(mapped_f32)
            summary_rms = self._pc_rms(lower_summary)
            summary_loss = mx.mean(mx.square(lower_summary - mapped_summary)) / (mx.square(summary_rms) + 1e-6)
            improvement_loss = mx.maximum(
                learned_err - raw_err + self._pc_adapter.improvement_margin,
                mx.array(0.0, dtype=mx.float32),
            )
            loss = (
                hidden_loss
                + self._pc_adapter.summary_loss_weight * summary_loss
                + self._pc_adapter.improvement_loss_weight * improvement_loss
            )
            sampled_valid = self._pc_adapter_sampled_valid_fraction(upper, valid_fraction)
            self._pc.set_causal_topdown_seed(
                layer_idx,
                self._pc.summarize_layer_state(mapped),
                valid_fraction=sampled_valid,
                source="learned_causal_topdown",
            )
            self._pc_adapter_loss_terms.append(loss.astype(mx.float32))
            self._pc_adapter_hidden_loss_terms.append(hidden_loss.astype(mx.float32))
            self._pc_adapter_summary_loss_terms.append(summary_loss.astype(mx.float32))
            self._pc_adapter_improvement_loss_terms.append(improvement_loss.astype(mx.float32))
            self._pc_adapter_learned_errors.append(mx.stop_gradient(learned_err.astype(mx.float32)))
            self._pc_adapter_raw_errors.append(mx.stop_gradient(raw_err.astype(mx.float32)))
            self._pc_adapter_valid.append(mx.array(sampled_valid, dtype=mx.float32))

    def _pc_adapter_sampled_valid_fraction(self, upper: mx.array, full_valid: float) -> float:
        if upper.ndim != 2 or upper.shape[0] <= 1:
            return float(full_valid)
        sample_count = min(max(1, self._pc.config.sequence_samples), upper.shape[0])
        if sample_count <= 1:
            return 1.0
        if sample_count == 2:
            indices = [0, upper.shape[0] - 1]
        else:
            denom = max(1, sample_count - 1)
            indices = [round(i * (upper.shape[0] - 1) / denom) for i in range(sample_count)]
        valid = sum(1 for idx in indices if idx > 0)
        return float(valid) / float(sample_count)

    def predictive_coding_adapter_loss(self) -> mx.array:
        if not self._pc_adapter_loss_terms:
            return mx.array(0.0, dtype=mx.float32)
        return mx.mean(mx.stack(self._pc_adapter_loss_terms))

    def get_predictive_coding_adapter_stats(self) -> dict[str, float]:
        def _mean(xs: list[mx.array]) -> float:
            if not xs:
                return 0.0
            vals = []
            for x in xs:
                mx.eval(x)
                vals.append(float(x.item()))
            return sum(vals) / max(1, len(vals))

        learned = _mean(self._pc_adapter_learned_errors)
        raw = _mean(self._pc_adapter_raw_errors)
        improvement = (raw - learned) / max(abs(raw), 1e-6) if raw > 0.0 else 0.0
        return {
            "enabled": float(bool(self._pc_adapter.enabled)),
            "rank": float(self._pc_adapter.rank),
            "loss": _mean(self._pc_adapter_loss_terms),
            "hidden_loss": _mean(self._pc_adapter_hidden_loss_terms),
            "summary_loss": _mean(self._pc_adapter_summary_loss_terms),
            "improvement_loss": _mean(self._pc_adapter_improvement_loss_terms),
            "learned_error": learned,
            "raw_error": raw,
            "improvement": improvement,
            "beats_raw": 1.0 if learned <= raw and raw > 0.0 else 0.0,
            "valid_fraction": _mean(self._pc_adapter_valid),
        }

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
            "att_offset_mean": 0.0,
            "ffn_offset_mean": 0.0,
            "att_trace_max": 0.0,
            "ffn_trace_max": 0.0,
            "att_trace_mean": 0.0,
            "ffn_trace_mean": 0.0,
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
            offset_mean_key = f"{component}_offset_mean"
            trace_key = f"{component}_trace_max"
            trace_mean_key = f"{component}_trace_mean"
            inhibition_trace_key = f"{component}_inhibition_trace_max"
            fatigue_trace_key = f"{component}_fatigue_trace_max"
            exc_rate_key = f"{component}_exc_rate_max"
            inh_rate_key = f"{component}_inh_rate_max"
            for local in locals_:
                if local is None:
                    continue
                stats[offset_key] = max(stats[offset_key], _as_float(local.last_offset_max))
                stats[offset_mean_key] = max(stats[offset_mean_key], _as_float(local.last_offset_mean))
                stats[trace_key] = max(stats[trace_key], _as_float(local.last_trace_max))
                stats[trace_mean_key] = max(stats[trace_mean_key], _as_float(local.last_trace_mean))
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

    def get_tcd_stats(self) -> dict[str, float]:
        """Return dynamic TCD map diagnostics."""
        return self._tracker.get_tcd_stats()

    def get_predictive_coding_stats(self) -> dict[str, float | str]:
        """Return predictive-coding diagnostics."""
        return self._pc.stats()

    def get_predictive_coding_runtime_state(self) -> dict:
        """Snapshot short-lived PC state for eval restore."""
        return self._pc.runtime_state()

    def load_predictive_coding_runtime_state(self, state: dict) -> None:
        """Restore short-lived PC state after eval."""
        self._pc.load_runtime_state(state)

    def set_predictive_hidden_correction(
        self,
        *,
        enabled: bool | None = None,
        gain: float | None = None,
        cap: float | None = None,
    ) -> None:
        """Adjust PC hidden-correction runtime knobs."""
        self._pc.set_hidden_correction_runtime(enabled=enabled, gain=gain, cap=cap)

    def set_predictive_bootstrap_control(
        self,
        *,
        enabled: bool | None = None,
        strength: float | None = None,
        error_ceiling: float | None = None,
    ) -> None:
        """Adjust tiny learned-causal bootstrap control trials at runtime."""
        self._pc.set_bootstrap_control_runtime(
            enabled=enabled,
            strength=strength,
            error_ceiling=error_ceiling,
        )

    def set_predictive_tcd_mix(self, mix: float) -> None:
        """Adjust how strongly TCD hints participate in PC prediction."""
        self._pc.set_tcd_prediction_mix(mix)

    def set_predictive_coding_mode(self, mode: str, warmup_steps: int | None = None) -> None:
        """Switch PC mode for generation/smoke tests without touching weights."""
        self._pc.set_mode(mode, warmup_steps=warmup_steps)

    def get_predictive_coding_warmup_steps(self) -> int:
        """Return current PC control warmup."""
        return int(self._pc.config.warmup_steps)

    def observe_predictive_token_feedback(
        self,
        *,
        repeat_score: float = 0.0,
        artifact_score: float = 0.0,
        entropy: float | None = None,
        margin: float | None = None,
    ) -> None:
        """Feed output-level attractor pressure into the PC controller."""
        self._pc.observe_token_feedback(
            repeat_score=repeat_score,
            artifact_score=artifact_score,
            entropy=entropy,
            margin=margin,
        )

    def apply_outcome_credit(
        self,
        valence: float,
        component_valence: dict[tuple[int, str], float] | None = None,
        *,
        target_valence: float | None = None,
        free_valence: float | None = None,
        artifact_valence: float | None = None,
        generic_valence: float | None = None,
        allow_positive: bool = True,
    ) -> dict[str, float]:
        """Apply output outcome credit to the latest TCD eligibility edges."""
        return self._tracker.apply_outcome_credit(
            valence,
            component_valence=component_valence,
            target_valence=target_valence,
            free_valence=free_valence,
            artifact_valence=artifact_valence,
            generic_valence=generic_valence,
            allow_positive=allow_positive,
        )

    def get_component_eligibility_count(
        self,
        component_valence: dict[tuple[int, str], float] | None,
    ) -> int:
        """Return current TCD component eligibility matches for PC credit audit."""
        return self._tracker.component_eligibility_count(component_valence)

    def get_predictive_coding_layer_errors(self) -> list[float]:
        """Return PC prediction errors per layer for component-local credit."""
        return self._pc.layer_errors()

    def get_predictive_coding_valid_fraction(self) -> float:
        """Return the fraction of PC predictions backed by real temporal context."""
        return self._pc.valid_prediction_fraction()

    def get_predictive_coding_layer_progress(self) -> list[float]:
        """Return capped relative PC error improvement per layer."""
        return self._pc.layer_progress()

    def get_predictive_coding_layer_sources(self) -> list[str]:
        """Return selected PC prediction source per layer for credit routing."""
        return self._pc.layer_selected_sources()

    def get_predictive_coding_confidence(self) -> float:
        """Return mean verified PC prediction confidence from the latest forward."""
        return float(self._pc.stats().get("confidence_mean", 0.0))

    def get_predictive_coding_selected_error(self) -> float:
        """Return mean selected PC prediction error from the latest forward."""
        return float(self._pc.stats().get("error_mean", 0.0))

    def get_predictive_coding_applied_control(self) -> float:
        """Return mean non-neutral PC control applied at the latest forward start."""
        return float(self._pc.stats().get("applied_control_mean", 0.0))

    def get_tcd_state(self) -> dict:
        """Return serializable TCD state for sidecar checkpoints."""
        return self._tracker.get_tcd_state()

    def load_tcd_state(self, state: dict) -> bool:
        """Restore TCD state from a sidecar checkpoint."""
        return self._tracker.load_tcd_state(state)

    def _load_pc_prediction_hints(self) -> None:
        """Feed TCD association/assembly hints into the next PC prediction."""
        for layer_idx in range(self.n_layer):
            self._pc.set_prediction_hint(layer_idx, self._tracker.prediction_hint(layer_idx))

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
        x = self._apply_pc_hidden_correction(i, x)
        self._pc.record_layer_state(i, x)
        self._pc_adapter_states[i] = x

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
        x_seq = self._apply_pc_hidden_correction(i, x_seq)
        self._pc.record_layer_state(i, x_seq)
        self._pc_adapter_states[i] = x_seq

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
        self._load_pc_prediction_hints()
        self._reset_pc_adapter_forward_terms()
        self._pc.begin_forward()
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

        self._prepare_pc_adapter_predictions()
        self._pc.end_forward()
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
        self._load_pc_prediction_hints()
        self._reset_pc_adapter_forward_terms()
        self._pc.begin_forward()
        x_seq = self.emb(token_ids).astype(mx.bfloat16)
            
        for block_idx in range(self.n_layer):
            x_seq = self._forward_block_sequence(x_seq, block_idx)
            
        self._prepare_pc_adapter_predictions()
        self._pc.end_forward()
        logits = self.head(self.ln_out(x_seq))
        return logits

    def count_params(self) -> int:
        """Đếm tổng trainable parameters."""
        total = 0
        for _, v in nn.utils.tree_flatten(self.parameters()):
            total += v.size
        return total
