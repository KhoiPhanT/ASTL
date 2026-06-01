"""Lightweight predictive-coding control for ASTL.

This module intentionally avoids dense D x D feedback weights.  It keeps a
short-lived top-down/temporal state map and emits small scalar controls that
are broadcast over each ASTL component.
"""

from __future__ import annotations

from dataclasses import dataclass

import mlx.core as mx


def _dtype_from_name(name: str, default):
    name = str(name).lower()
    if name in {"bf16", "bfloat16"}:
        return mx.bfloat16
    if name in {"fp16", "float16"}:
        return mx.float16
    if name in {"fp32", "float32"}:
        return mx.float32
    return default


@dataclass
class PredictiveCodingConfig:
    enabled: bool = False
    mode: str = "control"
    warmup_steps: int = 100
    state_dtype: object = mx.bfloat16
    control_dtype: object = mx.bfloat16
    error_dtype: object = mx.float32
    ema_decay: float = 0.90
    temporal_mix: float = 0.65
    topdown_mix: float = 0.35
    tcd_prediction_mix: float = 0.0
    hint_audit_mix: float = 0.0
    error_low: float = 0.20
    error_good: float = 0.45
    error_high: float = 0.85
    control_gain: float = 0.06
    threshold_relief_cap: float = 0.025
    threshold_bias_cap: float = 0.035
    residual_boost_cap: float = 0.030
    residual_damp_cap: float = 0.080
    loop_guard_damp_cap: float = 0.040
    min_scale: float = 0.92
    max_scale: float = 1.04
    layer_weights: tuple[float, ...] = ()
    component_gain_att: float = 1.00
    component_gain_ffn: float = 0.65
    vector_control: bool = False
    vector_error_center: float = 0.85
    vector_threshold_bias_cap: float = 0.060
    vector_threshold_relief_cap: float = 0.025
    vector_residual_damp_cap: float = 0.100
    vector_residual_boost_cap: float = 0.035
    vector_smooth: float = 0.80
    token_feedback_gain_att: float = 0.045
    token_feedback_gain_ffn: float = 0.020
    token_feedback_decay: float = 0.88
    token_feedback_cap: float = 0.070
    sequence_samples: int = 1
    progress_cap: float = 0.25
    control_confidence_floor: float = 0.25
    control_error_ceiling: float = 0.95
    control_strength_multiplier: float = 1.0
    verified_low_error_boost_enabled: bool = False
    low_error_loop_damp_enabled: bool = True
    verified_confidence_floor: float = 0.55
    verified_error_ceiling: float = 0.20
    verified_valid_floor: float = 0.75
    hidden_correction_enabled: bool = False
    hidden_correction_gain: float = 0.0
    hidden_correction_cap: float = 0.0
    hidden_correction_smooth: float = 0.0
    hidden_correction_verified_only: bool = True
    bootstrap_control_enabled: bool = False
    bootstrap_control_strength: float = 0.0
    bootstrap_error_ceiling: float = 2.0

    @classmethod
    def from_dict(cls, cfg: dict | None, n_layers: int) -> "PredictiveCodingConfig":
        cfg = cfg or {}
        layer_weights = tuple(float(x) for x in cfg.get("layer_weights", ()))
        if not layer_weights:
            layer_weights = tuple([1.0] * max(0, n_layers - 1) + [0.0])
        if len(layer_weights) != n_layers:
            raise ValueError("predictive_coding.layer_weights length must match n_layer")
        return cls(
            enabled=bool(cfg.get("enabled", False)),
            mode=str(cfg.get("mode", "control")),
            warmup_steps=int(cfg.get("warmup_steps", 100)),
            state_dtype=_dtype_from_name(cfg.get("state_dtype", "bfloat16"), mx.bfloat16),
            control_dtype=_dtype_from_name(cfg.get("control_dtype", "bfloat16"), mx.bfloat16),
            error_dtype=_dtype_from_name(cfg.get("error_dtype", "float32"), mx.float32),
            ema_decay=float(cfg.get("ema_decay", 0.90)),
            temporal_mix=float(cfg.get("temporal_mix", 0.65)),
            topdown_mix=float(cfg.get("topdown_mix", 0.35)),
            tcd_prediction_mix=float(cfg.get("tcd_prediction_mix", 0.0)),
            hint_audit_mix=float(cfg.get("hint_audit_mix", cfg.get("tcd_prediction_mix", 0.0))),
            error_low=float(cfg.get("error_low", 0.20)),
            error_good=float(cfg.get("error_good", 0.45)),
            error_high=float(cfg.get("error_high", 0.85)),
            control_gain=float(cfg.get("control_gain", 0.06)),
            threshold_relief_cap=float(cfg.get("threshold_relief_cap", 0.025)),
            threshold_bias_cap=float(cfg.get("threshold_bias_cap", 0.035)),
            residual_boost_cap=float(cfg.get("residual_boost_cap", 0.030)),
            residual_damp_cap=float(cfg.get("residual_damp_cap", 0.080)),
            loop_guard_damp_cap=float(cfg.get("loop_guard_damp_cap", 0.040)),
            min_scale=float(cfg.get("min_scale", 0.92)),
            max_scale=float(cfg.get("max_scale", 1.04)),
            layer_weights=layer_weights,
            component_gain_att=float(cfg.get("component_gain_att", 1.00)),
            component_gain_ffn=float(cfg.get("component_gain_ffn", 0.65)),
            vector_control=bool(cfg.get("vector_control", False)),
            vector_error_center=float(cfg.get("vector_error_center", 0.85)),
            vector_threshold_bias_cap=float(cfg.get("vector_threshold_bias_cap", 0.060)),
            vector_threshold_relief_cap=float(cfg.get("vector_threshold_relief_cap", 0.025)),
            vector_residual_damp_cap=float(cfg.get("vector_residual_damp_cap", 0.100)),
            vector_residual_boost_cap=float(cfg.get("vector_residual_boost_cap", 0.035)),
            vector_smooth=float(cfg.get("vector_smooth", 0.80)),
            token_feedback_gain_att=float(cfg.get("token_feedback_gain_att", 0.045)),
            token_feedback_gain_ffn=float(cfg.get("token_feedback_gain_ffn", 0.020)),
            token_feedback_decay=float(cfg.get("token_feedback_decay", 0.88)),
            token_feedback_cap=float(cfg.get("token_feedback_cap", 0.070)),
            sequence_samples=max(1, int(cfg.get("sequence_samples", 1))),
            progress_cap=float(cfg.get("progress_cap", 0.25)),
            control_confidence_floor=float(cfg.get("control_confidence_floor", 0.25)),
            control_error_ceiling=float(cfg.get("control_error_ceiling", 0.95)),
            control_strength_multiplier=float(cfg.get("control_strength_multiplier", 1.0)),
            verified_low_error_boost_enabled=bool(cfg.get("verified_low_error_boost_enabled", False)),
            low_error_loop_damp_enabled=bool(cfg.get("low_error_loop_damp_enabled", True)),
            verified_confidence_floor=float(cfg.get("verified_confidence_floor", 0.55)),
            verified_error_ceiling=float(cfg.get("verified_error_ceiling", 0.20)),
            verified_valid_floor=float(cfg.get("verified_valid_floor", 0.75)),
            hidden_correction_enabled=bool(cfg.get("hidden_correction_enabled", False)),
            hidden_correction_gain=float(cfg.get("hidden_correction_gain", 0.0)),
            hidden_correction_cap=float(cfg.get("hidden_correction_cap", 0.0)),
            hidden_correction_smooth=float(cfg.get("hidden_correction_smooth", 0.0)),
            hidden_correction_verified_only=bool(cfg.get("hidden_correction_verified_only", True)),
            bootstrap_control_enabled=bool(cfg.get("bootstrap_control_enabled", False)),
            bootstrap_control_strength=float(cfg.get("bootstrap_control_strength", 0.0)),
            bootstrap_error_ceiling=float(cfg.get("bootstrap_error_ceiling", 2.0)),
        )


class PredictiveCodingController:
    """Short-lived top-down prediction/error controller."""

    def __init__(self, n_layers: int, dim: int, config: dict | PredictiveCodingConfig | None) -> None:
        self.n_layers = n_layers
        self.dim = dim
        self.config = (
            config
            if isinstance(config, PredictiveCodingConfig)
            else PredictiveCodingConfig.from_dict(config, n_layers)
        )
        self.enabled = self.config.enabled and self.config.mode != "off"
        self.mode = self.config.mode if self.enabled else "off"
        self._captured: list[mx.array | None] = [None] * n_layers
        self._prediction_hints: list[mx.array | None] = [None] * n_layers
        self._external_topdown_seeds: list[mx.array | None] = [None] * n_layers
        self._external_topdown_valid = [mx.array(0.0, dtype=mx.float32) for _ in range(n_layers)]
        self._external_topdown_sources = ["none"] * n_layers
        self._prev_states: list[mx.array | None] = [None] * n_layers
        self._ema_errors: list[mx.array | None] = [None] * n_layers
        self._threshold_bias_att = [mx.array(0.0, dtype=self.config.control_dtype) for _ in range(n_layers)]
        self._threshold_bias_ffn = [mx.array(0.0, dtype=self.config.control_dtype) for _ in range(n_layers)]
        self._residual_scale_att = [mx.array(1.0, dtype=self.config.control_dtype) for _ in range(n_layers)]
        self._residual_scale_ffn = [mx.array(1.0, dtype=self.config.control_dtype) for _ in range(n_layers)]
        self._hidden_corrections = [mx.zeros((dim,), dtype=self.config.control_dtype) for _ in range(n_layers)]
        self._last_hidden_correction_rms = [mx.array(0.0, dtype=mx.float32) for _ in range(n_layers)]
        self._last_errors = [mx.array(0.0, dtype=mx.float32) for _ in range(n_layers)]
        self._last_loop_guard = [mx.array(0.0, dtype=mx.float32) for _ in range(n_layers)]
        self._token_feedback = [mx.array(0.0, dtype=mx.float32) for _ in range(n_layers)]
        self._last_valid_fractions = [mx.array(0.0, dtype=mx.float32) for _ in range(n_layers)]
        self._last_cold_starts = [mx.array(1.0, dtype=mx.float32) for _ in range(n_layers)]
        self._last_error_deltas = [mx.array(0.0, dtype=mx.float32) for _ in range(n_layers)]
        self._last_relative_progress = [mx.array(0.0, dtype=mx.float32) for _ in range(n_layers)]
        self._last_baseline_errors = [mx.array(0.0, dtype=mx.float32) for _ in range(n_layers)]
        self._last_temporal_errors = [mx.array(0.0, dtype=mx.float32) for _ in range(n_layers)]
        self._last_topdown_errors = [mx.array(0.0, dtype=mx.float32) for _ in range(n_layers)]
        self._last_raw_topdown_errors = [mx.array(0.0, dtype=mx.float32) for _ in range(n_layers)]
        self._last_samepass_topdown_errors = [mx.array(0.0, dtype=mx.float32) for _ in range(n_layers)]
        self._last_samepass_leak_deltas = [mx.array(0.0, dtype=mx.float32) for _ in range(n_layers)]
        self._last_mixed_errors = [mx.array(0.0, dtype=mx.float32) for _ in range(n_layers)]
        self._last_hint_errors = [mx.array(0.0, dtype=mx.float32) for _ in range(n_layers)]
        self._last_hint_deltas = [mx.array(0.0, dtype=mx.float32) for _ in range(n_layers)]
        self._last_hint_independent_errors = [mx.array(0.0, dtype=mx.float32) for _ in range(n_layers)]
        self._last_hint_independent_deltas = [mx.array(0.0, dtype=mx.float32) for _ in range(n_layers)]
        self._last_confidences = [mx.array(0.0, dtype=mx.float32) for _ in range(n_layers)]
        self._last_selected_source_ids = [mx.array(0.0, dtype=mx.float32) for _ in range(n_layers)]
        self._last_control_gates = [mx.array(0.0, dtype=mx.float32) for _ in range(n_layers)]
        self._last_control_strengths = [mx.array(0.0, dtype=mx.float32) for _ in range(n_layers)]
        self._last_verified_controls = [mx.array(0.0, dtype=mx.float32) for _ in range(n_layers)]
        self._last_applied_control_activity = [mx.array(0.0, dtype=mx.float32) for _ in range(n_layers)]
        self._last_applied_hidden_rms = [mx.array(0.0, dtype=mx.float32) for _ in range(n_layers)]
        self._last_selected_sources = ["cold"] * n_layers
        self._last_selected_source_summary = "cold"
        self._last_temporal_source = "cold_zero"
        self._updates = 0

    def set_mode(self, mode: str, warmup_steps: int | None = None) -> None:
        mode = str(mode)
        if mode not in {"off", "observe", "control"}:
            raise ValueError("predictive coding mode must be off, observe, or control")
        self.mode = mode
        self.enabled = mode != "off" and self.config.enabled
        if warmup_steps is not None:
            self.config.warmup_steps = int(warmup_steps)
        if mode != "control":
            self._set_neutral_controls()

    def reset_state(self) -> None:
        self._captured = [None] * self.n_layers
        self._clear_external_topdown()
        self._prev_states = [None] * self.n_layers
        self._ema_errors = [None] * self.n_layers
        self._last_errors = [mx.array(0.0, dtype=mx.float32) for _ in range(self.n_layers)]
        self._last_loop_guard = [mx.array(0.0, dtype=mx.float32) for _ in range(self.n_layers)]
        self._token_feedback = [mx.array(0.0, dtype=mx.float32) for _ in range(self.n_layers)]
        self._last_applied_control_activity = [mx.array(0.0, dtype=mx.float32) for _ in range(self.n_layers)]
        self._last_applied_hidden_rms = [mx.array(0.0, dtype=mx.float32) for _ in range(self.n_layers)]
        self._last_valid_fractions = [mx.array(0.0, dtype=mx.float32) for _ in range(self.n_layers)]
        self._last_cold_starts = [mx.array(1.0, dtype=mx.float32) for _ in range(self.n_layers)]
        self._last_error_deltas = [mx.array(0.0, dtype=mx.float32) for _ in range(self.n_layers)]
        self._last_relative_progress = [mx.array(0.0, dtype=mx.float32) for _ in range(self.n_layers)]
        self._hidden_corrections = [mx.zeros((self.dim,), dtype=self.config.control_dtype) for _ in range(self.n_layers)]
        self._last_hidden_correction_rms = [mx.array(0.0, dtype=mx.float32) for _ in range(self.n_layers)]
        self._reset_prediction_evidence()
        self._last_temporal_source = "cold_zero"
        self._updates = 0
        self._set_neutral_controls()

    def reset_sequence_state(
        self,
        *,
        preserve_controls: bool = False,
        preserve_slow: bool = False,
    ) -> None:
        """Reset per-sequence vectors while optionally keeping slow PC evidence.

        ``preserve_slow`` keeps cross-chunk EMA/progress memory so PC progress can be
        measured on shuffled training chunks. ``preserve_controls`` keeps same-chunk
        control signals for causal settled passes.
        """
        self._captured = [None] * self.n_layers
        self._clear_external_topdown()
        self._prev_states = [None] * self.n_layers
        self._last_errors = [mx.array(0.0, dtype=mx.float32) for _ in range(self.n_layers)]
        self._last_loop_guard = [mx.array(0.0, dtype=mx.float32) for _ in range(self.n_layers)]
        self._last_applied_control_activity = [mx.array(0.0, dtype=mx.float32) for _ in range(self.n_layers)]
        self._last_applied_hidden_rms = [mx.array(0.0, dtype=mx.float32) for _ in range(self.n_layers)]
        self._last_valid_fractions = [mx.array(0.0, dtype=mx.float32) for _ in range(self.n_layers)]
        self._last_cold_starts = [mx.array(1.0, dtype=mx.float32) for _ in range(self.n_layers)]
        self._last_error_deltas = [mx.array(0.0, dtype=mx.float32) for _ in range(self.n_layers)]
        self._last_relative_progress = [mx.array(0.0, dtype=mx.float32) for _ in range(self.n_layers)]
        self._reset_prediction_evidence()
        self._last_temporal_source = "cold_zero"
        if not preserve_slow:
            self._ema_errors = [None] * self.n_layers
            self._token_feedback = [mx.array(0.0, dtype=mx.float32) for _ in range(self.n_layers)]
        if not preserve_controls:
            self._hidden_corrections = [mx.zeros((self.dim,), dtype=self.config.control_dtype) for _ in range(self.n_layers)]
            self._last_hidden_correction_rms = [mx.array(0.0, dtype=mx.float32) for _ in range(self.n_layers)]
            self._updates = 0
            self._set_neutral_controls()

    def detach_state(self) -> None:
        self._prev_states = [mx.stop_gradient(s) if s is not None else None for s in self._prev_states]
        self._ema_errors = [mx.stop_gradient(e) if e is not None else None for e in self._ema_errors]
        self._last_errors = [mx.stop_gradient(e) for e in self._last_errors]
        self._last_loop_guard = [mx.stop_gradient(g) for g in self._last_loop_guard]
        self._token_feedback = [mx.stop_gradient(g) for g in self._token_feedback]
        self._last_valid_fractions = [mx.stop_gradient(v) for v in self._last_valid_fractions]
        self._last_cold_starts = [mx.stop_gradient(c) for c in self._last_cold_starts]
        self._last_error_deltas = [mx.stop_gradient(d) for d in self._last_error_deltas]
        self._last_relative_progress = [mx.stop_gradient(p) for p in self._last_relative_progress]
        self._hidden_corrections = [mx.stop_gradient(c) for c in self._hidden_corrections]
        self._last_hidden_correction_rms = [mx.stop_gradient(c) for c in self._last_hidden_correction_rms]
        self._last_baseline_errors = [mx.stop_gradient(e) for e in self._last_baseline_errors]
        self._last_temporal_errors = [mx.stop_gradient(e) for e in self._last_temporal_errors]
        self._last_topdown_errors = [mx.stop_gradient(e) for e in self._last_topdown_errors]
        self._last_raw_topdown_errors = [mx.stop_gradient(e) for e in self._last_raw_topdown_errors]
        self._last_samepass_topdown_errors = [mx.stop_gradient(e) for e in self._last_samepass_topdown_errors]
        self._last_samepass_leak_deltas = [mx.stop_gradient(e) for e in self._last_samepass_leak_deltas]
        self._last_mixed_errors = [mx.stop_gradient(e) for e in self._last_mixed_errors]
        self._last_hint_errors = [mx.stop_gradient(e) for e in self._last_hint_errors]
        self._last_hint_deltas = [mx.stop_gradient(e) for e in self._last_hint_deltas]
        self._last_hint_independent_errors = [mx.stop_gradient(e) for e in self._last_hint_independent_errors]
        self._last_hint_independent_deltas = [mx.stop_gradient(e) for e in self._last_hint_independent_deltas]
        self._last_confidences = [mx.stop_gradient(c) for c in self._last_confidences]
        self._last_selected_source_ids = [mx.stop_gradient(s) for s in self._last_selected_source_ids]
        self._last_control_gates = [mx.stop_gradient(g) for g in self._last_control_gates]
        self._last_control_strengths = [mx.stop_gradient(s) for s in self._last_control_strengths]
        self._last_verified_controls = [mx.stop_gradient(v) for v in self._last_verified_controls]
        self._last_applied_control_activity = [mx.stop_gradient(v) for v in self._last_applied_control_activity]
        self._last_applied_hidden_rms = [mx.stop_gradient(v) for v in self._last_applied_hidden_rms]
        self._set_controls(
            [mx.stop_gradient(x) for x in self._threshold_bias_att],
            [mx.stop_gradient(x) for x in self._threshold_bias_ffn],
            [mx.stop_gradient(x) for x in self._residual_scale_att],
            [mx.stop_gradient(x) for x in self._residual_scale_ffn],
        )

    def runtime_state(self) -> dict:
        """Snapshot short-lived PC state so eval can run without training-state drift."""
        return {
            "captured": list(self._captured),
            "prev_states": list(self._prev_states),
            "ema_errors": list(self._ema_errors),
            "threshold_bias_att": list(self._threshold_bias_att),
            "threshold_bias_ffn": list(self._threshold_bias_ffn),
            "residual_scale_att": list(self._residual_scale_att),
            "residual_scale_ffn": list(self._residual_scale_ffn),
            "hidden_corrections": list(self._hidden_corrections),
            "last_hidden_correction_rms": list(self._last_hidden_correction_rms),
            "last_errors": list(self._last_errors),
            "last_loop_guard": list(self._last_loop_guard),
            "token_feedback": list(self._token_feedback),
            "last_valid_fractions": list(self._last_valid_fractions),
            "last_cold_starts": list(self._last_cold_starts),
            "last_error_deltas": list(self._last_error_deltas),
            "last_relative_progress": list(self._last_relative_progress),
            "last_baseline_errors": list(self._last_baseline_errors),
            "last_temporal_errors": list(self._last_temporal_errors),
            "last_topdown_errors": list(self._last_topdown_errors),
            "last_raw_topdown_errors": list(self._last_raw_topdown_errors),
            "last_samepass_topdown_errors": list(self._last_samepass_topdown_errors),
            "last_samepass_leak_deltas": list(self._last_samepass_leak_deltas),
            "last_mixed_errors": list(self._last_mixed_errors),
            "last_hint_errors": list(self._last_hint_errors),
            "last_hint_deltas": list(self._last_hint_deltas),
            "last_hint_independent_errors": list(self._last_hint_independent_errors),
            "last_hint_independent_deltas": list(self._last_hint_independent_deltas),
            "last_confidences": list(self._last_confidences),
            "last_selected_source_ids": list(self._last_selected_source_ids),
            "last_control_gates": list(self._last_control_gates),
            "last_control_strengths": list(self._last_control_strengths),
            "last_verified_controls": list(self._last_verified_controls),
            "last_applied_control_activity": list(self._last_applied_control_activity),
            "last_applied_hidden_rms": list(self._last_applied_hidden_rms),
            "last_selected_sources": list(self._last_selected_sources),
            "last_selected_source_summary": self._last_selected_source_summary,
            "last_temporal_source": self._last_temporal_source,
            "updates": int(self._updates),
            "mode": self.mode,
            "enabled": bool(self.enabled),
            "bootstrap_control_enabled": bool(self.config.bootstrap_control_enabled),
            "bootstrap_control_strength": float(self.config.bootstrap_control_strength),
            "bootstrap_error_ceiling": float(self.config.bootstrap_error_ceiling),
        }

    def load_runtime_state(self, state: dict) -> None:
        self._captured = list(state.get("captured", [None] * self.n_layers))
        self._prev_states = list(state.get("prev_states", [None] * self.n_layers))
        self._ema_errors = list(state.get("ema_errors", [None] * self.n_layers))
        self._threshold_bias_att = list(state.get("threshold_bias_att", self._threshold_bias_att))
        self._threshold_bias_ffn = list(state.get("threshold_bias_ffn", self._threshold_bias_ffn))
        self._residual_scale_att = list(state.get("residual_scale_att", self._residual_scale_att))
        self._residual_scale_ffn = list(state.get("residual_scale_ffn", self._residual_scale_ffn))
        self._hidden_corrections = list(state.get("hidden_corrections", self._hidden_corrections))
        self._last_hidden_correction_rms = list(state.get("last_hidden_correction_rms", self._last_hidden_correction_rms))
        self._last_errors = list(state.get("last_errors", self._last_errors))
        self._last_loop_guard = list(state.get("last_loop_guard", self._last_loop_guard))
        self._token_feedback = list(state.get("token_feedback", self._token_feedback))
        self._last_valid_fractions = list(state.get("last_valid_fractions", self._last_valid_fractions))
        self._last_cold_starts = list(state.get("last_cold_starts", self._last_cold_starts))
        self._last_error_deltas = list(state.get("last_error_deltas", self._last_error_deltas))
        self._last_relative_progress = list(state.get("last_relative_progress", self._last_relative_progress))
        self._last_baseline_errors = list(state.get("last_baseline_errors", self._last_baseline_errors))
        self._last_temporal_errors = list(state.get("last_temporal_errors", self._last_temporal_errors))
        self._last_topdown_errors = list(state.get("last_topdown_errors", self._last_topdown_errors))
        self._last_raw_topdown_errors = list(state.get("last_raw_topdown_errors", self._last_raw_topdown_errors))
        self._last_samepass_topdown_errors = list(state.get("last_samepass_topdown_errors", self._last_samepass_topdown_errors))
        self._last_samepass_leak_deltas = list(state.get("last_samepass_leak_deltas", self._last_samepass_leak_deltas))
        self._last_mixed_errors = list(state.get("last_mixed_errors", self._last_mixed_errors))
        self._last_hint_errors = list(state.get("last_hint_errors", self._last_hint_errors))
        self._last_hint_deltas = list(state.get("last_hint_deltas", self._last_hint_deltas))
        self._last_hint_independent_errors = list(state.get("last_hint_independent_errors", self._last_hint_independent_errors))
        self._last_hint_independent_deltas = list(state.get("last_hint_independent_deltas", self._last_hint_independent_deltas))
        self._last_confidences = list(state.get("last_confidences", self._last_confidences))
        self._last_selected_source_ids = list(state.get("last_selected_source_ids", self._last_selected_source_ids))
        self._last_control_gates = list(state.get("last_control_gates", self._last_control_gates))
        self._last_control_strengths = list(state.get("last_control_strengths", self._last_control_strengths))
        self._last_verified_controls = list(state.get("last_verified_controls", self._last_verified_controls))
        self._last_applied_control_activity = list(state.get("last_applied_control_activity", self._last_applied_control_activity))
        self._last_applied_hidden_rms = list(state.get("last_applied_hidden_rms", self._last_applied_hidden_rms))
        self._last_selected_sources = list(state.get("last_selected_sources", self._last_selected_sources))
        self._last_selected_source_summary = str(state.get("last_selected_source_summary", self._last_selected_source_summary))
        self._last_temporal_source = str(state.get("last_temporal_source", self._last_temporal_source))
        self._updates = int(state.get("updates", self._updates))
        self.mode = str(state.get("mode", self.mode))
        self.enabled = bool(state.get("enabled", self.enabled))
        self.config.bootstrap_control_enabled = bool(state.get("bootstrap_control_enabled", self.config.bootstrap_control_enabled))
        self.config.bootstrap_control_strength = float(state.get("bootstrap_control_strength", self.config.bootstrap_control_strength))
        self.config.bootstrap_error_ceiling = float(state.get("bootstrap_error_ceiling", self.config.bootstrap_error_ceiling))

    def tensors(self) -> list[mx.array]:
        out: list[mx.array] = []
        for group in (
            self._prev_states,
            self._ema_errors,
            self._last_errors,
            self._last_loop_guard,
            self._token_feedback,
            self._last_valid_fractions,
            self._last_cold_starts,
            self._last_error_deltas,
            self._last_relative_progress,
            self._last_baseline_errors,
            self._last_temporal_errors,
            self._last_topdown_errors,
            self._last_raw_topdown_errors,
            self._last_samepass_topdown_errors,
            self._last_samepass_leak_deltas,
            self._last_mixed_errors,
            self._last_hint_errors,
            self._last_hint_deltas,
            self._last_hint_independent_errors,
            self._last_hint_independent_deltas,
            self._last_confidences,
            self._last_selected_source_ids,
            self._last_control_gates,
            self._last_control_strengths,
            self._last_verified_controls,
            self._last_applied_control_activity,
            self._last_applied_hidden_rms,
            self._hidden_corrections,
            self._last_hidden_correction_rms,
            self._threshold_bias_att,
            self._threshold_bias_ffn,
            self._residual_scale_att,
            self._residual_scale_ffn,
        ):
            out.extend([x for x in group if x is not None])
        return out

    def begin_forward(self) -> None:
        self._captured = [None] * self.n_layers
        self._clear_external_topdown()
        self._last_applied_control_activity = [
            mx.stop_gradient(self._control_activity(i)) for i in range(self.n_layers)
        ]
        self._last_applied_hidden_rms = [
            mx.stop_gradient(self._rms(self._hidden_corrections[i].astype(mx.float32)))
            for i in range(self.n_layers)
        ]

    def _reset_prediction_evidence(self) -> None:
        self._last_baseline_errors = [mx.array(0.0, dtype=mx.float32) for _ in range(self.n_layers)]
        self._last_temporal_errors = [mx.array(0.0, dtype=mx.float32) for _ in range(self.n_layers)]
        self._last_topdown_errors = [mx.array(0.0, dtype=mx.float32) for _ in range(self.n_layers)]
        self._last_raw_topdown_errors = [mx.array(0.0, dtype=mx.float32) for _ in range(self.n_layers)]
        self._last_samepass_topdown_errors = [mx.array(0.0, dtype=mx.float32) for _ in range(self.n_layers)]
        self._last_samepass_leak_deltas = [mx.array(0.0, dtype=mx.float32) for _ in range(self.n_layers)]
        self._last_mixed_errors = [mx.array(0.0, dtype=mx.float32) for _ in range(self.n_layers)]
        self._last_hint_errors = [mx.array(0.0, dtype=mx.float32) for _ in range(self.n_layers)]
        self._last_hint_deltas = [mx.array(0.0, dtype=mx.float32) for _ in range(self.n_layers)]
        self._last_hint_independent_errors = [mx.array(0.0, dtype=mx.float32) for _ in range(self.n_layers)]
        self._last_hint_independent_deltas = [mx.array(0.0, dtype=mx.float32) for _ in range(self.n_layers)]
        self._last_confidences = [mx.array(0.0, dtype=mx.float32) for _ in range(self.n_layers)]
        self._last_selected_source_ids = [mx.array(0.0, dtype=mx.float32) for _ in range(self.n_layers)]
        self._last_control_gates = [mx.array(0.0, dtype=mx.float32) for _ in range(self.n_layers)]
        self._last_control_strengths = [mx.array(0.0, dtype=mx.float32) for _ in range(self.n_layers)]
        self._last_verified_controls = [mx.array(0.0, dtype=mx.float32) for _ in range(self.n_layers)]
        self._last_selected_sources = ["cold"] * self.n_layers
        self._last_selected_source_summary = "cold"

    def set_prediction_hint(self, layer_idx: int, hint: mx.array | None) -> None:
        """Set a TCD-derived per-layer prediction hint for the next forward."""
        if not self.enabled or hint is None:
            return
        self._prediction_hints[layer_idx] = mx.stop_gradient(hint.astype(self.config.state_dtype))

    def _clear_external_topdown(self) -> None:
        self._external_topdown_seeds = [None] * self.n_layers
        self._external_topdown_valid = [mx.array(0.0, dtype=mx.float32) for _ in range(self.n_layers)]
        self._external_topdown_sources = ["none"] * self.n_layers

    def set_causal_topdown_seed(
        self,
        layer_idx: int,
        seed: mx.array | None,
        *,
        valid_fraction: float | mx.array,
        source: str = "learned_causal_topdown",
    ) -> None:
        """Inject a learned causal top-down seed for the current forward audit.

        The caller must build the seed causally, for example from upper[t-1] to
        lower[t]. The controller treats this as the only top-down source eligible
        for control in adapter-enabled runs; same-pass top-down remains audit-only.
        """
        if not self.enabled or seed is None or layer_idx < 0 or layer_idx >= self.n_layers:
            return
        valid = valid_fraction if hasattr(valid_fraction, "astype") else mx.array(float(valid_fraction), dtype=mx.float32)
        self._external_topdown_seeds[layer_idx] = seed.astype(self.config.state_dtype)
        self._external_topdown_valid[layer_idx] = mx.stop_gradient(valid.astype(mx.float32))
        self._external_topdown_sources[layer_idx] = str(source)

    def _scaled_prediction(self, seed: mx.array, cur_rms: mx.array) -> mx.array:
        pred_rms = self._rms(seed)
        scale = mx.clip(cur_rms / (pred_rms + 1e-6), 0.05, 20.0)
        return seed * scale

    def _prediction_error(self, current: mx.array, seed: mx.array, cur_rms: mx.array) -> tuple[mx.array, mx.array]:
        pred = self._scaled_prediction(seed, cur_rms)
        err = self._rms(current - pred) / (cur_rms + 1e-6)
        return pred, err

    def record_layer_state(self, layer_idx: int, state: mx.array) -> None:
        if not self.enabled:
            return
        summary = self.summarize_layer_state(state)
        self._captured[layer_idx] = mx.stop_gradient(summary.astype(self.config.state_dtype))

    def summarize_layer_state(self, state: mx.array) -> mx.array:
        """Apply the controller's token sampling policy to a layer state."""
        if state.ndim <= 1:
            summary = state
        else:
            flat = state.reshape((-1, self.dim))
            sample_count = min(max(1, self.config.sequence_samples), flat.shape[0])
            if sample_count <= 1:
                summary = flat[-1]
            else:
                if sample_count == 2:
                    indices = [0, flat.shape[0] - 1]
                else:
                    denom = max(1, sample_count - 1)
                    indices = [
                        round(i * (flat.shape[0] - 1) / denom)
                        for i in range(sample_count)
                    ]
                idx = mx.array(indices, dtype=mx.int32)
                summary = flat[idx]
        return summary

    def end_forward(self) -> None:
        if not self.enabled:
            return
        states = self._captured
        if any(s is None for s in states):
            self._prev_states = [mx.stop_gradient(s) if s is not None else None for s in states]
            self._set_neutral_controls()
            return

        self._updates += 1
        next_bias_att = []
        next_bias_ffn = []
        next_scale_att = []
        next_scale_ffn = []
        next_hidden_corrections = []
        next_hidden_correction_rms = []
        next_prev = []
        valid_fractions = []
        cold_starts = []
        temporal_sources: set[str] = set()
        active_control = self.mode == "control" and self._updates > self.config.warmup_steps

        for i in range(self.n_layers):
            current = states[i].astype(self.config.error_dtype)
            next_prev.append(mx.stop_gradient(self._last_state_for_next_forward(states[i])))
            if i >= self.n_layers - 1:
                err = mx.array(0.0, dtype=mx.float32)
                baseline_error = err
                temporal_error = err
                topdown_error = err
                raw_topdown_error = err
                samepass_topdown_error = err
                samepass_leak_delta = err
                mixed_error = err
                hint_error = err
                hint_delta = err
                hint_independent_error = err
                hint_independent_delta = err
                pc_confidence = err
                source_id = mx.array(4.0, dtype=mx.float32)
                control_strength = mx.array(0.0, dtype=mx.float32)
                control_gate = mx.array(0.0, dtype=mx.float32)
                verified_control = mx.array(0.0, dtype=mx.float32)
                ema = err
                delta = mx.array(0.0, dtype=mx.float32)
                relative_progress = mx.array(0.0, dtype=mx.float32)
                valid_fraction = mx.array(1.0, dtype=mx.float32)
                cold_start = mx.array(0.0, dtype=mx.float32)
                temporal_sources.add("terminal")
                bias_att, scale_att, loop = self._neutral_pair()
                bias_ffn, scale_ffn, _ = self._neutral_pair()
                hidden_correction = mx.zeros((self.dim,), dtype=self.config.control_dtype)
                hidden_correction_rms = mx.array(0.0, dtype=mx.float32)
            else:
                prev, valid_fraction, cold_start, temporal_source = self._temporal_prediction_seed(i, states[i])
                topdown_seed, topdown_valid, topdown_cold, topdown_source = self._causal_topdown_prediction_seed(
                    i,
                    states[i],
                    states[i + 1],
                )
                raw_topdown_seed, _, _, raw_topdown_source = self._raw_causal_topdown_prediction_seed(
                    i,
                    states[i],
                    states[i + 1],
                )
                temporal_sources.add(temporal_source)
                temporal_sources.add(topdown_source)
                temporal_sources.add(raw_topdown_source)
                temporal_seed = prev.astype(self.config.error_dtype)
                topdown_seed = topdown_seed.astype(self.config.error_dtype)
                raw_topdown_seed = raw_topdown_seed.astype(self.config.error_dtype)
                mixed_seed = (
                    self.config.temporal_mix * temporal_seed
                    + self.config.topdown_mix * topdown_seed
                )
                cur_rms = self._rms(current)
                temporal_pred, temporal_error = self._prediction_error(current, temporal_seed, cur_rms)
                topdown_pred, topdown_error = self._prediction_error(current, topdown_seed, cur_rms)
                _, raw_topdown_error = self._prediction_error(current, raw_topdown_seed, cur_rms)
                _, samepass_topdown_error = self._prediction_error(
                    current,
                    states[i + 1].astype(self.config.error_dtype),
                    cur_rms,
                )
                samepass_leak_delta = topdown_error.astype(mx.float32) - samepass_topdown_error.astype(mx.float32)
                mixed_pred, mixed_error = self._prediction_error(current, mixed_seed, cur_rms)
                baseline_error = temporal_error
                pred = temporal_pred
                err = temporal_error
                source_id = mx.array(0.0, dtype=mx.float32)
                selected_valid = valid_fraction
                selected_cold = cold_start
                choose_topdown = (
                    (topdown_valid > 0.0)
                    & mx.isfinite(topdown_error)
                    & mx.isfinite(err)
                    & (topdown_error < err)
                )
                pred = mx.where(choose_topdown, topdown_pred, pred)
                err = mx.where(choose_topdown, topdown_error, err)
                topdown_source_id = (
                    mx.array(5.0, dtype=mx.float32)
                    if str(topdown_source).startswith("learned")
                    else mx.array(1.0, dtype=mx.float32)
                )
                mixed_source_id = (
                    mx.array(6.0, dtype=mx.float32)
                    if str(topdown_source).startswith("learned")
                    else mx.array(2.0, dtype=mx.float32)
                )
                source_id = mx.where(choose_topdown, topdown_source_id, source_id)
                selected_valid = mx.where(choose_topdown, topdown_valid, selected_valid)
                selected_cold = mx.where(choose_topdown, topdown_cold, selected_cold)
                mixed_valid = mx.minimum(valid_fraction.astype(mx.float32), topdown_valid.astype(mx.float32))
                mixed_cold = mx.maximum(cold_start.astype(mx.float32), topdown_cold.astype(mx.float32))
                choose_mixed = (
                    (mixed_valid > 0.0)
                    & mx.isfinite(mixed_error)
                    & mx.isfinite(err)
                    & (mixed_error < err)
                )
                pred = mx.where(choose_mixed, mixed_pred, pred)
                err = mx.where(choose_mixed, mixed_error, err)
                source_id = mx.where(choose_mixed, mixed_source_id, source_id)
                selected_valid = mx.where(choose_mixed, mixed_valid, selected_valid)
                selected_cold = mx.where(choose_mixed, mixed_cold, selected_cold)
                hint = self._prediction_hints[i]
                hint_error = mixed_error
                hint_delta = mx.array(0.0, dtype=mx.float32)
                hint_independent_error = temporal_error
                hint_independent_delta = mx.array(0.0, dtype=mx.float32)
                hint_mix = self.config.tcd_prediction_mix
                if hint_mix <= 0.0 and self.config.hint_audit_mix > 0.0:
                    hint_mix = self.config.hint_audit_mix
                if hint is not None and hint_mix > 0.0:
                    hint_vec = hint.astype(self.config.error_dtype)
                    hint_independent_seed = temporal_seed + hint_mix * hint_vec
                    _, hint_independent_error = self._prediction_error(current, hint_independent_seed, cur_rms)
                    hint_independent_delta = temporal_error.astype(mx.float32) - hint_independent_error.astype(mx.float32)
                    hint_seed = (
                        mixed_seed
                        + hint_mix * hint_vec
                    )
                    hint_pred, hint_error = self._prediction_error(current, hint_seed, cur_rms)
                    hint_delta = mixed_error.astype(mx.float32) - hint_error.astype(mx.float32)
                    choose_hint = (
                        (mixed_valid > 0.0)
                        & mx.isfinite(hint_error)
                        & mx.isfinite(err)
                        & (hint_error < err)
                        if self.config.tcd_prediction_mix > 0.0
                        else mx.array(False)
                    )
                    pred = mx.where(choose_hint, hint_pred, pred)
                    err = mx.where(choose_hint, hint_error, err)
                    source_id = mx.where(choose_hint, mx.array(3.0, dtype=mx.float32), source_id)
                    selected_valid = mx.where(choose_hint, mixed_valid, selected_valid)
                    selected_cold = mx.where(choose_hint, mixed_cold, selected_cold)
                valid_fraction = selected_valid
                cold_start = selected_cold
                pc_confidence = mx.minimum(
                    mx.maximum((baseline_error.astype(mx.float32) - err.astype(mx.float32)) / (mx.abs(baseline_error.astype(mx.float32)) + 1e-6), 0.0),
                    1.0,
                )
                old_ema = self._ema_errors[i] if self._ema_errors[i] is not None else err
                delta = old_ema.astype(mx.float32) - err.astype(mx.float32)
                relative_progress = mx.minimum(
                    mx.maximum(delta / (mx.abs(old_ema.astype(mx.float32)) + 1e-6), 0.0),
                    self.config.progress_cap,
                )
                ema = self.config.ema_decay * old_ema + (1.0 - self.config.ema_decay) * err
                verified_control = (
                    (pc_confidence >= self.config.verified_confidence_floor)
                    & (err <= self.config.verified_error_ceiling)
                    & (valid_fraction >= self.config.verified_valid_floor)
                )
                control_strength = mx.minimum(
                    mx.maximum(
                        pc_confidence
                        * valid_fraction.astype(mx.float32)
                        * self.config.control_strength_multiplier,
                        0.0,
                    ),
                    1.0,
                )
                control_gate = mx.where(
                    (pc_confidence >= self.config.control_confidence_floor)
                    & (err <= self.config.control_error_ceiling)
                    & (valid_fraction > 0.0),
                    control_strength,
                    mx.array(0.0, dtype=mx.float32),
                )
                bootstrap_gate = mx.array(0.0, dtype=mx.float32)
                bootstrap_pred = pred
                if self.config.bootstrap_control_enabled and str(topdown_source).startswith("learned"):
                    bootstrap_gate = mx.where(
                        (topdown_valid > 0.0)
                        & mx.isfinite(topdown_error)
                        & (topdown_error <= self.config.bootstrap_error_ceiling),
                        mx.minimum(
                            mx.array(max(0.0, self.config.bootstrap_control_strength), dtype=mx.float32)
                            * topdown_valid.astype(mx.float32),
                            mx.array(1.0, dtype=mx.float32),
                        ),
                        mx.array(0.0, dtype=mx.float32),
                    )
                    bootstrap_pred = topdown_pred
                    control_gate = mx.maximum(control_gate, bootstrap_gate)
                    control_strength = mx.maximum(control_strength, bootstrap_gate)
                if active_control:
                    control_pred = mx.where(bootstrap_gate > 0.0, bootstrap_pred, pred)
                    profile = mx.abs(current - control_pred) / (cur_rms + 1e-6)
                    if profile.ndim > 1:
                        profile = mx.mean(profile, axis=0)
                    bias_att, scale_att, loop = self._control_pair(
                        ema, i, self.config.component_gain_att, profile=profile, component="att",
                        control_strength=control_gate, verified_control=verified_control,
                    )
                    bias_ffn, scale_ffn, _ = self._control_pair(
                        ema, i, self.config.component_gain_ffn, profile=profile, component="ffn",
                        control_strength=control_gate, verified_control=verified_control,
                    )
                    hidden_correction = self._hidden_correction(
                        current,
                        control_pred,
                        cur_rms,
                        i,
                        control_strength=control_gate,
                        verified_control=verified_control,
                    )
                    hidden_correction_rms = self._rms(hidden_correction.astype(mx.float32))
                else:
                    control_gate = mx.array(0.0, dtype=mx.float32)
                    bias_att, scale_att, loop = self._neutral_pair()
                    bias_ffn, scale_ffn, _ = self._neutral_pair()
                    hidden_correction = mx.zeros((self.dim,), dtype=self.config.control_dtype)
                    hidden_correction_rms = mx.array(0.0, dtype=mx.float32)
            self._ema_errors[i] = mx.stop_gradient(ema.astype(mx.float32))
            self._last_errors[i] = mx.stop_gradient(err.astype(mx.float32))
            self._last_baseline_errors[i] = mx.stop_gradient(baseline_error.astype(mx.float32))
            self._last_temporal_errors[i] = mx.stop_gradient(temporal_error.astype(mx.float32))
            self._last_topdown_errors[i] = mx.stop_gradient(topdown_error.astype(mx.float32))
            self._last_raw_topdown_errors[i] = mx.stop_gradient(raw_topdown_error.astype(mx.float32))
            self._last_samepass_topdown_errors[i] = mx.stop_gradient(samepass_topdown_error.astype(mx.float32))
            self._last_samepass_leak_deltas[i] = mx.stop_gradient(samepass_leak_delta.astype(mx.float32))
            self._last_mixed_errors[i] = mx.stop_gradient(mixed_error.astype(mx.float32))
            self._last_hint_errors[i] = mx.stop_gradient(hint_error.astype(mx.float32))
            self._last_hint_deltas[i] = mx.stop_gradient(hint_delta.astype(mx.float32))
            self._last_hint_independent_errors[i] = mx.stop_gradient(hint_independent_error.astype(mx.float32))
            self._last_hint_independent_deltas[i] = mx.stop_gradient(hint_independent_delta.astype(mx.float32))
            self._last_confidences[i] = mx.stop_gradient(pc_confidence.astype(mx.float32))
            self._last_selected_source_ids[i] = mx.stop_gradient(source_id.astype(mx.float32))
            self._last_control_gates[i] = mx.stop_gradient(control_gate.astype(mx.float32))
            self._last_control_strengths[i] = mx.stop_gradient(control_strength.astype(mx.float32))
            self._last_verified_controls[i] = mx.stop_gradient(verified_control.astype(mx.float32))
            self._last_loop_guard[i] = mx.stop_gradient(loop.astype(mx.float32))
            self._last_valid_fractions[i] = mx.stop_gradient(valid_fraction.astype(mx.float32))
            self._last_cold_starts[i] = mx.stop_gradient(cold_start.astype(mx.float32))
            self._last_error_deltas[i] = mx.stop_gradient(delta.astype(mx.float32))
            self._last_relative_progress[i] = mx.stop_gradient(relative_progress.astype(mx.float32))
            self._last_hidden_correction_rms[i] = mx.stop_gradient(hidden_correction_rms.astype(mx.float32))
            valid_fractions.append(valid_fraction.astype(mx.float32))
            cold_starts.append(cold_start.astype(mx.float32))
            next_bias_att.append(bias_att.astype(self.config.control_dtype))
            next_bias_ffn.append(bias_ffn.astype(self.config.control_dtype))
            next_scale_att.append(scale_att.astype(self.config.control_dtype))
            next_scale_ffn.append(scale_ffn.astype(self.config.control_dtype))
            next_hidden_corrections.append(hidden_correction.astype(self.config.control_dtype))
            next_hidden_correction_rms.append(hidden_correction_rms.astype(mx.float32))

        self._prev_states = next_prev
        self._last_temporal_source = "+".join(sorted(temporal_sources)) if temporal_sources else "none"
        self._prediction_hints = [None] * self.n_layers
        self._clear_external_topdown()
        self._hidden_corrections = [mx.stop_gradient(c) for c in next_hidden_corrections]
        self._last_hidden_correction_rms = [mx.stop_gradient(c) for c in next_hidden_correction_rms]
        self._set_controls(next_bias_att, next_bias_ffn, next_scale_att, next_scale_ffn)

    def _last_state_for_next_forward(self, state: mx.array) -> mx.array:
        if state.ndim <= 1:
            return state
        return state[-1]

    def _causal_topdown_prediction_seed(
        self,
        layer_idx: int,
        current_state: mx.array,
        upper_state: mx.array,
    ) -> tuple[mx.array, mx.array, mx.array, str]:
        learned_seed = self._external_topdown_seeds[layer_idx]
        if learned_seed is not None:
            valid = self._external_topdown_valid[layer_idx].astype(mx.float32)
            return (
                learned_seed.astype(self.config.error_dtype),
                valid,
                mx.maximum(mx.array(0.0, dtype=mx.float32), 1.0 - valid),
                self._external_topdown_sources[layer_idx],
            )
        return self._raw_causal_topdown_prediction_seed(layer_idx, current_state, upper_state)

    def _raw_causal_topdown_prediction_seed(
        self,
        layer_idx: int,
        current_state: mx.array,
        upper_state: mx.array,
    ) -> tuple[mx.array, mx.array, mx.array, str]:
        """Build a top-down seed from prior upper-layer context, never same-token upper state."""
        current = current_state.astype(self.config.error_dtype)
        previous_upper = self._prev_states[layer_idx + 1] if layer_idx + 1 < self.n_layers else None

        if current.ndim <= 1:
            if previous_upper is not None and previous_upper.shape == current_state.shape:
                return (
                    previous_upper.astype(self.config.error_dtype),
                    mx.array(1.0, dtype=mx.float32),
                    mx.array(0.0, dtype=mx.float32),
                    "topdown_prev",
                )
            return (
                mx.zeros_like(current),
                mx.array(0.0, dtype=mx.float32),
                mx.array(1.0, dtype=mx.float32),
                "topdown_cold_zero",
            )

        upper = upper_state.astype(self.config.error_dtype)
        first_prev = None
        if previous_upper is not None:
            if previous_upper.ndim <= 1 and previous_upper.shape == current_state.shape[1:]:
                first_prev = previous_upper.astype(self.config.error_dtype)
            elif previous_upper.ndim == current_state.ndim and previous_upper.shape[-1] == current_state.shape[-1]:
                first_prev = previous_upper[-1].astype(self.config.error_dtype)

        if first_prev is None:
            first_prev = mx.zeros_like(current[0])
            first_valid = 0.0
            source = "topdown_shifted+cold_zero"
        else:
            first_valid = 1.0
            source = "topdown_shifted+previous_chunk"

        if upper.ndim == current.ndim and upper.shape == current.shape:
            if current.shape[0] <= 1:
                seed = first_prev
                valid_fraction = first_valid
            else:
                seed = mx.concatenate([first_prev.reshape((1, self.dim)), upper[:-1]], axis=0)
                valid_fraction = (float(current.shape[0] - 1) + first_valid) / float(current.shape[0])
        else:
            seed = mx.zeros_like(current)
            valid_fraction = 0.0
            source = "topdown_shape_mismatch"

        return (
            seed,
            mx.array(valid_fraction, dtype=mx.float32),
            mx.array(1.0 - min(1.0, valid_fraction), dtype=mx.float32),
            source,
        )

    def _temporal_prediction_seed(self, layer_idx: int, current_state: mx.array) -> tuple[mx.array, mx.array, mx.array, str]:
        """Build temporal prediction input without ever self-predicting current_state."""
        current = current_state.astype(self.config.error_dtype)
        previous = self._prev_states[layer_idx]

        if current.ndim <= 1:
            if previous is not None and previous.shape == current_state.shape:
                return (
                    previous.astype(self.config.error_dtype),
                    mx.array(1.0, dtype=mx.float32),
                    mx.array(0.0, dtype=mx.float32),
                    "token_prev",
                )
            return (
                mx.zeros_like(current),
                mx.array(0.0, dtype=mx.float32),
                mx.array(1.0, dtype=mx.float32),
                "cold_zero",
            )

        sample_count = current.shape[0]
        first_prev = None
        if previous is not None:
            if previous.ndim <= 1 and previous.shape == current_state.shape[1:]:
                first_prev = previous.astype(self.config.error_dtype)
            elif previous.ndim == current_state.ndim and previous.shape[-1] == current_state.shape[-1]:
                first_prev = previous[-1].astype(self.config.error_dtype)

        if first_prev is None:
            first_prev = mx.zeros_like(current[0])
            first_valid = 0.0
            source = "shifted+cold_zero"
        else:
            first_valid = 1.0
            source = "shifted+previous_chunk"

        if sample_count <= 1:
            prev = first_prev
            valid_fraction = first_valid
        else:
            prev = mx.concatenate([first_prev.reshape((1, self.dim)), current[:-1]], axis=0)
            valid_fraction = (float(sample_count - 1) + first_valid) / float(sample_count)
        return (
            prev,
            mx.array(valid_fraction, dtype=mx.float32),
            mx.array(1.0 - first_valid, dtype=mx.float32),
            source,
        )

    def _control_activity(self, layer_idx: int) -> mx.array:
        """Approximate whether a non-neutral PC control was applied at forward start."""
        bias_att = self._threshold_bias_att[layer_idx].astype(mx.float32)
        bias_ffn = self._threshold_bias_ffn[layer_idx].astype(mx.float32)
        scale_att = self._residual_scale_att[layer_idx].astype(mx.float32)
        scale_ffn = self._residual_scale_ffn[layer_idx].astype(mx.float32)
        return (
            mx.mean(mx.abs(bias_att))
            + mx.mean(mx.abs(bias_ffn))
            + mx.mean(mx.abs(scale_att - 1.0))
            + mx.mean(mx.abs(scale_ffn - 1.0))
        ) / 4.0

    def applied_control_strength(self) -> float:
        """Return mean non-neutral PC control applied at the start of the latest forward."""
        vals = []
        for value in self._last_applied_control_activity:
            if hasattr(value, "item"):
                mx.eval(value)
                vals.append(float(value.item()))
            else:
                vals.append(float(value))
        return sum(vals) / max(1, len(vals))

    def observe_token_feedback(
        self,
        *,
        repeat_score: float = 0.0,
        artifact_score: float = 0.0,
        entropy: float | None = None,
        margin: float | None = None,
    ) -> None:
        """Feed output-level attractor pressure back into the next PC controls."""
        if not self.enabled:
            return
        pressure = min(1.0, max(0.0, float(repeat_score) + float(artifact_score)))
        if entropy is not None and entropy < 1.0:
            pressure = min(1.0, pressure + 0.15)
        if margin is not None and margin > 3.0:
            pressure = min(1.0, pressure + 0.10)
        cfg = self.config
        for i in range(self.n_layers):
            layer_weight = cfg.layer_weights[i]
            target = mx.array(min(cfg.token_feedback_cap, pressure * cfg.token_feedback_cap * layer_weight), dtype=mx.float32)
            self._token_feedback[i] = mx.stop_gradient(
                cfg.token_feedback_decay * self._token_feedback[i]
                + (1.0 - cfg.token_feedback_decay) * target
            )

    def threshold_bias(self, layer_idx: int, component: str):
        if not self.enabled or self.mode == "off":
            return None
        return self._threshold_bias_att[layer_idx] if component == "att" else self._threshold_bias_ffn[layer_idx]

    def residual_scale(self, layer_idx: int, component: str):
        if not self.enabled or self.mode == "off":
            return None
        return self._residual_scale_att[layer_idx] if component == "att" else self._residual_scale_ffn[layer_idx]

    def hidden_correction(self, layer_idx: int):
        if (
            not self.enabled
            or self.mode == "off"
            or not self.config.hidden_correction_enabled
        ):
            return None
        return self._hidden_corrections[layer_idx]

    def set_hidden_correction_runtime(
        self,
        *,
        enabled: bool | None = None,
        gain: float | None = None,
        cap: float | None = None,
    ) -> None:
        """Adjust hidden-correction runtime knobs without rebuilding the model."""
        if enabled is not None:
            self.config.hidden_correction_enabled = bool(enabled)
        if gain is not None:
            self.config.hidden_correction_gain = max(0.0, float(gain))
        if cap is not None:
            self.config.hidden_correction_cap = max(0.0, float(cap))

    def set_bootstrap_control_runtime(
        self,
        *,
        enabled: bool | None = None,
        strength: float | None = None,
        error_ceiling: float | None = None,
    ) -> None:
        """Allow tiny learned-causal control trials without changing normal gates."""
        if enabled is not None:
            self.config.bootstrap_control_enabled = bool(enabled)
        if strength is not None:
            self.config.bootstrap_control_strength = max(0.0, float(strength))
        if error_ceiling is not None:
            self.config.bootstrap_error_ceiling = max(0.0, float(error_ceiling))

    def set_tcd_prediction_mix(self, mix: float) -> None:
        """Adjust TCD hint participation in PC prediction at runtime."""
        self.config.tcd_prediction_mix = max(0.0, float(mix))

    def stats(self) -> dict[str, float | str]:
        def _array_stats(xs) -> tuple[float, float, float]:
            values = []
            for x in xs:
                if x is None:
                    continue
                if getattr(x, "ndim", 0) == 0:
                    mx.eval(x)
                    values.append(float(x.item()))
                else:
                    x32 = x.astype(mx.float32)
                    mean = mx.mean(x32)
                    maxv = mx.max(x32)
                    minv = mx.min(x32)
                    mx.eval(mean, maxv, minv)
                    values.extend([float(mean.item()), float(maxv.item()), float(minv.item())])
            if not values:
                return 0.0, 0.0, 0.0
            return sum(values) / len(values), min(values), max(values)

        def _as_float(x) -> float:
            if hasattr(x, "item"):
                mx.eval(x)
                return float(x.item())
            return float(x)

        errors = [_as_float(e) for e in self._last_errors]
        loops = [_as_float(x) for x in self._last_loop_guard]
        feedback = [_as_float(x) for x in self._token_feedback]
        valid = [_as_float(x) for x in self._last_valid_fractions]
        cold = [_as_float(x) for x in self._last_cold_starts]
        deltas = [_as_float(x) for x in self._last_error_deltas]
        progress = [_as_float(x) for x in self._last_relative_progress]
        baseline_errors = [_as_float(x) for x in self._last_baseline_errors]
        temporal_errors = [_as_float(x) for x in self._last_temporal_errors]
        topdown_errors = [_as_float(x) for x in self._last_topdown_errors]
        raw_topdown_errors = [_as_float(x) for x in self._last_raw_topdown_errors]
        samepass_topdown_errors = [_as_float(x) for x in self._last_samepass_topdown_errors]
        samepass_leak_deltas = [_as_float(x) for x in self._last_samepass_leak_deltas]
        mixed_errors = [_as_float(x) for x in self._last_mixed_errors]
        hint_errors = [_as_float(x) for x in self._last_hint_errors]
        hint_deltas = [_as_float(x) for x in self._last_hint_deltas]
        hint_independent_errors = [_as_float(x) for x in self._last_hint_independent_errors]
        hint_independent_deltas = [_as_float(x) for x in self._last_hint_independent_deltas]
        confidences = [_as_float(x) for x in self._last_confidences]
        control_gates = [_as_float(x) for x in self._last_control_gates]
        control_strengths = [_as_float(x) for x in self._last_control_strengths]
        verified_controls = [_as_float(x) for x in self._last_verified_controls]
        hidden_correction_rms = [_as_float(x) for x in self._last_hidden_correction_rms]
        applied_controls = [_as_float(x) for x in self._last_applied_control_activity]
        applied_hidden_rms = [_as_float(x) for x in self._last_applied_hidden_rms]
        source_names = {
            0: "temporal",
            1: "causal_topdown",
            2: "mixed_causal",
            3: "hint",
            4: "terminal",
            5: "learned_causal_topdown",
            6: "mixed_learned_causal",
        }
        selected_sources = {
            source_names.get(int(round(_as_float(x))), "unknown")
            for x in self._last_selected_source_ids
        }
        self._last_selected_sources = [source_names.get(int(round(_as_float(x))), "unknown") for x in self._last_selected_source_ids]
        self._last_selected_source_summary = "+".join(sorted(selected_sources)) if selected_sources else "none"
        source_fractions = {
            f"source_{name}_fraction": (
                sum(1 for src in self._last_selected_sources if src == name)
                / max(1, len(self._last_selected_sources))
            )
            for name in source_names.values()
        }
        source_fractions["source_topdown_fraction"] = source_fractions.get("source_causal_topdown_fraction", 0.0)
        source_fractions["source_mixed_fraction"] = source_fractions.get("source_mixed_causal_fraction", 0.0)
        bias_mean, bias_min, bias_max = _array_stats(self._threshold_bias_att + self._threshold_bias_ffn)
        scale_mean, scale_min, scale_max = _array_stats(self._residual_scale_att + self._residual_scale_ffn)
        return {
            "enabled": bool(self.enabled),
            "mode": self.mode,
            "updates": float(self._updates),
            "error_mean": sum(errors) / max(1, len(errors)),
            "error_max": max(errors) if errors else 0.0,
            "bias_mean": bias_mean,
            "bias_min": bias_min,
            "bias_max": bias_max,
            "scale_mean": scale_mean,
            "scale_min": scale_min,
            "scale_max": scale_max,
            "loop_guard_max": max(loops) if loops else 0.0,
            "token_feedback_max": max(feedback) if feedback else 0.0,
            "valid_prediction_fraction": sum(valid) / max(1, len(valid)),
            "cold_start_count": sum(cold),
            "error_delta_mean": sum(deltas) / max(1, len(deltas)),
            "error_delta_max": max(deltas) if deltas else 0.0,
            "relative_progress_mean": sum(progress) / max(1, len(progress)),
            "relative_progress_max": max(progress) if progress else 0.0,
            "baseline_error_mean": sum(baseline_errors) / max(1, len(baseline_errors)),
            "temporal_error_mean": sum(temporal_errors) / max(1, len(temporal_errors)),
            "topdown_error_mean": sum(topdown_errors) / max(1, len(topdown_errors)),
            "causal_topdown_error_mean": sum(topdown_errors) / max(1, len(topdown_errors)),
            "learned_topdown_error_mean": sum(topdown_errors) / max(1, len(topdown_errors)),
            "raw_causal_topdown_error_mean": sum(raw_topdown_errors) / max(1, len(raw_topdown_errors)),
            "samepass_topdown_error_mean": sum(samepass_topdown_errors) / max(1, len(samepass_topdown_errors)),
            "samepass_leak_delta_mean": sum(samepass_leak_deltas) / max(1, len(samepass_leak_deltas)),
            "mixed_error_mean": sum(mixed_errors) / max(1, len(mixed_errors)),
            "mixed_causal_error_mean": sum(mixed_errors) / max(1, len(mixed_errors)),
            "mixed_learned_causal_error_mean": sum(mixed_errors) / max(1, len(mixed_errors)),
            "hint_error_mean": sum(hint_errors) / max(1, len(hint_errors)),
            "hint_delta_mean": sum(hint_deltas) / max(1, len(hint_deltas)),
            "hint_independent_error_mean": sum(hint_independent_errors) / max(1, len(hint_independent_errors)),
            "hint_independent_delta_mean": sum(hint_independent_deltas) / max(1, len(hint_independent_deltas)),
            "confidence_mean": sum(confidences) / max(1, len(confidences)),
            "confidence_max": max(confidences) if confidences else 0.0,
            "control_gate_mean": sum(control_gates) / max(1, len(control_gates)),
            "control_gate_max": max(control_gates) if control_gates else 0.0,
            "control_strength_mean": sum(control_strengths) / max(1, len(control_strengths)),
            "verified_control_fraction": sum(verified_controls) / max(1, len(verified_controls)),
            "applied_control_mean": sum(applied_controls) / max(1, len(applied_controls)),
            "applied_control_max": max(applied_controls) if applied_controls else 0.0,
            "applied_hidden_correction_rms_mean": sum(applied_hidden_rms) / max(1, len(applied_hidden_rms)),
            "applied_hidden_correction_rms_max": max(applied_hidden_rms) if applied_hidden_rms else 0.0,
            "hidden_correction_rms_mean": sum(hidden_correction_rms) / max(1, len(hidden_correction_rms)),
            "hidden_correction_rms_max": max(hidden_correction_rms) if hidden_correction_rms else 0.0,
            "tcd_prediction_mix": float(self.config.tcd_prediction_mix),
            "hint_audit_mix": float(self.config.hint_audit_mix),
            "selected_source": self._last_selected_source_summary,
            **source_fractions,
            "temporal_source": self._last_temporal_source,
            "vector_control": bool(self.config.vector_control),
            "sequence_samples": float(self.config.sequence_samples),
            "active_control": bool(self.mode == "control" and self._updates > self.config.warmup_steps),
        }

    def layer_errors(self) -> list[float]:
        """Return last scalar prediction error for each layer."""
        out: list[float] = []
        for err in self._last_errors:
            if hasattr(err, "item"):
                mx.eval(err)
                out.append(float(err.item()))
            else:
                out.append(float(err))
        return out

    def valid_prediction_fraction(self) -> float:
        vals = []
        for value in self._last_valid_fractions:
            if hasattr(value, "item"):
                mx.eval(value)
                vals.append(float(value.item()))
            else:
                vals.append(float(value))
        return sum(vals) / max(1, len(vals))

    def layer_progress(self) -> list[float]:
        """Return capped relative prediction-error improvement per layer."""
        out: list[float] = []
        for value in self._last_relative_progress:
            if hasattr(value, "item"):
                mx.eval(value)
                out.append(float(value.item()))
            else:
                out.append(float(value))
        return out

    def layer_selected_sources(self) -> list[str]:
        """Return selected PC source name per layer from the latest forward."""
        self.stats()
        return list(self._last_selected_sources)

    @staticmethod
    def _rms(x: mx.array) -> mx.array:
        return mx.sqrt(mx.mean(mx.square(x.astype(mx.float32))) + 1e-6)

    def _neutral_pair(self) -> tuple[mx.array, mx.array, mx.array]:
        return (
            mx.array(0.0, dtype=self.config.control_dtype),
            mx.array(1.0, dtype=self.config.control_dtype),
            mx.array(0.0, dtype=mx.float32),
        )

    def _hidden_correction(
        self,
        current: mx.array,
        pred: mx.array,
        cur_rms: mx.array,
        layer_idx: int,
        *,
        control_strength: mx.array | float = 1.0,
        verified_control: mx.array | bool = False,
    ) -> mx.array:
        cfg = self.config
        if (
            not cfg.hidden_correction_enabled
            or cfg.hidden_correction_gain <= 0.0
            or cfg.hidden_correction_cap <= 0.0
        ):
            return mx.zeros((self.dim,), dtype=cfg.control_dtype)
        active = control_strength > 0.0
        if cfg.hidden_correction_verified_only:
            active = active & verified_control
        raw = pred.astype(mx.float32) - current.astype(mx.float32)
        if raw.ndim > 1:
            raw = mx.mean(raw, axis=0)
        weight = cfg.layer_weights[layer_idx] * cfg.hidden_correction_gain * control_strength
        correction = raw * weight
        corr_rms = self._rms(correction)
        cap = mx.maximum(
            cur_rms.astype(mx.float32) * cfg.hidden_correction_cap,
            mx.array(1e-6, dtype=mx.float32),
        )
        correction = correction * mx.minimum(
            mx.array(1.0, dtype=mx.float32),
            cap / (corr_rms + 1e-6),
        )
        if cfg.hidden_correction_smooth > 0.0:
            prev = self._hidden_corrections[layer_idx].astype(mx.float32)
            correction = (
                cfg.hidden_correction_smooth * prev
                + (1.0 - cfg.hidden_correction_smooth) * correction
            )
        correction = mx.where(active, correction, mx.zeros_like(correction))
        return correction.astype(cfg.control_dtype)

    def _control_pair(
        self,
        err: mx.array,
        layer_idx: int,
        component_gain: float,
        *,
        profile: mx.array | None = None,
        component: str = "att",
        control_strength: mx.array | float = 1.0,
        verified_control: mx.array | bool = False,
    ):
        cfg = self.config
        weight = cfg.layer_weights[layer_idx] * component_gain * control_strength
        strength_active = control_strength > 0.0
        verified_low = verified_control & (err <= cfg.error_low)
        token_gain = cfg.token_feedback_gain_att if component == "att" else cfg.token_feedback_gain_ffn
        token_pressure = self._token_feedback[layer_idx] * token_gain * weight
        if cfg.vector_control and profile is not None:
            center = max(1e-6, cfg.vector_error_center)
            high = mx.minimum(mx.maximum((profile - center) / center, 0.0), 1.0)
            low = mx.minimum(mx.maximum((cfg.error_low - profile) / max(1e-6, cfg.error_low), 0.0), 1.0)
            good = mx.minimum(mx.maximum(1.0 - mx.abs(profile - cfg.error_good) / max(1e-6, cfg.error_high - cfg.error_low), 0.0), 1.0)
            low_for_loop = low if cfg.low_error_loop_damp_enabled else mx.where(verified_low, mx.zeros_like(low), low)
            low_boost = (
                low
                if cfg.verified_low_error_boost_enabled
                else mx.zeros_like(low)
            )
            low_boost = mx.where(verified_low, low_boost, mx.zeros_like(low_boost))
            relief = cfg.vector_threshold_relief_cap * cfg.control_gain * weight * (good + 0.5 * low_boost)
            bias = cfg.vector_threshold_bias_cap * weight * high + token_pressure - relief
            bias = mx.minimum(mx.maximum(bias, -cfg.vector_threshold_relief_cap), cfg.vector_threshold_bias_cap)
            boost = cfg.vector_residual_boost_cap * cfg.control_gain * weight * (good + 0.5 * low_boost)
            damp = cfg.vector_residual_damp_cap * weight * high
            loop = cfg.loop_guard_damp_cap * weight * low_for_loop + token_pressure
            scale = mx.minimum(mx.maximum(1.0 + boost - damp - loop, cfg.min_scale), cfg.max_scale)
            if cfg.vector_smooth > 0.0:
                prev_bias = self._threshold_bias_att[layer_idx] if component == "att" else self._threshold_bias_ffn[layer_idx]
                prev_scale = self._residual_scale_att[layer_idx] if component == "att" else self._residual_scale_ffn[layer_idx]
                bias = cfg.vector_smooth * prev_bias.astype(mx.float32) + (1.0 - cfg.vector_smooth) * bias
                scale = cfg.vector_smooth * prev_scale.astype(mx.float32) + (1.0 - cfg.vector_smooth) * scale
                bias = mx.minimum(mx.maximum(bias, -cfg.vector_threshold_relief_cap), cfg.vector_threshold_bias_cap)
                scale = mx.minimum(mx.maximum(scale, cfg.min_scale), cfg.max_scale)
            bias = mx.where(strength_active, bias, mx.zeros_like(bias))
            scale = mx.where(strength_active, scale, mx.ones_like(scale))
            loop_scalar = mx.mean(loop.astype(mx.float32))
            loop_scalar = mx.where(strength_active, loop_scalar, mx.array(0.0, dtype=mx.float32))
            return bias.astype(cfg.control_dtype), scale.astype(cfg.control_dtype), loop_scalar.astype(mx.float32)

        high_den = max(1e-6, 1.0 - cfg.error_high)
        low_den = max(1e-6, cfg.error_low)
        good_den = max(1e-6, cfg.error_high - cfg.error_low)

        high = mx.minimum(mx.maximum((err - cfg.error_high) / high_den, 0.0), 1.0)
        low = mx.minimum(mx.maximum((cfg.error_low - err) / low_den, 0.0), 1.0)
        good = mx.minimum(mx.maximum(1.0 - mx.abs(err - cfg.error_good) / good_den, 0.0), 1.0)
        low_for_loop = low if cfg.low_error_loop_damp_enabled else mx.where(verified_low, mx.array(0.0, dtype=mx.float32), low)
        low_boost = low if cfg.verified_low_error_boost_enabled else mx.array(0.0, dtype=mx.float32)
        low_boost = mx.where(verified_low, low_boost, mx.array(0.0, dtype=mx.float32))

        relief = cfg.threshold_relief_cap * cfg.control_gain * weight * (good + 0.5 * low_boost)
        high_bias = cfg.threshold_bias_cap * weight * high + token_pressure
        low_bias = 0.5 * cfg.threshold_bias_cap * weight * low_for_loop
        bias = mx.minimum(mx.maximum(high_bias + low_bias - relief, -cfg.threshold_relief_cap), cfg.threshold_bias_cap)

        boost = cfg.residual_boost_cap * cfg.control_gain * weight * (good + 0.5 * low_boost)
        damp = cfg.residual_damp_cap * weight * high
        loop = cfg.loop_guard_damp_cap * weight * low_for_loop + token_pressure
        scale = mx.minimum(mx.maximum(1.0 + boost - damp - loop, cfg.min_scale), cfg.max_scale)
        bias = mx.where(strength_active, bias, mx.array(0.0, dtype=mx.float32))
        scale = mx.where(strength_active, scale, mx.array(1.0, dtype=mx.float32))
        loop = mx.where(strength_active, loop, mx.array(0.0, dtype=mx.float32))
        return bias.astype(cfg.control_dtype), scale.astype(cfg.control_dtype), loop.astype(mx.float32)

    def _set_neutral_controls(self) -> None:
        self._hidden_corrections = [
            mx.zeros((self.dim,), dtype=self.config.control_dtype)
            for _ in range(self.n_layers)
        ]
        self._last_hidden_correction_rms = [
            mx.array(0.0, dtype=mx.float32)
            for _ in range(self.n_layers)
        ]
        self._set_controls(
            [mx.array(0.0, dtype=self.config.control_dtype) for _ in range(self.n_layers)],
            [mx.array(0.0, dtype=self.config.control_dtype) for _ in range(self.n_layers)],
            [mx.array(1.0, dtype=self.config.control_dtype) for _ in range(self.n_layers)],
            [mx.array(1.0, dtype=self.config.control_dtype) for _ in range(self.n_layers)],
        )

    def _set_controls(
        self,
        bias_att: list[mx.array],
        bias_ffn: list[mx.array],
        scale_att: list[mx.array],
        scale_ffn: list[mx.array],
    ) -> None:
        self._threshold_bias_att = bias_att
        self._threshold_bias_ffn = bias_ffn
        self._residual_scale_att = scale_att
        self._residual_scale_ffn = scale_ffn
