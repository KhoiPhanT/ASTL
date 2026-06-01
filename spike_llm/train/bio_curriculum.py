"""Bio-safe LR/context curriculum and homeostatic firing-rate control."""

from __future__ import annotations

from dataclasses import dataclass
import math

import mlx.core as mx


@dataclass(frozen=True)
class PhaseState:
    name: str
    ctx_len: int


class BioCurriculumSchedule:
    """Three-phase context and LR schedule for ASTL distillation."""

    def __init__(self, config: dict) -> None:
        self.lr_peak = float(config.get("lr_peak", 3.0e-4))
        self.max_steps = int(config.get("max_steps", 2000))
        self.sigmoid_k = float(config.get("sigmoid_k", 12.0))
        self.final_lr = float(config.get("final_lr", 0.0))
        self.phase1_peak_fraction = float(config.get("phase1_peak_fraction", 0.5))
        self.phase2_floor_fraction = float(config.get("phase2_floor_fraction", 0.3))
        self.phase2_peak_fraction = float(config.get("phase2_peak_fraction", 1.0))
        self.phase3_start_fraction = float(config.get("phase3_start_fraction", 0.7))
        self.lr_multiplier = 1.0
        lr_window = config.get("lr_window", {}) or {}
        self.lr_window_enabled = bool(lr_window.get("enabled", False))
        self.lr_window_start_step = int(lr_window.get("start_step", 0))
        self.lr_window_end_step = int(lr_window.get("end_step", 0))
        self.lr_window_start_lr = float(lr_window.get("start_lr", 0.0))
        self.lr_window_end_lr = float(lr_window.get("end_lr", 0.0))

    def set_lr_multiplier(self, value: float) -> None:
        self.lr_multiplier = max(0.0, min(1.0, float(value)))

    def phase_for_step(self, step: int) -> PhaseState:
        if step <= 300:
            return PhaseState("gentle_start", 64)
        if step <= 800:
            return PhaseState("context_readaptation", 128)
        return PhaseState("maturation", 256)

    def ctx_for_step(self, step: int) -> int:
        return self.phase_for_step(step).ctx_len

    def _sigmoid01(self, progress: float) -> float:
        p = max(0.0, min(1.0, progress))
        lo = 1.0 / (1.0 + math.exp(self.sigmoid_k * 0.5))
        hi = 1.0 / (1.0 + math.exp(-self.sigmoid_k * 0.5))
        raw = 1.0 / (1.0 + math.exp(-self.sigmoid_k * (p - 0.5)))
        return (raw - lo) / (hi - lo)

    def base_lr_float(self, step: int) -> float:
        if (
            self.lr_window_enabled
            and self.lr_window_start_step <= step <= self.lr_window_end_step
            and self.lr_window_end_step > self.lr_window_start_step
        ):
            p = (step - self.lr_window_start_step) / max(1, self.lr_window_end_step - self.lr_window_start_step)
            decay = 0.5 * (1.0 + math.cos(math.pi * p))
            return self.lr_window_end_lr + decay * (self.lr_window_start_lr - self.lr_window_end_lr)

        if step <= 300:
            return self.phase1_peak_fraction * self.lr_peak * self._sigmoid01(step / 300.0)

        if step <= 500:
            p = (step - 301) / max(1, 500 - 301)
            span = self.phase2_peak_fraction - self.phase2_floor_fraction
            return self.lr_peak * (self.phase2_floor_fraction + span * self._sigmoid01(p))

        if step <= 800:
            return self.phase2_peak_fraction * self.lr_peak

        p = (step - 801) / max(1, self.max_steps - 801)
        p = max(0.0, min(1.0, p))
        decay = 0.5 * (1.0 + math.cos(math.pi * p))
        start_lr = self.phase3_start_fraction * self.lr_peak
        return self.final_lr + decay * (start_lr - self.final_lr)

    def lr_float(self, step: int) -> float:
        return self.base_lr_float(step) * self.lr_multiplier

    def __call__(self, step: mx.array) -> mx.array:
        """MLX optimizer callback. Uses Python multiplier from last measured step."""
        s = step.astype(mx.float32)
        lr_peak = self.lr_peak
        k = self.sigmoid_k

        def sigmoid01(p):
            p = mx.clip(p, 0.0, 1.0)
            lo = 1.0 / (1.0 + math.exp(k * 0.5))
            hi = 1.0 / (1.0 + math.exp(-k * 0.5))
            raw = 1.0 / (1.0 + mx.exp(-k * (p - 0.5)))
            return (raw - lo) / (hi - lo)

        phase1 = self.phase1_peak_fraction * lr_peak * sigmoid01(s / 300.0)
        phase2_span = self.phase2_peak_fraction - self.phase2_floor_fraction
        phase2_warm = lr_peak * (
            self.phase2_floor_fraction
            + phase2_span * sigmoid01((s - 301.0) / (500.0 - 301.0))
        )
        phase2 = mx.where(s <= 500.0, phase2_warm, self.phase2_peak_fraction * lr_peak)
        p3 = mx.clip((s - 801.0) / max(1.0, float(self.max_steps - 801)), 0.0, 1.0)
        phase3_start = self.phase3_start_fraction * lr_peak
        phase3 = self.final_lr + 0.5 * (1.0 + mx.cos(math.pi * p3)) * (phase3_start - self.final_lr)
        base = mx.where(s <= 300.0, phase1, mx.where(s <= 800.0, phase2, phase3))
        if self.lr_window_enabled and self.lr_window_end_step > self.lr_window_start_step:
            p_window = mx.clip(
                (s - float(self.lr_window_start_step))
                / max(1.0, float(self.lr_window_end_step - self.lr_window_start_step)),
                0.0,
                1.0,
            )
            window_decay = 0.5 * (1.0 + mx.cos(math.pi * p_window))
            window_lr = self.lr_window_end_lr + window_decay * (
                self.lr_window_start_lr - self.lr_window_end_lr
            )
            in_window = (s >= float(self.lr_window_start_step)) & (s <= float(self.lr_window_end_step))
            base = mx.where(in_window, window_lr, base)
        return base * self.lr_multiplier


@dataclass
class HomeostasisDecision:
    status: str
    lr_multiplier: float
    skip_update: bool
    should_stop: bool
    reason: str
    max_component: float
    deep_ffn_max: float
    global_active: float
    max_growth: float
    cooldown_steps: int
    att_offsets: list[float]
    ffn_offsets: list[float]


class HomeostaticController:
    """Closed-loop controller for firing-rate damping."""

    def __init__(self, n_layers: int, config: dict | None = None) -> None:
        cfg = config or {}
        self.n_layers = n_layers
        self.target_att = float(cfg.get("target_att", 0.03))
        self.target_ffn = float(cfg.get("target_ffn", 0.02))
        self.warning = float(cfg.get("warning", 0.05))
        self.damping = float(cfg.get("damping", 0.07))
        self.emergency = float(cfg.get("emergency", 0.10))
        self.deep_ffn_damping = float(cfg.get("deep_ffn_damping", 0.08))
        self.deep_ffn_emergency = float(cfg.get("deep_ffn_emergency", 0.12))
        self.global_warning = float(cfg.get("global_warning", 0.04))
        self.global_emergency = float(cfg.get("global_emergency", 0.07))
        self.overheat = float(cfg.get("overheat", 0.23))
        self.overheat_lr_multiplier = float(cfg.get("overheat_lr_multiplier", 0.10))
        self.hard_stop_repeats = int(cfg.get("hard_stop_repeats", 3))
        self.cooldown_on_emergency = int(cfg.get("cooldown_on_emergency", 8))
        self.cooldown_lr_multiplier = float(cfg.get("cooldown_lr_multiplier", 0.10))
        self.deep_ffn_hard_stop = float(cfg.get("deep_ffn_hard_stop", 0.15))
        self.ema_decay = float(cfg.get("ema_decay", 0.85))
        self.growth_warning = float(cfg.get("growth_warning", 0.025))
        self.growth_damping = float(cfg.get("growth_damping", 0.05))
        self.growth_damping_rate = float(cfg.get("growth_damping_rate", 0.18))
        self.offset_gain = float(cfg.get("offset_gain", 2.0))
        self.offset_decay = float(cfg.get("offset_decay", 0.95))
        self.max_offset = float(cfg.get("max_offset", 0.50))
        self.att_targets = self._layer_list(cfg.get("target_att_by_layer"), self.target_att)
        self.ffn_targets = self._layer_list(cfg.get("target_ffn_by_layer"), self.target_ffn)
        self.att_warning = self._layer_list(cfg.get("warning_att_by_layer"), self.warning)
        self.ffn_warning = self._layer_list(cfg.get("warning_ffn_by_layer"), self.warning)
        self.att_damping = self._layer_list(cfg.get("damping_att_by_layer"), self.damping)
        self.ffn_damping = self._layer_list(cfg.get("damping_ffn_by_layer"), self.damping)
        self.att_emergency = self._layer_list(cfg.get("emergency_att_by_layer"), self.emergency)
        self.ffn_emergency = self._layer_list(cfg.get("emergency_ffn_by_layer"), self.emergency)
        self.att_offsets = [0.0] * n_layers
        self.ffn_offsets = [0.0] * n_layers
        self._ema_att: list[float | None] = [None] * n_layers
        self._ema_ffn: list[float | None] = [None] * n_layers
        self._cooldown_remaining = 0
        self._emergency_streak = 0

    def _layer_list(self, value, default: float) -> list[float]:
        if value is None:
            return [default] * self.n_layers
        if isinstance(value, (int, float)):
            return [float(value)] * self.n_layers
        if isinstance(value, list) and len(value) == self.n_layers:
            return [float(v) for v in value]
        raise ValueError(f"Expected scalar or list of {self.n_layers} values, got {value!r}")

    def observe(self, ratios: dict[int, dict[str, float]]) -> HomeostasisDecision:
        max_component = 0.0
        deep_ffn_max = 0.0
        global_sum = 0.0
        n_components = self.n_layers * 2
        any_warning = False
        any_damping = False
        any_emergency = False
        max_growth = 0.0
        growth_warning = False
        growth_damping = False

        for i in range(self.n_layers):
            att = float(ratios.get(i, {}).get("att", 0.0))
            ffn = float(ratios.get(i, {}).get("ffn", 0.0))
            prev_att = self._ema_att[i] if self._ema_att[i] is not None else att
            prev_ffn = self._ema_ffn[i] if self._ema_ffn[i] is not None else ffn
            att_growth = att - prev_att
            ffn_growth = ffn - prev_ffn
            max_growth = max(max_growth, att_growth, ffn_growth)
            growth_warning = (
                growth_warning
                or att_growth > self.growth_warning
                or ffn_growth > self.growth_warning
            )
            growth_damping = (
                growth_damping
                or att_growth > self.growth_damping
                or ffn_growth > self.growth_damping
                or (att > self.growth_damping_rate and att_growth > self.growth_warning)
                or (ffn > self.growth_damping_rate and ffn_growth > self.growth_warning)
            )
            self._ema_att[i] = self.ema_decay * prev_att + (1.0 - self.ema_decay) * att
            self._ema_ffn[i] = self.ema_decay * prev_ffn + (1.0 - self.ema_decay) * ffn

            global_sum += att + ffn
            max_component = max(max_component, att, ffn)
            if i >= max(0, self.n_layers - 2):
                deep_ffn_max = max(deep_ffn_max, ffn)
            any_warning = any_warning or att > self.att_warning[i] or ffn > self.ffn_warning[i]
            any_damping = any_damping or att > self.att_damping[i] or ffn > self.ffn_damping[i]
            any_emergency = any_emergency or att > self.att_emergency[i] or ffn > self.ffn_emergency[i]

            self.att_offsets[i] *= self.offset_decay
            self.ffn_offsets[i] *= self.offset_decay
            if att > self.att_targets[i]:
                self.att_offsets[i] += self.offset_gain * (att - self.att_targets[i])
            if ffn > self.ffn_targets[i]:
                self.ffn_offsets[i] += self.offset_gain * (ffn - self.ffn_targets[i])
            self.att_offsets[i] = min(self.max_offset, self.att_offsets[i])
            self.ffn_offsets[i] = min(self.max_offset, self.ffn_offsets[i])

        global_active = global_sum / max(n_components, 1)
        status = "normal"
        lr_multiplier = 1.0
        skip_update = False
        should_stop = False
        reason = ""
        if self._cooldown_remaining > 0:
            self._cooldown_remaining -= 1
            status = "cooldown"
            lr_multiplier = self.cooldown_lr_multiplier

        deep_emergency = deep_ffn_max > self.deep_ffn_emergency
        global_emergency = global_active > self.global_emergency
        any_overheat = max_component > self.overheat
        if any_overheat and not (any_emergency or deep_emergency or global_emergency):
            status = "overheat_damping"
            lr_multiplier = min(lr_multiplier, self.overheat_lr_multiplier)
            self._emergency_streak = 0
            reason = (
                f"firing overheat: max={max_component:.2%}, "
                f"deep_ffn={deep_ffn_max:.2%}, global={global_active:.2%}, "
                f"growth={max_growth:.2%}"
            )
        elif any_emergency or deep_emergency or global_emergency:
            self._emergency_streak += 1
            status = "emergency_skip"
            lr_multiplier = 0.0
            skip_update = True
            self._cooldown_remaining = self.cooldown_on_emergency
            reason = (
                f"firing emergency: max={max_component:.2%}, "
                f"deep_ffn={deep_ffn_max:.2%}, global={global_active:.2%}"
            )
            if (
                self._emergency_streak >= self.hard_stop_repeats
                or deep_ffn_max > self.deep_ffn_hard_stop
            ):
                status = "hard_stop"
                should_stop = True
        else:
            self._emergency_streak = 0
            if any_damping or growth_damping or deep_ffn_max > self.deep_ffn_damping:
                status = "damping"
                lr_multiplier = min(lr_multiplier, 0.25)
                reason = (
                    f"firing damping: max={max_component:.2%}, "
                    f"deep_ffn={deep_ffn_max:.2%}, global={global_active:.2%}, "
                    f"growth={max_growth:.2%}"
                )
            elif any_warning or growth_warning or global_active > self.global_warning:
                status = "warning"
                lr_multiplier = min(lr_multiplier, 0.5)
                reason = (
                    f"firing warning: max={max_component:.2%}, "
                    f"global={global_active:.2%}, growth={max_growth:.2%}"
                )

        return HomeostasisDecision(
            status=status,
            lr_multiplier=lr_multiplier,
            skip_update=skip_update,
            should_stop=should_stop,
            reason=reason,
            max_component=max_component,
            deep_ffn_max=deep_ffn_max,
            global_active=global_active,
            max_growth=max_growth,
            cooldown_steps=self._cooldown_remaining,
            att_offsets=list(self.att_offsets),
            ffn_offsets=list(self.ffn_offsets),
        )
