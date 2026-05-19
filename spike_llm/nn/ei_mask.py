"""
Excitatory / Inhibitory mask — MLX native.

Tỷ lệ vàng sinh học: 80% excitatory (+1), 20% inhibitory (-1).
Áp dụng bằng element-wise multiply sau ALIF output.

Ref: idea.md §4.1 — Cấu hình Cấu trúc Cứng (E/I Balance)
"""

from __future__ import annotations

import mlx.core as mx


def _distributed_ei_pattern(group_size: int, n_inhibitory: int) -> list[float]:
    """Build a local E/I pattern with inhibitory slots spread across the group."""
    if n_inhibitory <= 0:
        return [1.0] * group_size
    n_inhibitory = min(n_inhibitory, group_size)
    inhibitory_slots = {
        min(group_size - 1, int(round((k + 0.5) * group_size / n_inhibitory)) - 1)
        for k in range(n_inhibitory)
    }
    while len(inhibitory_slots) < n_inhibitory:
        for idx in range(group_size - 1, -1, -1):
            inhibitory_slots.add(idx)
            if len(inhibitory_slots) == n_inhibitory:
                break
    return [-1.0 if i in inhibitory_slots else 1.0 for i in range(group_size)]


class EIMask:
    """
    Excitatory/Inhibitory mask.

    Parameters
    ----------
    dim : int
        Kích thước vector (D).
    inhibitory_ratio : float
        Tỷ lệ neurons ức chế. Mặc định 0.2 (20%).
    """

    def __init__(
        self,
        dim: int,
        inhibitory_ratio: float = 0.2,
        *,
        group_size: int | None = None,
    ) -> None:
        self.dim = dim
        self.inhibitory_ratio = inhibitory_ratio
        self.group_size = int(group_size) if group_size else None

        if self.group_size and self.group_size > 0:
            if dim % self.group_size != 0:
                raise ValueError("E/I group_size must divide dim")
            n_inh_group = int(round(self.group_size * inhibitory_ratio))
            pattern = _distributed_ei_pattern(self.group_size, n_inh_group)
            self.mask = mx.array(pattern * (dim // self.group_size), dtype=mx.float32)
            self._n_inhibitory = n_inh_group * (dim // self.group_size)
        else:
            n_inh = int(dim * inhibitory_ratio)
            n_exc = dim - n_inh
            # Legacy global mask: [+1, ..., +1, -1, ..., -1]
            self.mask = mx.concatenate([
                mx.ones((n_exc,), dtype=mx.float32),
                mx.full((n_inh,), -1.0, dtype=mx.float32),
            ])
            self._n_inhibitory = n_inh

    def __call__(self, x: mx.array) -> mx.array:
        """Áp dụng E/I mask: excitatory giữ nguyên sign, inhibitory đảo sign."""
        return x * self.mask.astype(x.dtype)

    def signed_with_ceiling(
        self,
        spikes: mx.array,
        *,
        gain: float = 1.0,
        active_ceiling: float | None = None,
    ) -> mx.array:
        """
        Apply E/I sign and a global inhibition ceiling.

        The 80/20 sign split alone does not stop a burst after neurons have
        fired. This ceiling scales the residual current when population
        activity exceeds a component-specific biological budget.
        """
        signed = self(spikes) * gain
        if active_ceiling is None or active_ceiling <= 0.0:
            return signed

        active_rate = mx.mean(spikes.astype(mx.float32), axis=-1, keepdims=True)
        ceiling = mx.array(active_ceiling, dtype=active_rate.dtype)
        scale = mx.minimum(1.0, ceiling / (active_rate + 1e-6))
        return signed * scale.astype(signed.dtype)

    @property
    def n_excitatory(self) -> int:
        return self.dim - self._n_inhibitory

    @property
    def n_inhibitory(self) -> int:
        return self._n_inhibitory


class LocalLateralInhibition:
    """
    Stateful local inhibition trace over small hidden-dimension neighborhoods.

    The fixed E/I sign mask makes inhibitory neurons subtractive, but it does
    not by itself create the biological "a nearby firing population suppresses
    its neighborhood next" effect. This object tracks recent firing per local
    group and converts excess activity into a temporary threshold offset.
    The trace is an exponential moving average, not an unbounded integral, so
    it behaves like a local activity-dependent fatigue variable that recovers
    toward rest when the group stops firing.
    """

    def __init__(
        self,
        dim: int,
        *,
        group_size: int = 32,
        target_rate: float = 0.03,
        trace_decay: float = 0.85,
        inhibitory_trace_decay: float | None = None,
        fatigue_trace_decay: float | None = None,
        ei_mask: mx.array | None = None,
        ei_aware: bool = False,
        inhibitory_recruitment_gain: float = 1.0,
        fatigue_gain: float = 0.6,
        fatigue_target_multiplier: float = 1.15,
        threshold_gain: float = 2.0,
        max_threshold_offset: float = 0.30,
        residual_scale_gain: float = 8.0,
        residual_floor: float = 0.35,
    ) -> None:
        if group_size <= 0 or dim % group_size != 0:
            raise ValueError("Local inhibition group_size must be positive and divide dim")
        if trace_decay < 0.0 or trace_decay >= 1.0:
            raise ValueError("Local inhibition trace_decay must be in [0, 1)")
        inhibitory_trace_decay = trace_decay if inhibitory_trace_decay is None else inhibitory_trace_decay
        fatigue_trace_decay = trace_decay if fatigue_trace_decay is None else fatigue_trace_decay
        if inhibitory_trace_decay < 0.0 or inhibitory_trace_decay >= 1.0:
            raise ValueError("Local inhibition inhibitory_trace_decay must be in [0, 1)")
        if fatigue_trace_decay < 0.0 or fatigue_trace_decay >= 1.0:
            raise ValueError("Local inhibition fatigue_trace_decay must be in [0, 1)")
        self.dim = dim
        self.group_size = int(group_size)
        self.n_groups = dim // self.group_size
        self.target_rate = float(target_rate)
        self.trace_decay = float(trace_decay)
        self.inhibitory_trace_decay = float(inhibitory_trace_decay)
        self.fatigue_trace_decay = float(fatigue_trace_decay)
        self.ei_aware = bool(ei_aware)
        self.inhibitory_recruitment_gain = float(inhibitory_recruitment_gain)
        self.fatigue_gain = float(fatigue_gain)
        self.fatigue_target = self.target_rate * float(fatigue_target_multiplier)
        self.threshold_gain = float(threshold_gain)
        self.max_threshold_offset = float(max_threshold_offset)
        self.residual_scale_gain = float(residual_scale_gain)
        self.residual_floor = float(residual_floor)
        self.trace: mx.array | None = None
        self.inhibition_trace: mx.array | None = None
        self.fatigue_trace: mx.array | None = None
        if ei_mask is None:
            ei_mask = mx.ones((dim,), dtype=mx.float32)
        self.ei_mask = ei_mask.astype(mx.float32)
        self._exc_group_count, self._inh_group_count = self._group_ei_counts(self.ei_mask)
        self.last_offset_mean: mx.array | float = 0.0
        self.last_offset_max: mx.array | float = 0.0
        self.last_trace_mean: mx.array | float = 0.0
        self.last_trace_max: mx.array | float = 0.0
        self.last_inhibition_trace_max: mx.array | float = 0.0
        self.last_fatigue_trace_max: mx.array | float = 0.0
        self.last_exc_rate_max: mx.array | float = 0.0
        self.last_inh_rate_max: mx.array | float = 0.0

    def reset_state(self) -> None:
        self.trace = None
        self.inhibition_trace = None
        self.fatigue_trace = None
        self.last_offset_mean = 0.0
        self.last_offset_max = 0.0
        self.last_trace_mean = 0.0
        self.last_trace_max = 0.0
        self.last_inhibition_trace_max = 0.0
        self.last_fatigue_trace_max = 0.0
        self.last_exc_rate_max = 0.0
        self.last_inh_rate_max = 0.0

    def _group_rates(self, spikes: mx.array) -> mx.array:
        spikes_f32 = spikes.astype(mx.float32)
        grouped = mx.reshape(spikes_f32, (*spikes_f32.shape[:-1], self.n_groups, self.group_size))
        return mx.mean(grouped, axis=-1)

    def _group_ei_counts(self, mask: mx.array) -> tuple[mx.array, mx.array]:
        grouped = mx.reshape(mask.astype(mx.float32), (self.n_groups, self.group_size))
        exc = mx.sum((grouped > 0.0).astype(mx.float32), axis=-1)
        inh = mx.sum((grouped < 0.0).astype(mx.float32), axis=-1)
        return mx.maximum(exc, 1.0), mx.maximum(inh, 1.0)

    def _ei_group_rates(self, spikes: mx.array) -> tuple[mx.array, mx.array, mx.array]:
        spikes_f32 = spikes.astype(mx.float32)
        grouped = mx.reshape(spikes_f32, (*spikes_f32.shape[:-1], self.n_groups, self.group_size))
        mask = mx.reshape(self.ei_mask.astype(mx.float32), (self.n_groups, self.group_size))
        exc_mask = (mask > 0.0).astype(mx.float32)
        inh_mask = (mask < 0.0).astype(mx.float32)
        exc_count = self._exc_group_count.astype(spikes_f32.dtype)
        inh_count = self._inh_group_count.astype(spikes_f32.dtype)
        exc_rate = mx.sum(grouped * exc_mask, axis=-1) / exc_count
        inh_rate = mx.sum(grouped * inh_mask, axis=-1) / inh_count
        pop_rate = mx.mean(grouped, axis=-1)
        return exc_rate, inh_rate, pop_rate

    def _ensure_trace(self, like: mx.array) -> None:
        shape = (*like.shape[:-1], self.n_groups)
        if self.trace is None or self.trace.shape != shape:
            self.trace = mx.zeros(shape, dtype=mx.float32)
        if self.inhibition_trace is None or self.inhibition_trace.shape != shape:
            self.inhibition_trace = mx.zeros(shape, dtype=mx.float32)
        if self.fatigue_trace is None or self.fatigue_trace.shape != shape:
            self.fatigue_trace = mx.zeros(shape, dtype=mx.float32)

    def threshold_offset_for(self, x: mx.array) -> mx.array:
        """Return broadcast threshold offset for the current timestep."""
        self._ensure_trace(x)
        assert self.trace is not None
        if self.ei_aware:
            assert self.inhibition_trace is not None
            assert self.fatigue_trace is not None
            fast_term = mx.maximum(self.inhibition_trace - self.target_rate, 0.0)
            slow_term = self.fatigue_gain * mx.maximum(self.fatigue_trace - self.fatigue_target, 0.0)
            excess = fast_term + slow_term
        else:
            excess = mx.maximum(self.trace - self.target_rate, 0.0)
        offset_group = mx.minimum(excess * self.threshold_gain, self.max_threshold_offset)
        offset = mx.repeat(offset_group, self.group_size, axis=-1)
        self.last_offset_mean = mx.stop_gradient(mx.mean(offset_group))
        self.last_offset_max = mx.stop_gradient(mx.max(offset_group))
        return mx.stop_gradient(offset)

    def apply_and_update(self, signed_current: mx.array, spikes: mx.array) -> mx.array:
        """
        Scale residual current for overactive groups, then update inhibition trace.

        Same-step residual scaling is fast seizure damping. The trace update
        drives next-step threshold increase, which is the slower refractory-like
        neighborhood effect.
        """
        self._ensure_trace(spikes)
        assert self.trace is not None
        if self.ei_aware:
            assert self.inhibition_trace is not None
            assert self.fatigue_trace is not None
            exc_rate, inh_rate, group_rates = self._ei_group_rates(spikes)
            exc_excess = mx.maximum(exc_rate - self.target_rate, 0.0)
            pop_excess = mx.maximum(group_rates - self.target_rate, 0.0)
            recruited_inhibition = mx.clip(
                inh_rate + self.inhibitory_recruitment_gain * exc_excess,
                0.0,
                1.0,
            )
            pressure = 0.70 * exc_excess + 0.30 * pop_excess
            self.inhibition_trace = mx.stop_gradient(
                self.inhibition_trace * self.inhibitory_trace_decay
                + (1.0 - self.inhibitory_trace_decay) * recruited_inhibition
            )
            self.fatigue_trace = mx.stop_gradient(
                self.fatigue_trace * self.fatigue_trace_decay
                + (1.0 - self.fatigue_trace_decay) * group_rates
            )
            self.trace = mx.stop_gradient(mx.maximum(self.inhibition_trace, self.fatigue_trace))
            self.last_inhibition_trace_max = mx.stop_gradient(mx.max(self.inhibition_trace))
            self.last_fatigue_trace_max = mx.stop_gradient(mx.max(self.fatigue_trace))
            self.last_exc_rate_max = mx.stop_gradient(mx.max(exc_rate))
            self.last_inh_rate_max = mx.stop_gradient(mx.max(inh_rate))
        else:
            group_rates = self._group_rates(spikes)
            pressure = mx.maximum(group_rates - self.target_rate, 0.0)
            self.trace = mx.stop_gradient(
                self.trace * self.trace_decay + (1.0 - self.trace_decay) * group_rates
            )
            self.last_inhibition_trace_max = mx.stop_gradient(mx.max(self.trace))
            self.last_fatigue_trace_max = mx.stop_gradient(mx.max(self.trace))
            self.last_exc_rate_max = mx.stop_gradient(mx.max(group_rates))
            self.last_inh_rate_max = mx.array(0.0, dtype=mx.float32)
        denom = self.target_rate + 1e-6
        scale_group = 1.0 / (1.0 + self.residual_scale_gain * pressure / denom)
        scale_group = mx.maximum(scale_group, self.residual_floor)
        scale = mx.stop_gradient(mx.repeat(scale_group, self.group_size, axis=-1))
        self.last_trace_mean = mx.stop_gradient(mx.mean(self.trace))
        self.last_trace_max = mx.stop_gradient(mx.max(self.trace))
        return signed_current * scale.astype(signed_current.dtype)
