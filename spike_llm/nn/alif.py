"""
Adaptive Leaky Integrate-and-Fire (ALIF) neuron — MLX native.

Mở rộng từ LIF chuẩn (sandbox/spikegpt_mlx/lif.py) với ngưỡng thích ứng:
  - Khi neuron bắn liên tục → V_th tăng → neuron "mệt mỏi"
  - Khi nghỉ → V_th giảm dần về V_th_base
  - Tham số tau_rho và beta_adapt đủ gắt để Thalamic Gate hội tụ ≤4 passes

Ref: idea.md §4.2 — Ngưỡng thích ứng nơ-ron ALIF
"""

from __future__ import annotations

import mlx.core as mx


class ALIFNeuron:
    """
    Adaptive LIF neuron — single-step, stateful.

    Parameters
    ----------
    tau : float
        Membrane time constant (leak factor). Mặc định 2.0.
    tau_rho : float
        Adaptation cooling time constant. Nhỏ hơn → hạ nhiệt nhanh hơn.
        Mặc định 20.0 — đủ gắt cho Thalamic Gate.
    beta_adapt : float
        Threshold increase per spike. Lớn hơn → mệt nhanh hơn.
        Mặc định 0.3 — ép sụt điện thế sau 2-3 pass.
    v_threshold_base : float
        Ngưỡng cơ sở (V_th0). Mặc định 1.0.
    v_reset : float
        Điện thế reset sau khi bắn. Mặc định 0.0.
    decay_input : bool
        Nếu True, input được decay cùng membrane. Mặc định True (khớp SpikingJelly).
    refractory_steps : int
        Số timestep neuron bị khóa sau khi bắn. Đây là refractory tuyệt đối,
        bổ sung cho adaptation threshold mềm.
    """

    def __init__(
        self,
        *,
        tau: float = 2.0,
        tau_rho: float = 20.0,
        beta_adapt: float = 0.3,
        v_threshold_base: float = 1.0,
        v_reset: float = 0.0,
        decay_input: bool = True,
        refractory_steps: int = 0,
    ) -> None:
        self.tau = tau
        self.tau_rho = tau_rho
        self.beta_adapt = beta_adapt
        self.v_threshold_base = v_threshold_base
        self.v_reset = v_reset
        self.decay_input = decay_input
        self.refractory_steps = int(refractory_steps)

        # Stateful tensors — initialized lazily on first call
        self.v: mx.array | None = None      # membrane potential
        self.rho: mx.array | None = None     # adaptive threshold increment
        self.last_spike: mx.array | None = None
        self.refractory_count: mx.array | None = None
        self.homeostatic_offset: float = 0.0

    def reset_state(self) -> None:
        """Reset toàn bộ state. Gọi khi bắt đầu sequence mới."""
        self.v = None
        self.rho = None
        self.last_spike = None
        self.refractory_count = None

    def set_homeostatic_offset(self, offset: float) -> None:
        """Set non-trainable threshold offset from the homeostatic controller."""
        self.homeostatic_offset = float(offset)

    @property
    def v_threshold(self) -> mx.array:
        """Ngưỡng kích hoạt hiện tại: V_th(t) = V_th0 + rho(t) (Đã bảo vệ Type Safety)."""
        if self.rho is None:
            return mx.array(self.v_threshold_base, dtype=mx.float32)
        v_th_base_array = mx.array(self.v_threshold_base, dtype=self.rho.dtype)
        offset = mx.array(self.homeostatic_offset, dtype=self.rho.dtype)
        return v_th_base_array + self.rho + offset

    def _init_state(self, x: mx.array) -> None:
        """Khởi tạo state nếu chưa có (lazy init)."""
        if self.v is None:
            self.v = mx.zeros(x.shape, dtype=mx.float32)
        if self.rho is None:
            self.rho = mx.zeros(x.shape, dtype=mx.float32)
        if self.refractory_count is None:
            self.refractory_count = mx.zeros(x.shape, dtype=mx.float32)

    def neuronal_charge(self, x: mx.array) -> None:
        """Tích nạp điện thế màng — giữ nguyên logic LIF gốc."""
        assert self.v is not None
        x = x.astype(self.v.dtype)
        if self.decay_input:
            if self.v_reset == 0.0:
                self.v = self.v + (x - self.v) / self.tau
            else:
                self.v = self.v + (x - (self.v - self.v_reset)) / self.tau
        elif self.v_reset == 0.0:
            self.v = self.v * (1.0 - 1.0 / self.tau) + x
        else:
            self.v = self.v - (self.v - self.v_reset) / self.tau + x

    def _threshold_with_offset(self, threshold_offset: mx.array | None = None) -> mx.array:
        threshold = self.v_threshold
        if threshold_offset is None:
            return threshold
        return threshold + threshold_offset.astype(threshold.dtype)

    def neuronal_fire(self, threshold_offset: mx.array | None = None) -> mx.array:
        """
        Bắn xung nhị phân với Surrogate Gradient.

        Forward: hard threshold (0/1) — giữ tính sparse.
        Backward: fast sigmoid gradient — cho phép gradient chảy qua.

        Kỹ thuật: Straight-Through Estimator (STE).
          spike = Heaviside(v - V_th)     (forward)
          d_spike/d_v ≈ sigmoid'(α(v-V_th))  (backward)

        Ref: Neftci et al. "Surrogate Gradient Learning in SNNs" (2019)
        """
        assert self.v is not None
        assert self.refractory_count is not None
        # Centered membrane: v - threshold
        v_shifted = self.v - self._threshold_with_offset(threshold_offset)
        can_fire = (self.refractory_count <= 0.0).astype(v_shifted.dtype)

        # Surrogate gradient: smooth sigmoid (α=2.0)
        # Reduced from 10.0 to prevent gradient spikes up to 3e6
        alpha_surr = 2.0
        surrogate = mx.sigmoid(alpha_surr * v_shifted) * can_fire

        # STE: forward = hard spike (0/1), backward = surrogate gradient
        # spike = surrogate + stop_gradient(hard_spike - surrogate)
        hard_spike = (v_shifted >= 0.0).astype(v_shifted.dtype) * can_fire
        spike = surrogate + mx.stop_gradient(hard_spike - surrogate)
        return spike

    def neuronal_reset(self, spike: mx.array) -> None:
        """Reset điện thế của neurons đã bắn."""
        assert self.v is not None
        self.v = (1.0 - spike) * self.v + spike * self.v_reset

    def adaptation_update(self, spike: mx.array) -> None:
        """
        Cập nhật ngưỡng thích ứng:
          rho' = rho * (1 - 1/tau_rho) + beta_adapt * spike

        - Khi bắn (spike=1): rho tăng beta_adapt → V_th tăng → mệt mỏi
        - Khi nghỉ (spike=0): rho suy giảm theo tau_rho → V_th hạ dần
        """
        assert self.rho is not None
        spike = spike.astype(self.rho.dtype)
        self.rho = self.rho * (1.0 - 1.0 / self.tau_rho) + self.beta_adapt * spike

    def refractory_update(self, spike: mx.array) -> None:
        """Update absolute refractory counter after firing decision."""
        if self.refractory_steps <= 0:
            return
        assert self.refractory_count is not None
        spike = spike.astype(self.refractory_count.dtype)
        blocked_next = mx.ones(self.refractory_count.shape, dtype=self.refractory_count.dtype) * float(
            self.refractory_steps
        )
        decayed = mx.maximum(self.refractory_count - 1.0, 0.0)
        self.refractory_count = mx.where(spike > 0.0, blocked_next, decayed)

    def __call__(self, x: mx.array, threshold_offset: mx.array | None = None) -> mx.array:
        """
        Forward 1 timestep.

        Parameters
        ----------
        x : mx.array, shape (D,) hoặc (B, D)
            Input current.

        Returns
        -------
        spike : mx.array, cùng shape với x
            Binary spike output (0 hoặc 1).
        """
        input_dtype = x.dtype
        self._init_state(x)
        self.neuronal_charge(x)
        spike = self.neuronal_fire(threshold_offset)
        self.neuronal_reset(spike)
        self.adaptation_update(spike)
        self.refractory_update(spike)
        self.last_spike = mx.stop_gradient(spike)
        return spike.astype(input_dtype)

    def forward_sequence(self, x_seq: mx.array, threshold_offsets: mx.array | None = None) -> mx.array:
        """
        Forward sequence for training.

        Parameters
        ----------
        x_seq : mx.array, shape (T, D) or (B, T, D)
            Input sequence.

        Returns
        -------
        spike_seq : mx.array, shape (T, D) or (B, T, D)
        """
        self._init_state(x_seq[0] if x_seq.ndim == 2 else x_seq[:, 0])
        T = x_seq.shape[0] if x_seq.ndim == 2 else x_seq.shape[1]
        spikes = []
        for t in range(T):
            x = x_seq[t] if x_seq.ndim == 2 else x_seq[:, t]
            offset = None
            if threshold_offsets is not None:
                offset = threshold_offsets[t] if x_seq.ndim == 2 else threshold_offsets[:, t]
            spike = self(x, threshold_offset=offset)
            spikes.append(spike)
        return mx.stack(spikes, axis=0 if x_seq.ndim == 2 else 1)

    def get_state_dict(self) -> dict[str, mx.array | None]:
        """Trả về state hiện tại (serialize cho snapshot/rollback Phase C)."""
        return {
            "v": self.v,
            "rho": self.rho,
            "last_spike": self.last_spike,
            "refractory_count": self.refractory_count,
        }

    def set_state_dict(self, state: dict[str, mx.array | None]) -> None:
        """Nạp lại state (cho rollback)."""
        self.v = state.get("v")
        self.rho = state.get("rho")
        self.last_spike = state.get("last_spike")
        self.refractory_count = state.get("refractory_count")
