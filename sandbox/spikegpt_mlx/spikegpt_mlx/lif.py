"""LIFNode single-step — khớp SpikingJelly clock_driven (infer, Sigmoid surrogate → heaviside)."""

from __future__ import annotations

import mlx.core as mx


class LIFNodeMLX:
  """Mặc định: tau=2, decay_input=True, v_threshold=1, v_reset=0."""

  def __init__(
      self,
      *,
      tau: float = 2.0,
      decay_input: bool = True,
      v_threshold: float = 1.0,
      v_reset: float = 0.0,
  ) -> None:
      self.tau = tau
      self.decay_input = decay_input
      self.v_threshold = v_threshold
      self.v_reset = v_reset
      self.v: mx.array | None = None

  def reset_state(self) -> None:
      self.v = None

  def _init_v(self, x: mx.array) -> mx.array:
      return mx.zeros_like(x)

  def neuronal_charge(self, x: mx.array) -> None:
      if self.v is None:
          self.v = self._init_v(x)
      if self.decay_input:
          if self.v_reset == 0.0:
              self.v = self.v + (x - self.v) / self.tau
          else:
              self.v = self.v + (x - (self.v - self.v_reset)) / self.tau
      elif self.v_reset == 0.0:
          self.v = self.v * (1.0 - 1.0 / self.tau) + x
      else:
          self.v = self.v - (self.v - self.v_reset) / self.tau + x

  def neuronal_fire(self) -> mx.array:
      assert self.v is not None
      return (self.v >= self.v_threshold).astype(mx.float32)

  def neuronal_reset(self, spike: mx.array) -> None:
      assert self.v is not None
      self.v = (1.0 - spike) * self.v + spike * self.v_reset

  def __call__(self, x: mx.array) -> mx.array:
      self.neuronal_charge(x)
      spike = self.neuronal_fire()
      self.neuronal_reset(spike)
      return spike
