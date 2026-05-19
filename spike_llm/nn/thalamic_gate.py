"""
Thalamic Gate — Bộ điều khiển vòng lặp hồi quy thích ứng. MLX native.

Phase A: Convergence check (ε = biến thiên output).
  - max_passes = 4 KHÓA CỨNG
  - Dừng khi ε ≤ threshold (output ổn định → phun chữ)
  - Tokens dễ dừng pass 1-2, tokens khó dùng 3-4

Phase C placeholders:
  - is_garbage(): phát hiện input rác (return False)
  - should_learn(): khóa STDP/SSE khi rác (return True)

KHÔNG dùng NumPy.

Ref: plan.md Phase A — A4, idea.md §4.2
"""

from __future__ import annotations

import mlx.core as mx


class ThalamicGate:
    """
    Cổng Đồi Thị — quyết định lặp hay phun chữ.

    Parameters
    ----------
    threshold : float
        Ngưỡng hội tụ epsilon. Nếu ε ≤ threshold → dừng, output.
        Mặc định 0.05.
    max_passes : int
        Số lần lặp tối đa. KHÓA CỨNG = 4.
    """

    def __init__(
        self,
        threshold: float = 0.05,
        max_passes: int = 4,
    ) -> None:
        self.threshold = threshold
        self.max_passes = max_passes  # KHÓA CỨNG — không cho override > 4

        # Clamp max_passes
        if self.max_passes > 4:
            self.max_passes = 4

        # Metrics logging
        self._pass_counts: list[int] = []
        self._epsilon_history: list[list[float]] = []

    def should_continue(
        self,
        x_current: mx.array,
        x_previous: mx.array,
        pass_count: int,
    ) -> bool:
        """
        Quyết định có lặp thêm không.

        Parameters
        ----------
        x_current : mx.array
            Output Layer 6 lần này.
        x_previous : mx.array
            Output Layer 6 lần trước.
        pass_count : int
            Số pass đã chạy (0-based).

        Returns
        -------
        bool
            True → lặp thêm, False → dừng, phun chữ.
        """
        # Hard stop — không lặp vô hạn
        if pass_count >= self.max_passes - 1:
            return False

        # Biến thiên sai số dự đoán tương đối
        delta = mx.sqrt(mx.sum(mx.square(x_current - x_previous)))
        norm = mx.sqrt(mx.sum(mx.square(x_current))) + 1e-8
        epsilon = delta / norm
        mx.eval(epsilon)
        eps_val = epsilon.item()

        # Log epsilon cho debug
        if len(self._epsilon_history) <= len(self._pass_counts):
            self._epsilon_history.append([])
        self._epsilon_history[-1].append(eps_val)

        return eps_val > self.threshold

    def record_pass_count(self, count: int) -> None:
        """Ghi lại số passes thực tế cho 1 token."""
        self._pass_counts.append(count)

    def avg_passes(self) -> float:
        """Trung bình bao nhiêu pass/token."""
        if not self._pass_counts:
            return 0.0
        return sum(self._pass_counts) / len(self._pass_counts)

    def pass_distribution(self) -> dict[int, int]:
        """Phân bố số passes: {1: count, 2: count, ...}."""
        dist: dict[int, int] = {}
        for p in self._pass_counts:
            dist[p] = dist.get(p, 0) + 1
        return dist

    def reset_metrics(self) -> None:
        """Reset metrics. Gọi khi bắt đầu epoch mới."""
        self._pass_counts.clear()
        self._epsilon_history.clear()

    # ─── Phase C placeholders ───────────────────────────────────────

    def is_garbage(self, x: mx.array) -> bool:
        """
        [Phase C] Phát hiện input rác.

        TODO: Entropy check — nếu spike distribution gần uniform → vô nghĩa.
        TODO: Activation norm check — quá thấp → không có tín hiệu.
        """
        return False  # Phase A: assume all input is valid

    def should_learn(self) -> bool:
        """
        [Phase C] Quyết định có cho phép SSE/STDP học từ timestep này không.

        TODO: Nếu is_garbage() → return False → khóa STDP.
        """
        return True  # Phase A: always learn
