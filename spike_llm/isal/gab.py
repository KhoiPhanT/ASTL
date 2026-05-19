"""
Global Activation Bitset (GAB) — MLX native.

Mảng bit 0/1 đại diện cho trạng thái bắn xung của toàn bộ N neurons.
Mỗi byte (uint8) chứa 8 neurons.

KHÔNG dùng NumPy — tránh memory sync bottleneck trên Unified Memory.
Toàn bộ ops dùng MLX bitwise + integer arithmetic.

Ref: idea.md §2 Tầng 1 — Global Activation Bitset
"""

from __future__ import annotations

import mlx.core as mx


class GlobalActivationBitset:
    """
    Bitset toàn cục — theo dõi neuron nào đang active.

    Parameters
    ----------
    n_neurons : int
        Tổng số neurons trong mạng.
    """

    def __init__(self, n_neurons: int) -> None:
        self.n_neurons = n_neurons
        self._n_bytes = (n_neurons + 7) // 8  # ceil division
        self.bits = mx.zeros((self._n_bytes,), dtype=mx.uint8)

        # Lookup table cho popcount — đếm bit trong 1 byte
        # popcount_lut[i] = number of 1-bits in byte i
        self._popcount_lut = mx.array(
            [bin(i).count("1") for i in range(256)], dtype=mx.int32
        )

    def clear(self) -> None:
        """Reset toàn bộ bitset về 0. Gọi mỗi đầu timestep."""
        self.bits = mx.zeros((self._n_bytes,), dtype=mx.uint8)

    def set_region(self, offset: int, spike_vector: mx.array) -> None:
        """
        Cập nhật vùng bitset từ spike vector (0/1) của 1 layer.

        Parameters
        ----------
        offset : int
            Vị trí bit bắt đầu (neuron index) cho layer này.
        spike_vector : mx.array, shape (D,)
            Binary spike output từ ALIF (0.0 hoặc 1.0).
        """
        D = spike_vector.shape[0]

        # Chuyển spike float (0.0/1.0) → uint8 (0/1)
        spike_bits = spike_vector.astype(mx.uint8)

        # Pack 8 bits vào 1 byte
        n_full_bytes = D // 8
        remainder = D % 8

        if n_full_bytes > 0:
            # Reshape thành (n_full_bytes, 8) rồi pack
            full = spike_bits[:n_full_bytes * 8].reshape(n_full_bytes, 8)
            # Bit weights: [128, 64, 32, 16, 8, 4, 2, 1] (MSB first)
            bit_weights = mx.array([128, 64, 32, 16, 8, 4, 2, 1], dtype=mx.uint8)
            packed = (full * bit_weights).sum(axis=1).astype(mx.uint8)

            byte_offset = offset // 8
            # Cập nhật bitset — OR để merge (nhiều layer ghi vào cùng bitset)
            self.bits = mx.concatenate([
                self.bits[:byte_offset],
                self.bits[byte_offset:byte_offset + n_full_bytes] | packed,
                self.bits[byte_offset + n_full_bytes:],
            ])

        if remainder > 0:
            # Xử lý phần dư (< 8 bits)
            tail = spike_bits[n_full_bytes * 8:]
            padded = mx.concatenate([tail, mx.zeros((8 - remainder,), dtype=mx.uint8)])
            bit_weights = mx.array([128, 64, 32, 16, 8, 4, 2, 1], dtype=mx.uint8)
            packed_tail = (padded * bit_weights).sum().astype(mx.uint8).reshape(1)

            byte_idx = offset // 8 + n_full_bytes
            if byte_idx < self._n_bytes:
                self.bits = mx.concatenate([
                    self.bits[:byte_idx],
                    (self.bits[byte_idx:byte_idx + 1] | packed_tail),
                    self.bits[byte_idx + 1:],
                ])

    def get_active_count(self) -> int:
        """Đếm nhanh số neurons active bằng popcount lookup."""
        counts = self._popcount_lut[self.bits.astype(mx.int32)]
        total = mx.sum(counts)
        mx.eval(total)
        return total.item()

    def get_sparsity(self) -> float:
        """Tỷ lệ neurons KHÔNG active (0 = tất cả active, 1 = tất cả im lặng)."""
        active = self.get_active_count()
        return 1.0 - active / self.n_neurons

    def to_dense_mask(self) -> mx.array:
        """
        Unpack bitset thành dense boolean vector (n_neurons,).
        Chỉ dùng cho debug/visualization — KHÔNG dùng trong hot path.
        """
        # Unpack mỗi byte thành 8 bits
        bit_weights = mx.array([128, 64, 32, 16, 8, 4, 2, 1], dtype=mx.uint8)
        # (n_bytes, 1) & (1, 8) → (n_bytes, 8)
        expanded = self.bits.reshape(-1, 1)
        unpacked = ((expanded & bit_weights.reshape(1, 8)) > 0).astype(mx.float32)
        flat = unpacked.reshape(-1)
        return flat[:self.n_neurons]
