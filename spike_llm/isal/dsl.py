"""
Dynamic Spike List (DSL) — MLX native.

Danh sách ID neurons đang active, trích xuất trực tiếp từ spike vectors.
Dùng sort-based extraction vì MLX không hỗ trợ boolean indexing hay argwhere.

KHÔNG dùng NumPy.

Ref: idea.md §2 Tầng 2 — Dynamic Spike List
"""

from __future__ import annotations

import mlx.core as mx


def _nonzero_indices(mask: mx.array) -> mx.array:
    """
    Tìm indices của phần tử True trong mask 1-D.

    MLX không có argwhere hay boolean indexing, nên dùng
    sort-based approach: tag valid indices, sort, slice.

    Parameters
    ----------
    mask : mx.array, dtype bool hoặc float, shape (N,)

    Returns
    -------
    mx.array, dtype int32
        Indices where mask is True/nonzero. Sorted ascending.
    """
    n = mask.shape[0]
    indices = mx.arange(n, dtype=mx.int32)
    bool_mask = mask.astype(mx.bool_)

    # Active indices giữ giá trị, inactive → sentinel (n, lớn hơn mọi valid index)
    tagged = mx.where(bool_mask, indices, mx.array(n, dtype=mx.int32))
    sorted_tagged = mx.sort(tagged)

    # Đếm active
    n_active = mx.sum(bool_mask.astype(mx.int32))
    mx.eval(n_active)
    count = n_active.item()

    if count == 0:
        return mx.array([], dtype=mx.int32)

    result = sorted_tagged[:count]
    mx.eval(result)
    return result


class DynamicSpikeList:
    """
    Danh sách neurons đang active trong 1 timestep.

    Tích lũy spike IDs từ nhiều layer (mỗi layer có offset riêng).
    """

    def __init__(self) -> None:
        self.active_ids: mx.array = mx.array([], dtype=mx.int32)
        self._count: int = 0

    def clear(self) -> None:
        """Reset cho timestep mới."""
        self.active_ids = mx.array([], dtype=mx.int32)
        self._count = 0

    def add_from_spikes(self, offset: int, spike_vector: mx.array) -> None:
        """
        Thêm IDs của neurons active từ spike vector của 1 layer.

        Parameters
        ----------
        offset : int
            Neuron ID offset cho layer này.
        spike_vector : mx.array, shape (D,)
            Binary spike output (0.0 hoặc 1.0) từ ALIF.
        """
        local_ids = _nonzero_indices(spike_vector > 0.5)

        if local_ids.size == 0:
            return

        # Chuyển sang global IDs
        global_ids = local_ids + offset

        # Append vào danh sách tích lũy
        if self.active_ids.size == 0:
            self.active_ids = global_ids
        else:
            self.active_ids = mx.concatenate([self.active_ids, global_ids])

        mx.eval(self.active_ids)
        self._count = self.active_ids.size

    @property
    def count(self) -> int:
        """Số neurons đang active."""
        return self._count

    def get_local_ids(self, offset: int, dim: int) -> mx.array:
        """
        Lấy local IDs (0-based) cho 1 layer cụ thể.

        Parameters
        ----------
        offset : int
            Neuron ID offset cho layer.
        dim : int
            Kích thước layer (D).

        Returns
        -------
        mx.array
            Local indices (0 to dim-1) của neurons active trong layer này.
        """
        if self._count == 0:
            return mx.array([], dtype=mx.int32)

        # Filter: offset <= id < offset + dim
        mask = (self.active_ids >= offset) & (self.active_ids < offset + dim)
        layer_global_ids = _nonzero_indices(mask)

        if layer_global_ids.size == 0:
            return mx.array([], dtype=mx.int32)

        # Map filtered indices back to actual IDs, then subtract offset
        local = self.active_ids[layer_global_ids] - offset
        mx.eval(local)
        return local
