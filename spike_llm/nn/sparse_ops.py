"""
Gather-Scatter sparse ops + Dense Fallback — MLX native.

Pipeline:
  1. CPU đọc DSL → danh sách K neurons active
  2. CPU gather K dòng/cột từ weight matrix → sub-matrix dày (K×D hoặc D×K)
  3. GPU/AMX: dense matmul trên sub-matrix → 100% throughput
  4. CPU scatter kết quả về đúng vị trí trong output vector

Dense Fallback:
  Nếu sparsity < DENSE_FALLBACK_THRESHOLD (90%), bypass sparse path
  và chạy dense matmul truyền thống. Lý do: khi mạng chưa đủ thưa,
  indexing overhead > compute savings.

KHÔNG dùng NumPy.

Ref: plan.md Phase A — A3, idea.md §6
"""

from __future__ import annotations

import mlx.core as mx


# Cờ logic: chỉ kích hoạt sparse khi mạng đã thưa đủ
DENSE_FALLBACK_THRESHOLD = 0.90


def sparse_matmul_input(
    weight: mx.array,
    x: mx.array,
    active_input_ids: mx.array,
) -> mx.array:
    """
    Sparse matmul trên input dimension.

    Chỉ lấy cột tương ứng active inputs từ weight matrix,
    rồi nhân với sub-vector active.

    Parameters
    ----------
    weight : mx.array, shape (D_out, D_in)
    x : mx.array, shape (D_in,)
    active_input_ids : mx.array, dtype int32
        Indices của inputs đang active.

    Returns
    -------
    mx.array, shape (D_out,)
        y = W[:, active] @ x[active]
    """
    # Gather: chỉ lấy cột active
    W_sub = weight[:, active_input_ids]   # (D_out, K)
    x_sub = x[active_input_ids]           # (K,)
    # Dense matmul trên sub-matrix
    return mx.matmul(W_sub, x_sub)        # (D_out,)


def sparse_matmul_output(
    weight: mx.array,
    x: mx.array,
    active_output_ids: mx.array,
    output_dim: int,
) -> mx.array:
    """
    Sparse matmul trên output dimension.

    Chỉ tính output cho neurons active (gather rows).

    Parameters
    ----------
    weight : mx.array, shape (D_out, D_in)
    x : mx.array, shape (D_in,)
    active_output_ids : mx.array, dtype int32
        Indices của outputs cần tính.
    output_dim : int
        Kích thước output đầy đủ (D_out).

    Returns
    -------
    mx.array, shape (D_out,)
        y[active] = W[active, :] @ x, y[inactive] = 0
    """
    # Gather: chỉ lấy dòng active
    W_sub = weight[active_output_ids]     # (K, D_in)
    y_sub = mx.matmul(W_sub, x)           # (K,)

    # Scatter: đặt kết quả vào đúng vị trí
    y = mx.zeros((output_dim,), dtype=y_sub.dtype)
    # MLX không hỗ trợ y[active_output_ids] = y_sub trực tiếp
    # Dùng scatter_add hoặc at[].add() equivalent
    y = y.at[active_output_ids].add(y_sub)
    return y


def sparse_forward(
    weight: mx.array,
    x: mx.array,
    active_ids: mx.array | None,
    sparsity: float,
    dim: str = "input",
) -> mx.array:
    """
    Forward pass thông minh: sparse hoặc dense tuỳ sparsity.

    Parameters
    ----------
    weight : mx.array, shape (D_out, D_in)
    x : mx.array, shape (D_in,) hoặc (D_out,) tuỳ dim
    active_ids : mx.array | None
        Indices của neurons active. None → dense fallback.
    sparsity : float
        Tỷ lệ neurons im lặng (0.0 = tất cả active, 1.0 = tất cả im).
    dim : str
        "input" → gather columns, "output" → gather rows.

    Returns
    -------
    mx.array
        Kết quả matmul.
    """
    # Dense fallback conditions:
    # 1. Sparsity chưa đủ cao
    # 2. Không có active_ids
    # 3. active_ids rỗng hoặc quá nhiều (không tiết kiệm)
    if (
        sparsity < DENSE_FALLBACK_THRESHOLD
        or active_ids is None
        or active_ids.size == 0
    ):
        return mx.matmul(weight, x)

    if dim == "input":
        return sparse_matmul_input(weight, x, active_ids)
    elif dim == "output":
        return sparse_matmul_output(weight, x, active_ids, weight.shape[0])
    else:
        raise ValueError(f"dim must be 'input' or 'output', got '{dim}'")


def get_fallback_mode(sparsity: float) -> str:
    """Trả về mode hiện tại cho logging/debug."""
    if sparsity < DENSE_FALLBACK_THRESHOLD:
        return "dense"
    return "sparse"
