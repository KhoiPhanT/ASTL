"""
Unit tests cho Gather-Scatter + Dense Fallback.

Kiểm tra:
1. sparse_matmul_input: kết quả equiv dense
2. sparse_matmul_output: scatter đúng vị trí
3. sparse_forward: fallback logic, equiv test
4. Không import numpy
5. Benchmark log: dense vs sparse (thông tin, không assert tốc độ)
"""

import time
import mlx.core as mx


# ─── Ràng buộc ──────────────────────────────────────────────────────

def test_no_numpy():
    """sparse_ops không import numpy."""
    import inspect
    from spike_llm.nn import sparse_ops
    source = inspect.getsource(sparse_ops)
    assert "import numpy" not in source, "VI PHẠM: sparse_ops dùng numpy!"
    print("✅ test_no_numpy PASSED")


# ─── Equivalence tests ──────────────────────────────────────────────

def test_sparse_input_equiv_dense():
    """sparse_matmul_input phải cho kết quả giống dense matmul."""
    from spike_llm.nn.sparse_ops import sparse_matmul_input

    D_out, D_in = 64, 32
    W = mx.random.normal((D_out, D_in))
    x = mx.random.normal((D_in,))
    mx.eval(W, x)

    # Dense reference
    y_dense = mx.matmul(W, x)
    mx.eval(y_dense)

    # Sparse: all active → should equal dense
    all_ids = mx.arange(D_in, dtype=mx.int32)
    y_sparse = sparse_matmul_input(W, x, all_ids)
    mx.eval(y_sparse)

    diff = mx.max(mx.abs(y_dense - y_sparse)).item()
    assert diff < 1e-5, f"Equiv test FAIL: max diff = {diff}"
    print(f"✅ test_sparse_input_equiv_dense PASSED (max diff = {diff:.2e})")


def test_sparse_input_partial():
    """sparse_matmul_input với partial active: kết quả phải bằng W[:, active] @ x[active]."""
    from spike_llm.nn.sparse_ops import sparse_matmul_input

    D_out, D_in = 64, 32
    W = mx.random.normal((D_out, D_in))
    x = mx.random.normal((D_in,))
    mx.eval(W, x)

    # Chỉ 8/32 active
    active_ids = mx.array([0, 5, 10, 15, 20, 25, 28, 31], dtype=mx.int32)

    y_sparse = sparse_matmul_input(W, x, active_ids)
    mx.eval(y_sparse)

    # Manual reference
    W_sub = W[:, active_ids]
    x_sub = x[active_ids]
    y_ref = mx.matmul(W_sub, x_sub)
    mx.eval(y_ref)

    diff = mx.max(mx.abs(y_sparse - y_ref)).item()
    assert diff < 1e-5, f"Partial equiv FAIL: max diff = {diff}"
    print(f"✅ test_sparse_input_partial PASSED (max diff = {diff:.2e})")


def test_sparse_output_equiv_dense():
    """sparse_matmul_output: all active → equiv dense."""
    from spike_llm.nn.sparse_ops import sparse_matmul_output

    D_out, D_in = 64, 32
    W = mx.random.normal((D_out, D_in))
    x = mx.random.normal((D_in,))
    mx.eval(W, x)

    y_dense = mx.matmul(W, x)
    mx.eval(y_dense)

    all_ids = mx.arange(D_out, dtype=mx.int32)
    y_sparse = sparse_matmul_output(W, x, all_ids, D_out)
    mx.eval(y_sparse)

    diff = mx.max(mx.abs(y_dense - y_sparse)).item()
    assert diff < 1e-5, f"Output equiv FAIL: max diff = {diff}"
    print(f"✅ test_sparse_output_equiv_dense PASSED (max diff = {diff:.2e})")


def test_sparse_output_scatter():
    """sparse_matmul_output: scatter đặt đúng vị trí, inactive = 0."""
    from spike_llm.nn.sparse_ops import sparse_matmul_output

    D_out, D_in = 16, 8
    W = mx.ones((D_out, D_in))  # đơn giản: mỗi hàng sum = D_in
    x = mx.ones((D_in,))
    mx.eval(W, x)

    # Chỉ 3 outputs active
    active = mx.array([2, 7, 14], dtype=mx.int32)
    y = sparse_matmul_output(W, x, active, D_out)
    mx.eval(y)

    # Active positions phải = D_in = 8
    assert abs(y[2].item() - D_in) < 1e-5, f"y[2] sai: {y[2].item()}"
    assert abs(y[7].item() - D_in) < 1e-5, f"y[7] sai: {y[7].item()}"
    assert abs(y[14].item() - D_in) < 1e-5, f"y[14] sai: {y[14].item()}"

    # Inactive positions phải = 0
    assert y[0].item() == 0.0, f"y[0] phải = 0: {y[0].item()}"
    assert y[5].item() == 0.0, f"y[5] phải = 0: {y[5].item()}"
    print("✅ test_sparse_output_scatter PASSED")


# ─── Dense fallback logic ──────────────────────────────────────────

def test_fallback_low_sparsity():
    """Sparsity < 90% → dense fallback."""
    from spike_llm.nn.sparse_ops import sparse_forward, get_fallback_mode

    D = 32
    W = mx.random.normal((D, D))
    x = mx.random.normal((D,))
    mx.eval(W, x)

    active_ids = mx.arange(D, dtype=mx.int32)

    # Sparsity = 0.5 < 0.90 → dense
    y = sparse_forward(W, x, active_ids, sparsity=0.5, dim="input")
    mx.eval(y)

    y_dense = mx.matmul(W, x)
    mx.eval(y_dense)

    diff = mx.max(mx.abs(y - y_dense)).item()
    assert diff < 1e-6, f"Fallback phải cho kết quả dense: diff = {diff}"
    assert get_fallback_mode(0.5) == "dense"
    print("✅ test_fallback_low_sparsity PASSED")


def test_fallback_high_sparsity():
    """Sparsity >= 90% → sparse path."""
    from spike_llm.nn.sparse_ops import sparse_forward, get_fallback_mode

    D = 32
    W = mx.random.normal((D, D))
    x = mx.random.normal((D,))
    mx.eval(W, x)

    # Chỉ 3/32 active → sparsity = 1 - 3/32 ≈ 0.91
    active_ids = mx.array([0, 10, 20], dtype=mx.int32)

    y = sparse_forward(W, x, active_ids, sparsity=0.91, dim="input")
    mx.eval(y)

    # Phải bằng W[:, active] @ x[active]
    y_ref = mx.matmul(W[:, active_ids], x[active_ids])
    mx.eval(y_ref)

    diff = mx.max(mx.abs(y - y_ref)).item()
    assert diff < 1e-5, f"Sparse path sai: diff = {diff}"
    assert get_fallback_mode(0.91) == "sparse"
    print(f"✅ test_fallback_high_sparsity PASSED (diff = {diff:.2e})")


def test_fallback_no_active_ids():
    """active_ids = None → dense."""
    from spike_llm.nn.sparse_ops import sparse_forward

    D = 32
    W = mx.random.normal((D, D))
    x = mx.random.normal((D,))
    mx.eval(W, x)

    y = sparse_forward(W, x, active_ids=None, sparsity=0.99, dim="input")
    mx.eval(y)

    y_dense = mx.matmul(W, x)
    mx.eval(y_dense)

    diff = mx.max(mx.abs(y - y_dense)).item()
    assert diff < 1e-6, f"None fallback sai: diff = {diff}"
    print("✅ test_fallback_no_active_ids PASSED")


def test_sparse_forward_equiv_full():
    """sparse_forward (sparse path, all active) ≡ dense matmul."""
    from spike_llm.nn.sparse_ops import sparse_forward

    D = 64
    W = mx.random.normal((D, D))
    x = mx.random.normal((D,))
    mx.eval(W, x)

    all_ids = mx.arange(D, dtype=mx.int32)

    y_sparse = sparse_forward(W, x, all_ids, sparsity=0.99, dim="input")
    y_dense = mx.matmul(W, x)
    mx.eval(y_sparse, y_dense)

    diff = mx.max(mx.abs(y_sparse - y_dense)).item()
    assert diff < 1e-5, f"Full equiv FAIL: diff = {diff}"
    print(f"✅ test_sparse_forward_equiv_full PASSED (max diff = {diff:.2e})")


# ─── Benchmark (informational) ──────────────────────────────────────

def bench_dense_vs_sparse():
    """Benchmark: dense vs sparse latency cho D=512 (log only, no assert)."""
    from spike_llm.nn.sparse_ops import sparse_forward

    D = 512
    W = mx.random.normal((D, D))
    x = mx.random.normal((D,))
    mx.eval(W, x)

    # 2% active → 98% sparsity
    K = int(D * 0.02)
    active = mx.arange(K, dtype=mx.int32)

    # Warmup
    for _ in range(5):
        mx.eval(mx.matmul(W, x))
        mx.eval(sparse_forward(W, x, active, sparsity=0.98, dim="input"))

    # Dense timing
    t0 = time.perf_counter()
    for _ in range(100):
        y = mx.matmul(W, x)
        mx.eval(y)
    t_dense = (time.perf_counter() - t0) / 100

    # Sparse timing
    t0 = time.perf_counter()
    for _ in range(100):
        y = sparse_forward(W, x, active, sparsity=0.98, dim="input")
        mx.eval(y)
    t_sparse = (time.perf_counter() - t0) / 100

    ratio = t_sparse / t_dense
    print(f"📊 Benchmark D={D}, K={K} (sparsity=98%):")
    print(f"   Dense:  {t_dense*1000:.3f} ms")
    print(f"   Sparse: {t_sparse*1000:.3f} ms")
    print(f"   Ratio:  {ratio:.2f}x {'(sparse faster)' if ratio < 1 else '(dense faster — expected at small D)'}")


# ─── Runner ─────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("ASTL Phase A3 — Gather-Scatter Unit Tests")
    print("=" * 60)

    test_no_numpy()

    # Equiv tests
    test_sparse_input_equiv_dense()
    test_sparse_input_partial()
    test_sparse_output_equiv_dense()
    test_sparse_output_scatter()

    # Fallback logic
    test_fallback_low_sparsity()
    test_fallback_high_sparsity()
    test_fallback_no_active_ids()
    test_sparse_forward_equiv_full()

    # Benchmark
    bench_dense_vs_sparse()

    print("=" * 60)
    print("ALL A3 TESTS PASSED ✅")
    print("=" * 60)
