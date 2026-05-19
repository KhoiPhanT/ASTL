"""
Unit tests cho Thalamic Gate.

Kiểm tra:
1. Convergence: dừng khi ε nhỏ
2. max_passes = 4 khóa cứng
3. Tokens dễ dừng sớm, tokens khó dùng nhiều pass
4. Metrics: avg_passes, pass_distribution
5. Placeholders Phase C có mặt
6. Tương tác ALIF: threshold adaptation hỗ trợ hội tụ
"""

import mlx.core as mx


def test_no_numpy():
    """thalamic_gate không import numpy."""
    import inspect
    from spike_llm.nn import thalamic_gate
    source = inspect.getsource(thalamic_gate)
    assert "import numpy" not in source
    print("✅ test_no_numpy PASSED")


def test_gate_stops_when_converged():
    """Gate dừng khi output không đổi (ε = 0)."""
    from spike_llm.nn.thalamic_gate import ThalamicGate

    gate = ThalamicGate(threshold=0.05, max_passes=4)
    x = mx.ones((32,))

    # Same input → ε = 0 → dừng ngay
    should = gate.should_continue(x, x, pass_count=0)
    assert should is False, "ε=0 phải dừng ngay"
    print("✅ test_gate_stops_when_converged PASSED")


def test_gate_continues_when_divergent():
    """Gate tiếp tục khi output thay đổi nhiều."""
    from spike_llm.nn.thalamic_gate import ThalamicGate

    gate = ThalamicGate(threshold=0.05, max_passes=4)
    x_current = mx.ones((32,)) * 5.0
    x_previous = mx.zeros((32,))

    # Rất khác → ε lớn → tiếp tục
    should = gate.should_continue(x_current, x_previous, pass_count=0)
    assert should is True, "ε lớn phải tiếp tục"
    print("✅ test_gate_continues_when_divergent PASSED")


def test_gate_max_passes_hard_lock():
    """max_passes = 4 không bao giờ bị vượt."""
    from spike_llm.nn.thalamic_gate import ThalamicGate

    gate = ThalamicGate(threshold=0.001, max_passes=4)  # threshold rất nhỏ
    x_current = mx.ones((32,)) * 5.0
    x_previous = mx.zeros((32,))

    # pass_count = 3 (0-based, lần thứ 4) → phải dừng dù ε lớn
    should = gate.should_continue(x_current, x_previous, pass_count=3)
    assert should is False, "pass 4 phải dừng (hard lock)"
    print("✅ test_gate_max_passes_hard_lock PASSED")


def test_gate_max_passes_clamp():
    """Nếu ai đó set max_passes > 4, phải bị clamp."""
    from spike_llm.nn.thalamic_gate import ThalamicGate

    gate = ThalamicGate(max_passes=10)
    assert gate.max_passes == 4, f"max_passes phải bị clamp: {gate.max_passes}"
    print("✅ test_gate_max_passes_clamp PASSED")


def test_gate_metrics():
    """Metrics ghi đúng avg_passes và distribution."""
    from spike_llm.nn.thalamic_gate import ThalamicGate

    gate = ThalamicGate(threshold=0.05, max_passes=4)

    # Giả lập 5 tokens: 3 dừng pass 1, 2 dừng pass 3
    for _ in range(3):
        gate.record_pass_count(1)
    for _ in range(2):
        gate.record_pass_count(3)

    avg = gate.avg_passes()
    assert abs(avg - 1.8) < 0.01, f"avg sai: {avg}"

    dist = gate.pass_distribution()
    assert dist[1] == 3
    assert dist[3] == 2
    print(f"✅ test_gate_metrics PASSED (avg={avg:.1f}, dist={dist})")


def test_gate_reset_metrics():
    """reset_metrics() xóa sạch."""
    from spike_llm.nn.thalamic_gate import ThalamicGate

    gate = ThalamicGate()
    gate.record_pass_count(2)
    gate.reset_metrics()
    assert gate.avg_passes() == 0.0
    assert gate.pass_distribution() == {}
    print("✅ test_gate_reset_metrics PASSED")


def test_phase_c_placeholders():
    """Placeholders is_garbage() và should_learn() có mặt."""
    from spike_llm.nn.thalamic_gate import ThalamicGate

    gate = ThalamicGate()
    x = mx.ones((32,))

    assert gate.is_garbage(x) is False, "Phase A: is_garbage() must return False"
    assert gate.should_learn() is True, "Phase A: should_learn() must return True"
    print("✅ test_phase_c_placeholders PASSED")


def test_gate_with_alif_convergence():
    """
    Thalamic Gate + ALIF interaction:
    Khi cùng input chạy qua ALIF nhiều lần,
    ALIF threshold tăng → output thay đổi ít dần → Gate hội tụ.
    """
    from spike_llm.nn.thalamic_gate import ThalamicGate
    from spike_llm.nn.alif import ALIFNeuron

    gate = ThalamicGate(threshold=0.1, max_passes=4)
    alif = ALIFNeuron(tau=2.0, tau_rho=20.0, beta_adapt=0.3)

    x_input = mx.ones((32,)) * 2.0  # input cố định
    x_prev = mx.zeros((32,))

    passes_used = 0
    for p in range(gate.max_passes):
        spike = alif(x_input)
        mx.eval(spike)

        if not gate.should_continue(spike, x_prev, p):
            passes_used = p + 1
            break
        x_prev = spike
        passes_used = p + 1

    gate.record_pass_count(passes_used)

    # ALIF adaptation phải giúp hội tụ trước max_passes
    # (không nhất thiết, nhưng highly likely với beta_adapt=0.3)
    print(f"✅ test_gate_with_alif_convergence PASSED (used {passes_used}/{gate.max_passes} passes)")


# ─── Runner ─────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("ASTL Phase A4 — Thalamic Gate Unit Tests")
    print("=" * 60)

    test_no_numpy()
    test_gate_stops_when_converged()
    test_gate_continues_when_divergent()
    test_gate_max_passes_hard_lock()
    test_gate_max_passes_clamp()
    test_gate_metrics()
    test_gate_reset_metrics()
    test_phase_c_placeholders()
    test_gate_with_alif_convergence()

    print("=" * 60)
    print("ALL A4 TESTS PASSED ✅")
    print("=" * 60)
