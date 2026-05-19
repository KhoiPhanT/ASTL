"""
Unit tests cho ISAL: GAB, DSL, ISALTracker.

Kiểm tra:
1. GAB: bitset pack/unpack, popcount, sparsity, clear
2. DSL: extract active IDs từ spike vectors, accumulate multi-layer
3. ISALTracker: hook vào forward, metrics, history
4. Ràng buộc: KHÔNG import numpy
"""

import mlx.core as mx


# ─── Ràng buộc: Không NumPy ────────────────────────────────────────────

def test_no_numpy_imports():
    """Module ISAL không được import numpy."""
    import importlib
    import sys

    # Reload để kiểm tra clean
    for mod_name in ["spike_llm.isal.gab", "spike_llm.isal.dsl", "spike_llm.isal.tracker"]:
        if mod_name in sys.modules:
            importlib.reload(sys.modules[mod_name])
        else:
            importlib.import_module(mod_name)

    # Kiểm tra source code không import numpy
    import inspect
    from spike_llm.isal import gab, dsl, tracker

    for module in [gab, dsl, tracker]:
        source = inspect.getsource(module)
        assert "import numpy" not in source, \
            f"{module.__name__} chứa 'import numpy' — VI PHẠM ràng buộc MLX native!"

    print("✅ test_no_numpy_imports PASSED")


# ─── Test GAB ──────────────────────────────────────────────────────────

def test_gab_init():
    """GAB khởi tạo đúng kích thước."""
    from spike_llm.isal.gab import GlobalActivationBitset

    gab = GlobalActivationBitset(100)
    assert gab.n_neurons == 100
    assert gab._n_bytes == 13  # ceil(100/8)
    assert gab.bits.shape == (13,)
    assert gab.get_active_count() == 0
    assert gab.get_sparsity() == 1.0
    print("✅ test_gab_init PASSED")


def test_gab_set_region_all_active():
    """Set toàn bộ neurons active."""
    from spike_llm.isal.gab import GlobalActivationBitset

    gab = GlobalActivationBitset(16)  # 2 bytes
    spikes = mx.ones((16,))
    gab.set_region(0, spikes)

    active = gab.get_active_count()
    assert active == 16, f"Expected 16 active, got {active}"
    assert gab.get_sparsity() == 0.0
    print("✅ test_gab_set_region_all_active PASSED")


def test_gab_set_region_partial():
    """Set một số neurons active."""
    from spike_llm.isal.gab import GlobalActivationBitset

    gab = GlobalActivationBitset(16)
    # Chỉ 4/16 neurons bắn
    spikes = mx.array([1, 0, 1, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0], dtype=mx.float32)
    gab.set_region(0, spikes)

    active = gab.get_active_count()
    assert active == 4, f"Expected 4 active, got {active}"
    assert abs(gab.get_sparsity() - 0.75) < 0.01
    print("✅ test_gab_set_region_partial PASSED")


def test_gab_clear():
    """Clear phải reset về 0."""
    from spike_llm.isal.gab import GlobalActivationBitset

    gab = GlobalActivationBitset(16)
    gab.set_region(0, mx.ones((16,)))
    assert gab.get_active_count() == 16

    gab.clear()
    assert gab.get_active_count() == 0
    print("✅ test_gab_clear PASSED")


def test_gab_multi_region():
    """Nhiều layers ghi vào cùng GAB."""
    from spike_llm.isal.gab import GlobalActivationBitset

    dim = 8
    n_neurons = dim * 3  # 3 "layers"
    gab = GlobalActivationBitset(n_neurons)

    # Layer 0: tất cả bắn
    gab.set_region(0, mx.ones((dim,)))
    # Layer 1: không ai bắn
    gab.set_region(dim, mx.zeros((dim,)))
    # Layer 2: nửa bắn
    gab.set_region(dim * 2, mx.array([1, 1, 1, 1, 0, 0, 0, 0], dtype=mx.float32))

    active = gab.get_active_count()
    assert active == 12, f"Expected 12 active (8+0+4), got {active}"
    print("✅ test_gab_multi_region PASSED")


def test_gab_to_dense_mask():
    """Unpack bitset thành dense mask."""
    from spike_llm.isal.gab import GlobalActivationBitset

    gab = GlobalActivationBitset(16)
    spikes = mx.array([1, 0, 1, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0], dtype=mx.float32)
    gab.set_region(0, spikes)

    dense = gab.to_dense_mask()
    mx.eval(dense)
    assert dense.shape == (16,)
    assert dense[0].item() == 1.0
    assert dense[1].item() == 0.0
    assert dense[2].item() == 1.0
    assert dense[8].item() == 1.0
    assert dense[9].item() == 1.0
    print("✅ test_gab_to_dense_mask PASSED")


def test_gab_d9216():
    """GAB hoạt động ở D=9216 (kích thước thực)."""
    from spike_llm.isal.gab import GlobalActivationBitset

    n_neurons = 9216 * 2 * 6  # 6 layers × 2 components × D
    gab = GlobalActivationBitset(n_neurons)

    assert gab._n_bytes == (n_neurons + 7) // 8
    # Set 1% active (sparse)
    spikes = mx.zeros((9216,))
    spikes = spikes.at[:92].add(1.0)  # 92/9216 ≈ 1%
    gab.set_region(0, spikes)

    active = gab.get_active_count()
    assert active == 92, f"Expected 92, got {active}"
    print(f"✅ test_gab_d9216 PASSED (n_neurons={n_neurons}, bytes={gab._n_bytes})")


# ─── Test DSL ──────────────────────────────────────────────────────────

def test_dsl_basic():
    """DSL trích xuất đúng active IDs."""
    from spike_llm.isal.dsl import DynamicSpikeList

    dsl = DynamicSpikeList()
    spikes = mx.array([0, 1, 0, 1, 0, 0, 1, 0], dtype=mx.float32)
    dsl.add_from_spikes(offset=0, spike_vector=spikes)

    assert dsl.count == 3, f"Expected 3 active, got {dsl.count}"
    ids = dsl.active_ids.tolist()
    assert 1 in ids and 3 in ids and 6 in ids, f"IDs sai: {ids}"
    print("✅ test_dsl_basic PASSED")


def test_dsl_with_offset():
    """DSL áp dụng offset đúng cho multi-layer."""
    from spike_llm.isal.dsl import DynamicSpikeList

    dsl = DynamicSpikeList()

    # Layer 0 (offset=0): neuron 2 bắn
    spikes0 = mx.array([0, 0, 1, 0], dtype=mx.float32)
    dsl.add_from_spikes(offset=0, spike_vector=spikes0)

    # Layer 1 (offset=4): neuron 1 bắn → global ID = 5
    spikes1 = mx.array([0, 1, 0, 0], dtype=mx.float32)
    dsl.add_from_spikes(offset=4, spike_vector=spikes1)

    assert dsl.count == 2
    ids = sorted(dsl.active_ids.tolist())
    assert ids == [2, 5], f"Expected [2, 5], got {ids}"
    print("✅ test_dsl_with_offset PASSED")


def test_dsl_clear():
    """Clear phải reset."""
    from spike_llm.isal.dsl import DynamicSpikeList

    dsl = DynamicSpikeList()
    dsl.add_from_spikes(0, mx.ones((8,)))
    assert dsl.count == 8

    dsl.clear()
    assert dsl.count == 0
    print("✅ test_dsl_clear PASSED")


def test_dsl_get_local_ids():
    """get_local_ids trích xuất đúng IDs cục bộ cho 1 layer."""
    from spike_llm.isal.dsl import DynamicSpikeList

    dsl = DynamicSpikeList()
    # Layer 0 (offset=0, dim=4): neuron 1, 3
    dsl.add_from_spikes(0, mx.array([0, 1, 0, 1], dtype=mx.float32))
    # Layer 1 (offset=4, dim=4): neuron 0, 2
    dsl.add_from_spikes(4, mx.array([1, 0, 1, 0], dtype=mx.float32))

    local_0 = sorted(dsl.get_local_ids(0, 4).tolist())
    local_1 = sorted(dsl.get_local_ids(4, 4).tolist())

    assert local_0 == [1, 3], f"Layer 0 local IDs sai: {local_0}"
    assert local_1 == [0, 2], f"Layer 1 local IDs sai: {local_1}"
    print("✅ test_dsl_get_local_ids PASSED")


def test_dsl_no_active():
    """DSL xử lý trường hợp không ai bắn."""
    from spike_llm.isal.dsl import DynamicSpikeList

    dsl = DynamicSpikeList()
    dsl.add_from_spikes(0, mx.zeros((8,)))
    assert dsl.count == 0

    local = dsl.get_local_ids(0, 8)
    mx.eval(local)
    assert local.size == 0
    print("✅ test_dsl_no_active PASSED")


# ─── Test ISALTracker ──────────────────────────────────────────────────

def test_tracker_basic():
    """Tracker hook cơ bản."""
    from spike_llm.isal.tracker import ISALTracker
    from spike_llm.nn.alif import ALIFNeuron

    dim = 16
    tracker = ISALTracker(n_layers=2, dim=dim)
    assert tracker.n_neurons == 2 * 2 * dim  # 2 layers × 2 components × dim = 64

    tracker.begin_timestep()

    # Giả lập ALIF đã bắn xung: tạo neuron với v = v_reset (vừa bắn)
    alif = ALIFNeuron(v_threshold_base=0.01)
    x = mx.ones((dim,))
    alif(x)  # bắn xung

    tracker.on_layer_spike(0, "att", alif)
    tracker.end_timestep()

    # Phải có neurons active
    assert tracker._timestep_count == 1
    print("✅ test_tracker_basic PASSED")


def test_tracker_sparsity_metrics():
    """Tracker tính sparsity đúng."""
    from spike_llm.isal.tracker import ISALTracker
    from spike_llm.nn.alif import ALIFNeuron

    dim = 8
    tracker = ISALTracker(n_layers=1, dim=dim)  # 1 layer × 2 comp × 8 = 16 neurons

    tracker.begin_timestep()

    # Att ALIF: bắn hết
    alif_att = ALIFNeuron(v_threshold_base=0.01)
    alif_att(mx.ones((dim,)) * 3.0)
    tracker.on_layer_spike(0, "att", alif_att)

    # FFN ALIF: không bắn
    alif_ffn = ALIFNeuron(v_threshold_base=100.0)  # threshold cực cao → không bắn
    alif_ffn(mx.ones((dim,)) * 0.1)
    tracker.on_layer_spike(0, "ffn", alif_ffn)

    tracker.end_timestep()

    sparsity = tracker.get_sparsity()
    # 8 active / 16 total → sparsity = 0.5
    assert 0.3 <= sparsity <= 0.7, f"Sparsity kỳ vọng ~0.5, got {sparsity}"
    print(f"✅ test_tracker_sparsity_metrics PASSED (sparsity={sparsity:.2f})")


def test_tracker_history():
    """Tracker lưu history cho TCD-Graph."""
    from spike_llm.isal.tracker import ISALTracker
    from spike_llm.nn.alif import ALIFNeuron

    dim = 8
    tracker = ISALTracker(n_layers=1, dim=dim)

    for step in range(3):
        tracker.begin_timestep()
        alif = ALIFNeuron(v_threshold_base=0.01)
        alif(mx.ones((dim,)) * 3.0)
        tracker.on_layer_spike(0, "att", alif)
        tracker.end_timestep()

    assert len(tracker.history) == 3, f"History phải có 3 entries, got {len(tracker.history)}"
    print("✅ test_tracker_history PASSED")


# ─── Runner ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("ASTL Phase A2 — ISAL Unit Tests")
    print("=" * 60)

    # Ràng buộc
    test_no_numpy_imports()

    # GAB tests
    test_gab_init()
    test_gab_set_region_all_active()
    test_gab_set_region_partial()
    test_gab_clear()
    test_gab_multi_region()
    test_gab_to_dense_mask()
    test_gab_d9216()

    # DSL tests
    test_dsl_basic()
    test_dsl_with_offset()
    test_dsl_clear()
    test_dsl_get_local_ids()
    test_dsl_no_active()

    # Tracker tests
    test_tracker_basic()
    test_tracker_sparsity_metrics()
    test_tracker_history()

    print("=" * 60)
    print("ALL A2 TESTS PASSED ✅")
    print("=" * 60)
