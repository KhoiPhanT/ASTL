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
    for mod_name in [
        "spike_llm.isal.gab",
        "spike_llm.isal.dsl",
        "spike_llm.isal.tracker",
        "spike_llm.isal.tcd_graph",
    ]:
        if mod_name in sys.modules:
            importlib.reload(sys.modules[mod_name])
        else:
            importlib.import_module(mod_name)

    # Kiểm tra source code không import numpy
    import inspect
    from spike_llm.isal import gab, dsl, tracker, tcd_graph

    for module in [gab, dsl, tracker, tcd_graph]:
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
    """Legacy DSL history stays bounded/disabled; TCD owns temporal history."""
    from spike_llm.isal.tracker import ISALTracker
    from spike_llm.nn.alif import ALIFNeuron

    dim = 8
    tracker = ISALTracker(
        n_layers=1,
        dim=dim,
        tcd_config={"enabled": True, "min_event_rate": 0.01, "max_events_per_component": 4},
    )

    for _ in range(3):
        tracker.begin_timestep()
        alif = ALIFNeuron(v_threshold_base=0.01)
        alif(mx.ones((dim,)) * 3.0)
        tracker.on_layer_spike(0, "att", alif)
        tracker.end_timestep()

    assert len(tracker.history) == 0
    print("✅ test_tracker_history PASSED")


def test_tcd_graph_temporal_edges_and_bf16_control():
    """TCD map tạo cạnh trước/sau và xuất control BF16 bounded."""
    from spike_llm.isal.tcd_graph import TCDGraph, TCDGraphConfig

    graph = TCDGraph(
        n_layers=1,
        dim=8,
        config=TCDGraphConfig(
            enabled=True,
            tau=2,
            top_k_per_post=2,
            max_events_per_component=4,
            min_event_rate=0.01,
            control_dtype="bfloat16",
        ),
    )
    first = {(0, "att"): [(0, 1.0), (1, 0.8)]}
    second = {(0, "att"): [(2, 0.9), (3, 0.7)]}
    graph.update_from_snapshot(first)
    graph.update_from_snapshot(second)

    stats = graph.stats()
    bias = graph.threshold_bias(0, "att")
    scale = graph.residual_scale(0, "att")
    mx.eval(bias, scale)

    assert stats["edges"] > 0
    assert stats["edge_strength_max"] > 0.0
    assert stats["edge_strength_mean"] > 0.0
    assert "association_drive_max" in stats
    assert bias.dtype == mx.bfloat16
    assert scale.dtype == mx.bfloat16
    assert float(mx.max(bias.astype(mx.float32)).item()) >= 0.0
    assert float(mx.min(scale.astype(mx.float32)).item()) <= 1.0
    print("✅ test_tcd_graph_temporal_edges_and_bf16_control PASSED")


def test_tcd_graph_association_drive_primes_related_neurons():
    """Một phần assembly active phải hạ nhẹ ngưỡng neuron liên quan."""
    from spike_llm.isal.tcd_graph import TCDGraph, TCDGraphConfig

    graph = TCDGraph(
        n_layers=1,
        dim=8,
        config=TCDGraphConfig(
            enabled=True,
            tau=2,
            top_k_per_post=4,
            min_event_rate=0.01,
            cofire_lr=0.5,
            temporal_lr=0.5,
            fatigue_decay=0.0,
            inhibition_recruitment=0.0,
            association_drive_gain=0.5,
            max_association_relief=0.1,
            residual_boost_gain=0.2,
            residual_ceiling=1.1,
            control_dtype="bfloat16",
        ),
    )
    graph.update_from_snapshot({(0, "att"): [(0, 1.0), (2, 1.0)]})
    graph.update_from_snapshot({(0, "att"): [(0, 1.0)]})

    bias = graph.threshold_bias(0, "att").astype(mx.float32)
    scale = graph.residual_scale(0, "att").astype(mx.float32)
    mx.eval(bias, scale)
    stats = graph.stats()

    assert stats["association_drive_max"] > 0.0
    assert float(bias[2].item()) < 0.0
    assert float(scale[2].item()) > 1.0
    print("✅ test_tcd_graph_association_drive_primes_related_neurons PASSED")


def test_tcd_graph_event_cap_uses_top_and_width_diversity():
    """Cap TCD phải giữ neuron mạnh và vẫn rải mẫu theo chiều rộng."""
    from spike_llm.isal.tcd_graph import TCDGraph, TCDGraphConfig

    graph = TCDGraph(
        n_layers=1,
        dim=16,
        config=TCDGraphConfig(
            enabled=True,
            max_events_per_component=4,
            event_selection_top_fraction=0.5,
            min_event_rate=0.01,
        ),
    )
    profile = mx.ones((16,), dtype=mx.float32) * 0.02
    profile = profile.at[14].add(0.88)
    profile = profile.at[15].add(0.78)

    graph.begin_recording_step()
    events = graph.record_component_profile(0, "att", profile)
    local_ids = [gid for gid, _ in events]
    stats = graph.stats()

    assert len(events) == 4
    assert 14 in local_ids and 15 in local_ids
    assert local_ids != [0, 1, 2, 3]
    assert stats["candidate_events"] == 16
    assert stats["cap_hits"] == 1

    graph.begin_recording_step()
    assert graph.stats()["candidate_events"] == 0
    assert graph.stats()["cap_hits"] == 0
    print("✅ test_tcd_graph_event_cap_uses_top_and_width_diversity PASSED")


def test_tcd_width_selection_preserves_fatigued_specialist_and_cold_columns():
    """Neuron đúng chuyên môn vẫn được giữ, nhưng quota vẫn mở rộng sang cột lạnh."""
    from spike_llm.isal.tcd_graph import TCDGraph, TCDGraphConfig

    graph = TCDGraph(
        n_layers=1,
        dim=16,
        config=TCDGraphConfig(
            enabled=True,
            max_events_per_component=4,
            min_event_rate=0.01,
            width_expansion_enabled=True,
            column_size=4,
            specialist_quota_fraction=0.50,
            cold_quota_fraction=0.25,
            association_quota_fraction=0.0,
            exploration_quota_fraction=0.25,
            cold_column_threshold=0.03,
            hot_column_threshold=0.35,
            specialist_rate_threshold=0.12,
            max_fatigue_penalty=0.08,
            max_novelty_bonus=0.06,
            max_specialist_bonus=0.10,
        ),
    )
    # Local 0 is a hot, fatigued specialist. Local 12 lives in a cold column.
    graph._column_usage[(0, 0)] = 0.9
    graph._fatigue[0] = 1.0
    profile = mx.ones((16,), dtype=mx.float32) * 0.02
    profile = profile.at[0].add(0.48)
    profile = profile.at[12].add(0.03)

    graph.begin_recording_step()
    events = graph.record_component_profile(0, "att", profile)
    local_ids = [gid for gid, _ in events]
    stats = graph.stats()

    assert len(events) == 4
    assert 0 in local_ids
    assert any(local_id >= 12 for local_id in local_ids)
    assert stats["selected_specialist"] >= 1
    assert stats["selected_cold"] >= 1
    assert stats["fatigue_penalty_max"] < stats["specialist_bonus_max"]
    assert stats["column_coverage"] > 0.0
    print("✅ test_tcd_width_selection_preserves_fatigued_specialist_and_cold_columns PASSED")


def test_tcd_width_expansion_caps_threshold_bias():
    """Trong phase mở rộng, TCD không được tự dựng phanh threshold quá cao."""
    from spike_llm.isal.tcd_graph import TCDGraph, TCDGraphConfig

    graph = TCDGraph(
        n_layers=1,
        dim=4,
        config=TCDGraphConfig(
            enabled=True,
            width_expansion_enabled=True,
            expansion_threshold_bias_cap=0.06,
            max_threshold_bias=0.18,
            threshold_gain=1.0,
            control_dtype="bfloat16",
        ),
    )
    graph._fatigue[0] = 1.0
    graph._inhibition[0] = 1.0
    graph._refresh_control_cache()
    bias = graph.threshold_bias(0, "att").astype(mx.float32)
    mx.eval(bias)

    assert float(mx.max(bias).item()) <= 0.061
    print("✅ test_tcd_width_expansion_caps_threshold_bias PASSED")


def test_tcd_dynamic_assemblies_overlap_and_prime_members():
    """Dynamic assemblies must overlap across neurons and prime related inactive members."""
    from spike_llm.isal.tcd_graph import TCDGraph, TCDGraphConfig

    graph = TCDGraph(
        n_layers=1,
        dim=16,
        config=TCDGraphConfig(
            enabled=True,
            dynamic_assemblies_enabled=True,
            assembly_size_target=4,
            max_assemblies_per_component=8,
            max_memberships_per_neuron=4,
            max_active_assemblies_per_component=2,
            assembly_member_cap_multiplier=2.0,
            assembly_match_threshold=0.05,
            assembly_decay=0.99,
            membership_decay=0.99,
            assembly_drive_gain=0.8,
            association_drive_gain=0.5,
            max_association_relief=0.1,
            inhibition_recruitment=0.0,
            fatigue_decay=0.0,
            control_dtype="bfloat16",
        ),
    )

    graph.update_from_snapshot({(0, "att"): [(0, 1.0), (1, 1.0), (2, 1.0), (3, 1.0)]})
    graph.update_from_snapshot({(0, "att"): [(4, 1.0), (5, 1.0), (6, 1.0), (7, 1.0)]})
    graph.update_from_snapshot({(0, "att"): [(2, 1.0), (3, 1.0), (4, 1.0), (5, 1.0)]})

    stats = graph.stats()
    bias = graph.threshold_bias(0, "att").astype(mx.float32)
    mx.eval(bias)

    overlapping = [
        gid
        for gid, memberships in graph._neuron_memberships.items()
        if len(memberships) > 1
    ]
    assert stats["assembly_count"] >= 2
    assert stats["assembly_memberships"] > 0
    assert stats["assembly_drive_max"] > 0.0
    assert overlapping
    assert float(bias[0].item()) < 0.0 or float(bias[6].item()) < 0.0
    print("✅ test_tcd_dynamic_assemblies_overlap_and_prime_members PASSED")


def test_tcd_dynamic_assemblies_create_on_weak_overlap_and_keep_floor():
    """Weak overlap must allocate a new dynamic region instead of over-merging."""
    from spike_llm.isal.tcd_graph import TCDGraph, TCDGraphConfig

    graph = TCDGraph(
        n_layers=1,
        dim=16,
        config=TCDGraphConfig(
            enabled=True,
            dynamic_assemblies_enabled=True,
            assembly_size_target=4,
            min_assemblies_per_component=2,
            target_assemblies_per_component=3,
            max_assemblies_per_component=8,
            max_memberships_per_neuron=4,
            max_active_assemblies_per_component=4,
            assembly_member_cap_multiplier=1.5,
            assembly_match_threshold=0.24,
            assembly_create_overlap_threshold=0.34,
            assembly_decay=0.995,
            membership_decay=0.996,
            assembly_min_strength=0.04,
            assembly_drive_gain=0.22,
            inhibition_recruitment=0.0,
            fatigue_decay=0.0,
            control_dtype="bfloat16",
        ),
    )

    graph.update_from_snapshot({(0, "att"): [(0, 1.0), (1, 1.0), (2, 1.0), (3, 1.0)]})
    graph.update_from_snapshot({(0, "att"): [(2, 1.0), (3, 1.0), (4, 1.0), (5, 1.0)]})
    graph.update_from_snapshot({(0, "att"): [(4, 1.0), (5, 1.0), (6, 1.0), (7, 1.0)]})

    stats = graph.stats()

    assert stats["assembly_count"] >= 3
    assert stats["assembly_created"] >= 1
    assert stats["assembly_weak_new"] >= 1
    assert stats["assembly_per_component_min"] >= 3
    assert all(
        len(assembly["members"]) <= 6
        for assembly in graph._assemblies.values()
    )
    print("✅ test_tcd_dynamic_assemblies_create_on_weak_overlap_and_keep_floor PASSED")


def test_tcd_compact_storage_matches_legacy_controls():
    """Compact TCD storage must preserve edge stats and emitted controls."""
    from spike_llm.isal.tcd_graph import TCDGraph, TCDGraphConfig

    base_kwargs = dict(
        enabled=True,
        tau=2,
        top_k_per_post=4,
        min_event_rate=0.01,
        max_events_per_component=6,
        cofire_lr=0.4,
        temporal_lr=0.3,
        fatigue_decay=0.9,
        inhibition_decay=0.8,
        dynamic_assemblies_enabled=True,
        assembly_size_target=4,
        max_assemblies_per_component=8,
        max_memberships_per_neuron=3,
        assembly_match_threshold=0.1,
        assembly_create_overlap_threshold=0.2,
        assembly_drive_gain=0.5,
        association_drive_gain=0.4,
        max_association_relief=0.1,
        control_dtype="bfloat16",
    )
    legacy = TCDGraph(n_layers=1, dim=16, config=TCDGraphConfig(**base_kwargs))
    compact = TCDGraph(
        n_layers=1,
        dim=16,
        config=TCDGraphConfig(**base_kwargs, storage_backend="compact"),
    )
    snapshots = [
        {(0, "att"): [(0, 1.0), (1, 0.8), (2, 0.7), (3, 0.6)]},
        {(0, "att"): [(2, 0.9), (3, 0.8), (4, 0.7), (5, 0.6)]},
        {(0, "att"): [(4, 0.9), (5, 0.8), (8, 0.7), (9, 0.6)]},
    ]
    for snapshot in snapshots:
        legacy.update_from_snapshot(snapshot)
        compact.update_from_snapshot(snapshot)

    legacy_stats = legacy.stats()
    compact_stats = compact.stats()
    legacy_bias = legacy.threshold_bias(0, "att").astype(mx.float32)
    compact_bias = compact.threshold_bias(0, "att").astype(mx.float32)
    legacy_scale = legacy.residual_scale(0, "att").astype(mx.float32)
    compact_scale = compact.residual_scale(0, "att").astype(mx.float32)
    mx.eval(legacy_bias, compact_bias, legacy_scale, compact_scale)

    assert compact_stats["edges"] == legacy_stats["edges"]
    assert abs(compact_stats["edge_strength_max"] - legacy_stats["edge_strength_max"]) < 1e-5
    assert abs(compact_stats["edge_strength_mean"] - legacy_stats["edge_strength_mean"]) < 1e-5
    assert abs(float(mx.max(mx.abs(legacy_bias - compact_bias)).item())) < 1e-3
    assert abs(float(mx.max(mx.abs(legacy_scale - compact_scale)).item())) < 1e-3
    assert compact_stats["tcd_store_mb"] > 0.0
    print("✅ test_tcd_compact_storage_matches_legacy_controls PASSED")


def test_tcd_state_roundtrip_restores_compact_graph():
    """TCD state_dict/load_state_dict must preserve long-lived map state."""
    from spike_llm.isal.tcd_graph import TCDGraph, TCDGraphConfig

    cfg = TCDGraphConfig(
        enabled=True,
        tau=2,
        top_k_per_post=4,
        min_event_rate=0.01,
        cofire_lr=0.4,
        temporal_lr=0.3,
        dynamic_assemblies_enabled=True,
        assembly_size_target=4,
        max_assemblies_per_component=8,
        max_memberships_per_neuron=3,
        assembly_match_threshold=0.1,
        assembly_create_overlap_threshold=0.2,
        assembly_drive_gain=0.5,
        association_drive_gain=0.4,
        max_association_relief=0.1,
        storage_backend="compact",
        control_dtype="bfloat16",
    )
    original = TCDGraph(n_layers=1, dim=16, config=cfg)
    restored = TCDGraph(n_layers=1, dim=16, config=cfg)

    snapshots = [
        {(0, "att"): [(0, 1.0), (1, 0.8), (2, 0.7), (3, 0.6)]},
        {(0, "att"): [(2, 0.9), (3, 0.8), (4, 0.7), (5, 0.6)]},
        {(0, "att"): [(4, 0.9), (5, 0.8), (8, 0.7), (9, 0.6)]},
    ]
    for snapshot in snapshots:
        original.update_from_snapshot(snapshot)

    assert restored.load_state_dict(original.state_dict()) is True
    original_stats = original.stats()
    restored_stats = restored.stats()
    original_bias = original.threshold_bias(0, "att").astype(mx.float32)
    restored_bias = restored.threshold_bias(0, "att").astype(mx.float32)
    original_scale = original.residual_scale(0, "att").astype(mx.float32)
    restored_scale = restored.residual_scale(0, "att").astype(mx.float32)
    mx.eval(original_bias, restored_bias, original_scale, restored_scale)

    assert restored_stats["edges"] == original_stats["edges"]
    assert restored_stats["assembly_count"] == original_stats["assembly_count"]
    assert abs(restored_stats["edge_strength_mean"] - original_stats["edge_strength_mean"]) < 1e-5
    assert abs(float(mx.max(mx.abs(original_bias - restored_bias)).item())) < 1e-3
    assert abs(float(mx.max(mx.abs(original_scale - restored_scale)).item())) < 1e-3

    mismatch = TCDGraph(n_layers=1, dim=16, config=TCDGraphConfig(enabled=True))
    assert mismatch.load_state_dict(original.state_dict()) is False
    print("✅ test_tcd_state_roundtrip_restores_compact_graph PASSED")


def test_tcd_target_clamped_credit_splits_positive_and_free_negative():
    """TCD outcome credit should allow target reinforcement alongside free pruning."""
    from spike_llm.isal.tcd_graph import TCDGraph, TCDGraphConfig

    cfg = TCDGraphConfig(
        enabled=True,
        tau=1,
        top_k_per_post=8,
        min_event_rate=0.01,
        cofire_lr=0.5,
        temporal_lr=0.5,
        outcome_credit_enabled=True,
        positive_credit_gain=0.10,
        anti_credit_gain=0.05,
        max_credit_delta_per_step=0.05,
        dynamic_assemblies_enabled=False,
        storage_backend="compact",
    )
    graph = TCDGraph(n_layers=1, dim=16, config=cfg)
    graph.update_from_snapshot({(0, "att"): [(0, 1.0), (1, 0.8), (2, 0.6)]})
    graph.update_from_snapshot({(0, "att"): [(1, 1.0), (2, 0.8), (3, 0.6)]})

    before = graph.stats()["edge_strength_mean"]
    result = graph.apply_outcome_credit(
        -0.4,
        target_valence=0.8,
        free_valence=-0.4,
        allow_positive=True,
    )
    after = graph.stats()["edge_strength_mean"]

    assert result["target_positive"] > 0.0
    assert result["free_negative"] > 0.0
    assert result["target_delta_positive"] > 0.0
    assert result["free_delta_negative"] > 0.0
    assert graph.stats()["target_credit_gate"] == 1.0
    assert after != before

    graph.apply_outcome_credit(
        -0.4,
        target_valence=0.8,
        free_valence=-0.4,
        allow_positive=False,
    )
    stats = graph.stats()
    assert stats["target_credit_positive"] == 0.0
    assert stats["free_credit_negative"] > 0.0
    assert stats["target_credit_gate"] == 0.0
    print("✅ test_tcd_target_clamped_credit_splits_positive_and_free_negative PASSED")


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
    test_tcd_graph_temporal_edges_and_bf16_control()
    test_tcd_graph_association_drive_primes_related_neurons()
    test_tcd_graph_event_cap_uses_top_and_width_diversity()
    test_tcd_width_selection_preserves_fatigued_specialist_and_cold_columns()
    test_tcd_width_expansion_caps_threshold_bias()
    test_tcd_dynamic_assemblies_overlap_and_prime_members()
    test_tcd_dynamic_assemblies_create_on_weak_overlap_and_keep_floor()
    test_tcd_compact_storage_matches_legacy_controls()
    test_tcd_state_roundtrip_restores_compact_graph()
    test_tcd_target_clamped_credit_splits_positive_and_free_negative()

    print("=" * 60)
    print("ALL A2 TESTS PASSED ✅")
    print("=" * 60)
