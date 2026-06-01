"""Focused tests for bio-safe curriculum and A/F homeostasis."""

import mlx.core as mx


def test_bio_curriculum_lr_and_context_boundaries():
    from spike_llm.train.bio_curriculum import BioCurriculumSchedule

    schedule = BioCurriculumSchedule({"lr_peak": 3e-4, "max_steps": 2000})
    moderate_schedule = BioCurriculumSchedule({
        "lr_peak": 3e-4,
        "max_steps": 2000,
        "phase1_peak_fraction": 0.35,
        "phase2_floor_fraction": 0.20,
        "phase2_peak_fraction": 0.70,
        "phase3_start_fraction": 0.55,
    })
    consolidation_schedule = BioCurriculumSchedule({
        "lr_peak": 3e-4,
        "max_steps": 3200,
        "phase1_peak_fraction": 0.35,
        "phase2_floor_fraction": 0.20,
        "phase2_peak_fraction": 0.70,
        "phase3_start_fraction": 0.16,
        "final_lr": 5e-6,
    })
    unlock_schedule = BioCurriculumSchedule({
        "lr_peak": 3e-4,
        "max_steps": 5600,
        "final_lr": 3e-6,
        "lr_window": {
            "enabled": True,
            "start_step": 5200,
            "end_step": 5600,
            "start_lr": 1.2e-5,
            "end_lr": 4.0e-6,
        },
    })

    assert schedule.ctx_for_step(0) == 64
    assert schedule.ctx_for_step(300) == 64
    assert schedule.ctx_for_step(301) == 128
    assert schedule.ctx_for_step(800) == 128
    assert schedule.ctx_for_step(801) == 256

    assert schedule.base_lr_float(0) < 1e-10
    assert abs(schedule.base_lr_float(300) - 1.5e-4) < 1e-8
    assert abs(schedule.base_lr_float(301) - 9.0e-5) < 2e-6
    assert abs(schedule.base_lr_float(500) - 3.0e-4) < 1e-8
    assert abs(schedule.base_lr_float(800) - 3.0e-4) < 1e-8
    assert abs(schedule.base_lr_float(801) - 2.1e-4) < 1e-8
    assert schedule.base_lr_float(2000) < 1e-8
    assert abs(moderate_schedule.base_lr_float(300) - 1.05e-4) < 1e-8
    assert abs(moderate_schedule.base_lr_float(500) - 2.1e-4) < 1e-8
    assert abs(consolidation_schedule.base_lr_float(1800) - 3.21e-5) < 1e-6
    assert abs(consolidation_schedule.base_lr_float(3200) - 5.0e-6) < 1e-8
    assert abs(unlock_schedule.base_lr_float(5200) - 1.2e-5) < 1e-10
    assert abs(unlock_schedule.base_lr_float(5400) - 8.0e-6) < 1e-10
    assert abs(unlock_schedule.base_lr_float(5600) - 4.0e-6) < 1e-10
    print("✅ test_bio_curriculum_lr_and_context_boundaries PASSED")


def test_homeostatic_controller_states_and_offsets():
    from spike_llm.train.bio_curriculum import HomeostaticController

    controller_cfg = {
        "target_ffn_by_layer": [0.13, 0.14, 0.14, 0.13, 0.11, 0.10],
        "warning_att_by_layer": [0.16, 0.17, 0.18, 0.18, 0.17, 0.16],
        "warning_ffn_by_layer": [0.18, 0.19, 0.19, 0.18, 0.17, 0.16],
        "damping_att_by_layer": [0.20, 0.21, 0.22, 0.22, 0.21, 0.20],
        "damping_ffn_by_layer": [0.21, 0.22, 0.22, 0.21, 0.20, 0.19],
        "emergency_att_by_layer": [0.27, 0.27, 0.27, 0.27, 0.26, 0.26],
        "emergency_ffn_by_layer": [0.27, 0.27, 0.27, 0.27, 0.26, 0.26],
        "deep_ffn_damping": 0.19,
        "deep_ffn_emergency": 0.22,
        "deep_ffn_hard_stop": 0.27,
        "global_warning": 0.13,
        "global_emergency": 0.23,
        "overheat": 0.23,
        "overheat_lr_multiplier": 0.10,
        "hard_stop_repeats": 3,
    }

    normal = {i: {"att": 0.12, "ffn": 0.13} for i in range(6)}
    controller = HomeostaticController(n_layers=6, config=controller_cfg)
    d0 = controller.observe(normal)
    assert d0.status == "normal"
    assert d0.lr_multiplier == 1.0
    assert not d0.should_stop

    warning = {i: {"att": 0.12, "ffn": 0.13} for i in range(6)}
    warning[2]["att"] = 0.19
    controller = HomeostaticController(n_layers=6, config=controller_cfg)
    d1 = controller.observe(warning)
    assert d1.status == "warning"
    assert d1.lr_multiplier == 0.5
    assert not d1.skip_update

    shallow = {i: {"att": 0.12, "ffn": 0.13} for i in range(6)}
    shallow[2]["ffn"] = 0.23
    controller = HomeostaticController(n_layers=6, config=controller_cfg)
    d2 = controller.observe(shallow)
    assert d2.status == "damping"
    assert d2.lr_multiplier == 0.25
    assert not d2.skip_update

    overheat = {i: {"att": 0.12, "ffn": 0.13} for i in range(6)}
    overheat[2]["att"] = 0.24
    controller = HomeostaticController(n_layers=6, config=controller_cfg)
    d_overheat = controller.observe(overheat)
    assert d_overheat.status == "overheat_damping"
    assert d_overheat.lr_multiplier == 0.10
    assert not d_overheat.skip_update

    emergency = {i: {"att": 0.12, "ffn": 0.13} for i in range(6)}
    emergency[2]["ffn"] = 0.275
    controller = HomeostaticController(n_layers=6, config=controller_cfg)
    d3 = controller.observe(emergency)
    assert d3.status == "emergency_skip"
    assert d3.skip_update
    assert not d3.should_stop

    d4 = controller.observe(emergency)
    d5 = controller.observe(emergency)
    assert d5.status == "hard_stop"
    assert d5.should_stop
    assert d5.ffn_offsets[2] > d1.ffn_offsets[2]
    print("✅ test_homeostatic_controller_states_and_offsets PASSED")


def test_homeostatic_controller_growth_guard():
    from spike_llm.train.bio_curriculum import HomeostaticController

    controller = HomeostaticController(n_layers=6, config={
        "warning_att_by_layer": [0.16] * 6,
        "warning_ffn_by_layer": [0.18] * 6,
        "damping_att_by_layer": [0.20] * 6,
        "damping_ffn_by_layer": [0.21] * 6,
        "emergency_att_by_layer": [0.27] * 6,
        "emergency_ffn_by_layer": [0.27] * 6,
        "deep_ffn_damping": 0.19,
        "deep_ffn_emergency": 0.22,
        "deep_ffn_hard_stop": 0.27,
        "global_warning": 0.13,
        "global_emergency": 0.23,
        "overheat": 0.23,
        "overheat_lr_multiplier": 0.10,
        "growth_warning": 0.025,
        "growth_damping": 0.05,
        "growth_damping_rate": 0.18,
    })
    baseline = {i: {"att": 0.10, "ffn": 0.12} for i in range(6)}
    assert controller.observe(baseline).status == "normal"

    quick_growth = {i: {"att": 0.10, "ffn": 0.12} for i in range(6)}
    quick_growth[1]["ffn"] = 0.16
    d1 = controller.observe(quick_growth)
    assert d1.status == "warning"
    assert d1.max_growth > 0.025

    runaway_growth = {i: {"att": 0.10, "ffn": 0.12} for i in range(6)}
    runaway_growth[1]["ffn"] = 0.20
    d2 = controller.observe(runaway_growth)
    assert d2.status == "damping"
    assert d2.max_growth > 0.025
    print("✅ test_homeostatic_controller_growth_guard PASSED")


def test_astl_af_thresholds_and_spike_gain():
    from spike_llm.nn.astl_model import ASTLModel

    config = {
        "n_layer": 2,
        "n_embd": 16,
        "ffn_ratio": 2,
        "vocab_size": 64,
        "alif_kwargs": {
            "tau": 2.0,
            "tau_rho": 70.0,
            "v_threshold_base_att": [0.12, 0.14],
            "v_threshold_base_ffn": [0.15, 0.18],
            "beta_adapt_att": [0.24, 0.28],
            "beta_adapt_ffn": [0.32, 0.40],
        },
        "spike_gain_att": 0.5,
        "spike_gain_ffn": 0.35,
        "inhibition_ceiling_att": [0.04, 0.05],
        "inhibition_ceiling_ffn": [0.08, 0.09],
        "local_inhibition": {
            "enabled": True,
            "group_size": 8,
            "target_att": 0.03,
            "target_ffn": 0.04,
        },
        "gate_kwargs": {"threshold": 0.05, "max_passes": 1},
    }
    model = ASTLModel(config)

    assert model._alif_att[0].v_threshold_base == 0.12
    assert model._alif_ffn[0].v_threshold_base == 0.15
    assert model._alif_ffn[1].v_threshold_base > model._alif_att[1].v_threshold_base
    assert model._alif_ffn[1].beta_adapt > model._alif_att[1].beta_adapt
    assert model.spike_gain_att == 0.5
    assert model.spike_gain_ffn == 0.35
    assert model.inhibition_ceiling_att == [0.04, 0.05]
    assert model.inhibition_ceiling_ffn == [0.08, 0.09]
    assert model.local_inhibition_enabled
    assert model._ei_mask.group_size == 8

    model.set_homeostatic_offsets([0.01, 0.02], [0.03, 0.04])
    assert model._alif_att[1].homeostatic_offset == 0.02
    assert model._alif_ffn[1].homeostatic_offset == 0.04
    print("✅ test_astl_af_thresholds_and_spike_gain PASSED")


def test_alif_state_f32_output_input_dtype():
    from spike_llm.nn.alif import ALIFNeuron

    neuron = ALIFNeuron(v_threshold_base=0.1)
    x = mx.ones((4,), dtype=mx.bfloat16)
    spike = neuron(x)
    mx.eval(spike, neuron.v, neuron.rho)

    assert spike.dtype == mx.bfloat16
    assert neuron.v.dtype == mx.float32
    assert neuron.rho.dtype == mx.float32
    assert neuron.last_spike is not None
    print("✅ test_alif_state_f32_output_input_dtype PASSED")


def test_alif_absolute_refractory_blocks_next_spike():
    from spike_llm.nn.alif import ALIFNeuron

    neuron = ALIFNeuron(v_threshold_base=0.1, refractory_steps=1)
    x = mx.ones((4,), dtype=mx.float32)

    s1 = neuron(x)
    s2 = neuron(x)
    s3 = neuron(x)
    mx.eval(s1, s2, s3)

    assert mx.sum(s1).item() == 4.0
    assert mx.sum(s2).item() == 0.0
    assert mx.sum(s3).item() == 4.0
    print("✅ test_alif_absolute_refractory_blocks_next_spike PASSED")


def test_alif_threshold_offset_suppresses_firing():
    from spike_llm.nn.alif import ALIFNeuron

    neuron = ALIFNeuron(v_threshold_base=0.1)
    x = mx.ones((4,), dtype=mx.float32)
    offset = mx.ones((4,), dtype=mx.float32) * 10.0

    spike = neuron(x, threshold_offset=offset)
    mx.eval(spike)

    assert mx.sum(spike).item() == 0.0
    print("✅ test_alif_threshold_offset_suppresses_firing PASSED")


def test_ei_ceiling_scales_burst_current():
    from spike_llm.nn.ei_mask import EIMask

    mask = EIMask(10, inhibitory_ratio=0.2)
    spikes = mx.ones((10,), dtype=mx.float32)
    uncapped = mask.signed_with_ceiling(spikes, gain=1.0, active_ceiling=None)
    capped = mask.signed_with_ceiling(spikes, gain=1.0, active_ceiling=0.2)
    mx.eval(uncapped, capped)

    assert abs(mx.max(mx.abs(uncapped)).item() - 1.0) < 1e-6
    assert mx.max(mx.abs(capped)).item() < 0.21
    print("✅ test_ei_ceiling_scales_burst_current PASSED")


def test_ei_mask_can_distribute_inhibitory_neurons_locally():
    from spike_llm.nn.ei_mask import EIMask

    mask = EIMask(32, inhibitory_ratio=0.1875, group_size=16)
    mx.eval(mask.mask)
    vals = mask.mask.tolist()

    assert mask.n_inhibitory == 6
    assert vals[:16].count(-1.0) == 3
    assert vals[16:].count(-1.0) == 3
    assert vals[:16] != [1.0] * 13 + [-1.0] * 3
    print("✅ test_ei_mask_can_distribute_inhibitory_neurons_locally PASSED")


def test_local_lateral_inhibition_trace_and_residual_scale():
    from spike_llm.nn.ei_mask import LocalLateralInhibition

    local = LocalLateralInhibition(
        16,
        group_size=8,
        target_rate=0.25,
        trace_decay=0.5,
        threshold_gain=2.0,
        max_threshold_offset=0.5,
        residual_scale_gain=4.0,
        residual_floor=0.25,
    )
    current = mx.ones((16,), dtype=mx.float32)
    initial_offset = local.threshold_offset_for(current)
    signed = mx.ones((16,), dtype=mx.float32)
    spikes = mx.concatenate([
        mx.ones((8,), dtype=mx.float32),
        mx.zeros((8,), dtype=mx.float32),
    ])
    scaled = local.apply_and_update(signed, spikes)
    next_offset = local.threshold_offset_for(current)
    mx.eval(initial_offset, scaled, next_offset)

    assert mx.max(initial_offset).item() == 0.0
    assert mx.mean(scaled[:8]).item() < mx.mean(signed[:8]).item()
    assert mx.max(next_offset[:8]).item() > 0.0
    assert mx.max(next_offset[8:]).item() == 0.0
    print("✅ test_local_lateral_inhibition_trace_and_residual_scale PASSED")


def test_local_lateral_inhibition_trace_is_bounded_and_recovers():
    from spike_llm.nn.ei_mask import LocalLateralInhibition

    local = LocalLateralInhibition(
        16,
        group_size=8,
        target_rate=0.25,
        trace_decay=0.8,
        threshold_gain=2.0,
        max_threshold_offset=0.5,
        residual_scale_gain=4.0,
        residual_floor=0.25,
    )
    signed = mx.ones((16,), dtype=mx.float32)
    burst = mx.ones((16,), dtype=mx.float32)
    quiet = mx.zeros((16,), dtype=mx.float32)

    for _ in range(20):
        local.apply_and_update(signed, burst)
    burst_trace = local.last_trace_max
    mx.eval(burst_trace)

    for _ in range(10):
        local.apply_and_update(signed, quiet)
    recovered_trace = local.last_trace_max
    mx.eval(recovered_trace)

    assert 0.0 <= burst_trace.item() <= 1.0
    assert recovered_trace.item() < burst_trace.item()
    print("✅ test_local_lateral_inhibition_trace_is_bounded_and_recovers PASSED")


def test_local_lateral_inhibition_ei_aware_rates_and_shunting():
    from spike_llm.nn.ei_mask import EIMask, LocalLateralInhibition

    mask = EIMask(32, inhibitory_ratio=0.25, group_size=16)
    local = LocalLateralInhibition(
        32,
        group_size=16,
        target_rate=0.25,
        trace_decay=0.8,
        inhibitory_trace_decay=0.5,
        fatigue_trace_decay=0.8,
        ei_mask=mask.mask,
        ei_aware=True,
        inhibitory_recruitment_gain=1.0,
        fatigue_gain=0.6,
        fatigue_target_multiplier=1.15,
        threshold_gain=2.0,
        max_threshold_offset=0.5,
        residual_scale_gain=4.0,
        residual_floor=0.25,
    )
    signed = mx.ones((32,), dtype=mx.float32)
    vals = mask.mask.tolist()
    exc_burst = mx.array([1.0 if vals[i] > 0.0 and i < 16 else 0.0 for i in range(32)], dtype=mx.float32)
    inh_burst = mx.array([1.0 if vals[i] < 0.0 and i < 16 else 0.0 for i in range(32)], dtype=mx.float32)

    exc_scaled = local.apply_and_update(signed, exc_burst)
    exc_trace = local.last_inhibition_trace_max
    exc_rate = local.last_exc_rate_max
    inh_rate = local.last_inh_rate_max
    mx.eval(exc_scaled, exc_trace, exc_rate, inh_rate)

    local.reset_state()
    inh_scaled = local.apply_and_update(signed, inh_burst)
    mx.eval(inh_scaled)

    assert abs(exc_rate.item() - 1.0) < 1e-6
    assert abs(inh_rate.item()) < 1e-6
    assert exc_trace.item() > 0.0
    assert mx.mean(exc_scaled[:16]).item() < mx.mean(inh_scaled[:16]).item()
    print("✅ test_local_lateral_inhibition_ei_aware_rates_and_shunting PASSED")


def test_local_lateral_inhibition_ei_aware_fatigue_recovers():
    from spike_llm.nn.ei_mask import EIMask, LocalLateralInhibition

    mask = EIMask(32, inhibitory_ratio=0.25, group_size=16)
    local = LocalLateralInhibition(
        32,
        group_size=16,
        target_rate=0.25,
        trace_decay=0.8,
        inhibitory_trace_decay=0.5,
        fatigue_trace_decay=0.85,
        ei_mask=mask.mask,
        ei_aware=True,
        inhibitory_recruitment_gain=1.0,
        fatigue_gain=0.6,
        fatigue_target_multiplier=1.15,
        threshold_gain=2.0,
        max_threshold_offset=0.5,
        residual_scale_gain=4.0,
        residual_floor=0.25,
    )
    signed = mx.ones((32,), dtype=mx.float32)
    burst = mx.ones((32,), dtype=mx.float32)
    quiet = mx.zeros((32,), dtype=mx.float32)

    for _ in range(10):
        local.apply_and_update(signed, burst)
    hot_fatigue = local.last_fatigue_trace_max
    mx.eval(hot_fatigue)

    for _ in range(10):
        local.apply_and_update(signed, quiet)
    cooled_fatigue = local.last_fatigue_trace_max
    mx.eval(cooled_fatigue)

    assert 0.0 <= hot_fatigue.item() <= 1.0
    assert cooled_fatigue.item() < hot_fatigue.item()
    print("✅ test_local_lateral_inhibition_ei_aware_fatigue_recovers PASSED")


def test_tcd_outcome_credit_reinforces_and_weakens_recent_edges():
    """TCD should turn outcome valence into long-lived edge credit."""
    from spike_llm.isal.tcd_graph import TCDGraph, TCDGraphConfig

    graph = TCDGraph(
        n_layers=1,
        dim=8,
        components_per_layer=2,
        config=TCDGraphConfig(
            enabled=True,
            storage_backend="compact",
            top_k_per_post=8,
            max_events_per_component=4,
            min_event_rate=0.001,
            outcome_credit_enabled=True,
            positive_credit_gain=1.0,
            anti_credit_gain=0.5,
            cofire_lr=0.01,
        ),
    )
    graph.update_from_snapshot({
        (0, "att"): [(0, 0.8), (1, 0.7)],
        (0, "ffn"): [(8, 0.9), (9, 0.6)],
    })
    before = graph.stats()["edge_strength_mean"]
    graph.apply_outcome_credit(0.8)
    after_positive = graph.stats()["edge_strength_mean"]
    graph.apply_outcome_credit(-0.8)
    after_negative = graph.stats()["edge_strength_mean"]

    assert after_positive > before
    assert after_negative < after_positive
    assert graph.stats()["outcome_credit_positive"] == 0.0
    assert graph.stats()["outcome_credit_negative"] > 0.0
    print("✅ test_tcd_outcome_credit_reinforces_and_weakens_recent_edges PASSED")


def test_tcd_component_credit_targets_component_edges():
    """Component-local credit should affect only currently eligible component edges."""
    from spike_llm.isal.tcd_graph import TCDGraph, TCDGraphConfig

    graph = TCDGraph(
        n_layers=1,
        dim=8,
        components_per_layer=2,
        config=TCDGraphConfig(
            enabled=True,
            storage_backend="compact",
            top_k_per_post=8,
            max_events_per_component=4,
            min_event_rate=0.001,
            outcome_credit_enabled=True,
            positive_credit_gain=0.0,
            anti_credit_gain=0.0,
            pc_error_credit_gain=0.1,
            max_credit_delta_per_step=0.02,
            cofire_lr=0.01,
        ),
    )
    graph.update_from_snapshot({
        (0, "att"): [(0, 0.8), (1, 0.7)],
        (0, "ffn"): [(8, 0.9), (9, 0.6)],
    })
    before = graph.stats()["edge_strength_mean"]
    graph.apply_outcome_credit(0.0, component_valence={(0, "ffn"): 0.8})
    after = graph.stats()["edge_strength_mean"]

    assert after > before
    assert graph.stats()["component_credit_edges"] > 0.0
    assert graph.stats()["outcome_edge_delta_positive"] > 0.0
    print("✅ test_tcd_component_credit_targets_component_edges PASSED")


def test_target_evidence_spares_generic_target():
    """Generic tokens are not negative evidence when the generic token is target."""
    from spike_llm.train.losses import target_evidence

    logits = mx.array([
        [0.0, 4.0, 1.0, 0.0],
        [0.0, 3.0, 5.0, 0.0],
    ], dtype=mx.float32)
    targets = mx.array([1, 3], dtype=mx.int32)
    evidence = target_evidence(
        logits,
        targets,
        generic_token_ids=(1, 2),
        bad_margin_threshold=-1.0,
        bad_rank_threshold=0.10,
    )
    mx.eval(evidence.generic_negative_pressure, evidence.top1_is_generic)

    assert evidence.generic_negative_pressure.item() == 0.0
    assert evidence.top1_is_generic.item() == 0.5
    print("✅ test_target_evidence_spares_generic_target PASSED")


def test_target_evidence_detects_wrong_artifact_and_generic_top1():
    """Wrong artifact/generic top-1 winners create separate negative evidence."""
    from spike_llm.train.losses import target_evidence

    logits = mx.array([
        [0.0, 5.0, 1.0, 0.0],
        [0.0, 1.0, 5.0, 0.0],
    ], dtype=mx.float32)
    targets = mx.array([2, 3], dtype=mx.int32)
    evidence = target_evidence(
        logits,
        targets,
        artifact_token_ids=(1,),
        generic_token_ids=(2,),
        bad_margin_threshold=-1.0,
        bad_rank_threshold=0.10,
    )
    mx.eval(evidence.artifact_negative_pressure, evidence.generic_negative_pressure)

    assert evidence.artifact_negative_pressure.item() == 0.5
    assert evidence.generic_negative_pressure.item() == 0.5
    print("✅ test_target_evidence_detects_wrong_artifact_and_generic_top1 PASSED")


def test_target_evidence_improves_when_target_logit_increases():
    """Higher target logit should improve logprob, margin, and rank proxy."""
    from spike_llm.train.losses import target_evidence

    targets = mx.array([2], dtype=mx.int32)
    weak = target_evidence(mx.array([[0.0, 2.0, 1.0]], dtype=mx.float32), targets)
    strong = target_evidence(mx.array([[0.0, 2.0, 4.0]], dtype=mx.float32), targets)
    mx.eval(
        weak.target_logprob,
        strong.target_logprob,
        weak.target_margin,
        strong.target_margin,
        weak.target_rank_proxy,
        strong.target_rank_proxy,
    )

    assert strong.target_logprob.item() > weak.target_logprob.item()
    assert strong.target_margin.item() > weak.target_margin.item()
    assert strong.target_rank_proxy.item() < weak.target_rank_proxy.item()
    print("✅ test_target_evidence_improves_when_target_logit_increases PASSED")


def test_pc_progress_credit_blocks_bad_target_or_high_pressure():
    """PCProg+ is logged only when target evidence and attractor pressure are acceptable."""
    from spike_llm.train.distill import _pc_component_valence

    common = dict(
        layer_progress=[0.04, 0.04],
        good_error=0.32,
        high_error=0.72,
        low_error=0.12,
        gain=0.060,
        target_gate=1.0,
        confidence=0.60,
        attractor=0.0,
        margin=0.0,
        pc_valid_prediction=0.80,
        pc_negative_credit_enabled=False,
        progress_credit_enabled=True,
        progress_floor=0.008,
        progress_credit_gain=0.035,
        progress_max_error=1.10,
    )
    good, _, _, _, good_progress = _pc_component_valence(
        [0.8, 0.8],
        target_rank_proxy=0.05,
        **common,
    )
    bad_rank, _, _, _, bad_rank_progress = _pc_component_valence(
        [0.8, 0.8],
        target_rank_proxy=0.40,
        **common,
    )
    high_pressure, _, _, _, high_pressure_progress = _pc_component_valence(
        [0.8, 0.8],
        target_rank_proxy=0.05,
        artifact_pressure=0.40,
        **common,
    )

    assert good and good_progress > 0.0
    assert not bad_rank and bad_rank_progress == 0.0
    assert high_pressure_progress == 0.0
    print("✅ test_pc_progress_credit_blocks_bad_target_or_high_pressure PASSED")


def test_pc_source_selection_prefers_verified_topdown():
    """PC selects the source with lower prediction error and exposes confidence."""
    from spike_llm.nn.predictive_coding import PredictiveCodingController

    pc = PredictiveCodingController(2, 2, {
        "enabled": True,
        "mode": "observe",
        "sequence_samples": 1,
        "temporal_mix": 0.55,
        "topdown_mix": 0.30,
    })
    pc._prev_states[0] = mx.array([1.0, 0.0], dtype=mx.float32)
    pc._prev_states[1] = mx.array([0.0, 1.0], dtype=mx.float32)
    pc.begin_forward()
    pc.record_layer_state(0, mx.array([0.0, 1.0], dtype=mx.float32))
    pc.record_layer_state(1, mx.array([1.0, 0.0], dtype=mx.float32))
    pc.end_forward()
    stats = pc.stats()

    assert "causal_topdown" in stats["selected_source"]
    assert stats["causal_topdown_error_mean"] < stats["temporal_error_mean"]
    assert stats["confidence_mean"] > 0.0
    print("✅ test_pc_source_selection_prefers_verified_topdown PASSED")


def test_pc_samepass_topdown_is_audit_only():
    """Same-forward upper state may look good but must not be selected for PC control."""
    from spike_llm.nn.predictive_coding import PredictiveCodingController

    pc = PredictiveCodingController(2, 2, {
        "enabled": True,
        "mode": "observe",
        "sequence_samples": 1,
        "temporal_mix": 0.55,
        "topdown_mix": 0.30,
    })
    pc._prev_states[0] = mx.array([1.0, 0.0], dtype=mx.float32)
    pc.begin_forward()
    pc.record_layer_state(0, mx.array([0.0, 1.0], dtype=mx.float32))
    pc.record_layer_state(1, mx.array([0.0, 1.0], dtype=mx.float32))
    pc.end_forward()
    stats = pc.stats()

    assert "causal_topdown" not in stats["selected_source"]
    assert stats["samepass_topdown_error_mean"] < stats["causal_topdown_error_mean"]
    assert stats["samepass_leak_delta_mean"] > 0.0
    print("✅ test_pc_samepass_topdown_is_audit_only PASSED")


def test_pc_learned_causal_seed_beats_raw_without_samepass_credit():
    """Injected learned causal seeds can be selected; same-pass remains audit-only."""
    from spike_llm.nn.predictive_coding import PredictiveCodingController

    pc = PredictiveCodingController(2, 2, {
        "enabled": True,
        "mode": "observe",
        "sequence_samples": 2,
        "temporal_mix": 0.55,
        "topdown_mix": 0.30,
    })
    lower = mx.array([[0.0, 0.0], [1.0, 0.0]], dtype=mx.float32)
    upper = mx.array([[0.0, 1.0], [0.0, 1.0]], dtype=mx.float32)
    learned_seed = mx.array([[0.0, 0.0], [1.0, 0.0]], dtype=mx.float32)
    pc.begin_forward()
    pc.record_layer_state(0, lower)
    pc.record_layer_state(1, upper)
    pc.set_causal_topdown_seed(0, learned_seed, valid_fraction=0.5, source="learned_causal_topdown")
    pc.end_forward()
    stats = pc.stats()

    assert "learned_causal_topdown" in stats["selected_source"]
    assert stats["source_learned_causal_topdown_fraction"] > 0.0
    assert stats["raw_causal_topdown_error_mean"] > stats["learned_topdown_error_mean"]
    assert stats["source_causal_topdown_fraction"] == 0.0
    print("✅ test_pc_learned_causal_seed_beats_raw_without_samepass_credit PASSED")


def test_pc_invalid_causal_sources_do_not_lower_selected_error():
    """Cold causal/mixed candidates must not improve selected error or confidence."""
    from spike_llm.nn.predictive_coding import PredictiveCodingController

    pc = PredictiveCodingController(2, 2, {
        "enabled": True,
        "mode": "observe",
        "sequence_samples": 1,
        "temporal_mix": 0.55,
        "topdown_mix": 0.30,
    })
    pc._prev_states[0] = mx.array([-1.0, 0.0], dtype=mx.float32)
    pc.begin_forward()
    pc.record_layer_state(0, mx.array([1.0, 0.0], dtype=mx.float32))
    pc.record_layer_state(1, mx.array([1.0, 0.0], dtype=mx.float32))
    pc.end_forward()
    stats = pc.stats()

    assert "causal_topdown" not in stats["selected_source"]
    assert "mixed_causal" not in stats["selected_source"]
    assert stats["error_mean"] == stats["temporal_error_mean"]
    assert stats["confidence_mean"] == 0.0
    assert stats["samepass_topdown_error_mean"] < stats["temporal_error_mean"]
    print("✅ test_pc_invalid_causal_sources_do_not_lower_selected_error PASSED")


def test_pc_bootstrap_generates_tiny_learned_control_without_fake_confidence():
    """Bootstrap can try learned causal control without pretending confidence is high."""
    from spike_llm.nn.predictive_coding import PredictiveCodingController

    pc = PredictiveCodingController(2, 2, {
        "enabled": True,
        "mode": "control",
        "warmup_steps": 0,
        "sequence_samples": 2,
        "temporal_mix": 0.55,
        "topdown_mix": 0.30,
        "control_confidence_floor": 0.90,
        "control_error_ceiling": 0.10,
        "bootstrap_control_enabled": True,
        "bootstrap_control_strength": 0.05,
        "bootstrap_error_ceiling": 2.0,
    })
    lower = mx.array([[0.0, 0.0], [1.0, 0.0]], dtype=mx.float32)
    upper = mx.array([[0.0, 1.0], [0.0, 1.0]], dtype=mx.float32)
    learned_seed = mx.array([[0.0, 0.0], [0.0, 1.0]], dtype=mx.float32)
    pc.begin_forward()
    pc.record_layer_state(0, lower)
    pc.record_layer_state(1, upper)
    pc.set_causal_topdown_seed(0, learned_seed, valid_fraction=0.5, source="learned_causal_topdown")
    pc.end_forward()
    stats = pc.stats()

    assert stats["confidence_mean"] == 0.0
    assert stats["control_gate_mean"] > 0.0
    assert stats["control_gate_mean"] <= 0.05
    print("✅ test_pc_bootstrap_generates_tiny_learned_control_without_fake_confidence PASSED")


def test_pc_rejects_bad_tcd_hint():
    """TCD hints are used only when they improve prediction error."""
    from spike_llm.nn.predictive_coding import PredictiveCodingController

    pc = PredictiveCodingController(2, 2, {
        "enabled": True,
        "mode": "observe",
        "sequence_samples": 1,
        "temporal_mix": 0.55,
        "topdown_mix": 0.30,
        "tcd_prediction_mix": 1.0,
    })
    pc._prev_states[0] = mx.array([0.0, 1.0], dtype=mx.float32)
    pc.set_prediction_hint(0, mx.array([1.0, 0.0], dtype=mx.float32))
    pc.begin_forward()
    pc.record_layer_state(0, mx.array([0.0, 1.0], dtype=mx.float32))
    pc.record_layer_state(1, mx.array([0.0, 1.0], dtype=mx.float32))
    pc.end_forward()
    stats = pc.stats()

    assert "hint" not in stats["selected_source"]
    assert stats["hint_delta_mean"] <= 0.0
    print("✅ test_pc_rejects_bad_tcd_hint PASSED")


def test_pc_control_requires_verified_confidence():
    """Low-confidence PC predictions should leave controls neutral."""
    from spike_llm.nn.predictive_coding import PredictiveCodingController

    pc = PredictiveCodingController(2, 2, {
        "enabled": True,
        "mode": "control",
        "warmup_steps": 0,
        "sequence_samples": 1,
        "control_confidence_floor": 0.25,
        "control_error_ceiling": 0.95,
    })
    pc._prev_states[0] = mx.array([0.0, 1.0], dtype=mx.float32)
    pc.begin_forward()
    pc.record_layer_state(0, mx.array([0.0, 1.0], dtype=mx.float32))
    pc.record_layer_state(1, mx.array([0.0, 1.0], dtype=mx.float32))
    pc.end_forward()
    bias = pc.threshold_bias(0, "att")
    scale = pc.residual_scale(0, "att")
    mx.eval(bias, scale)

    assert bias.item() == 0.0
    assert scale.item() == 1.0
    print("✅ test_pc_control_requires_verified_confidence PASSED")


def test_pc_negative_credit_can_be_disabled():
    """High PC error no longer creates component anti-credit when disabled."""
    from spike_llm.train.distill import _pc_component_valence

    component_valence, _, _, _, progress = _pc_component_valence(
        [0.95, 0.0],
        layer_progress=[0.0, 0.0],
        good_error=0.32,
        high_error=0.72,
        low_error=0.12,
        gain=0.060,
        target_gate=1.0,
        confidence=0.60,
        attractor=0.0,
        margin=0.0,
        pc_valid_prediction=0.80,
        pc_confidence=0.50,
        pc_negative_credit_enabled=False,
    )

    assert component_valence == {}
    assert progress == 0.0
    print("✅ test_pc_negative_credit_can_be_disabled PASSED")


def test_pc_low_error_positive_credit_requires_good_target():
    """Verified low PC error should reinforce only when target evidence is good."""
    from spike_llm.train.distill import _pc_component_valence

    common = dict(
        layer_progress=[0.0, 0.0],
        layer_sources=["learned_causal_topdown", "terminal"],
        good_error=0.32,
        high_error=0.72,
        low_error=0.12,
        gain=0.060,
        target_gate=1.0,
        confidence=0.60,
        attractor=0.0,
        margin=-2.0,
        pc_valid_prediction=0.90,
        pc_confidence=0.75,
        pc_negative_credit_enabled=False,
        low_error_positive_enabled=True,
        low_error_positive_gain=0.018,
        low_error_confidence_floor=0.55,
        token_alignment_enabled=True,
        target_logprob=-5.0,
        target_rank_proxy=0.02,
        source_credit_weights={"learned_causal_topdown": 0.65},
    )
    good, _, _, _, _ = _pc_component_valence([0.10, 0.0], **common)
    bad, _, _, _, _ = _pc_component_valence([0.10, 0.0], target_rank_proxy=0.40, **{k: v for k, v in common.items() if k != "target_rank_proxy"})

    assert good[(0, "att")] > 0.0
    assert good[(0, "att")] < 0.018
    assert bad == {}
    print("✅ test_pc_low_error_positive_credit_requires_good_target PASSED")


def test_pc_legacy_topdown_source_is_diagnostic_only():
    """Legacy same-pass topdown labels must not receive PC component credit."""
    from spike_llm.train.distill import _pc_component_valence

    common = dict(
        layer_progress=[0.05, 0.0],
        layer_sources=["topdown", "terminal"],
        good_error=0.32,
        high_error=0.72,
        low_error=0.12,
        gain=0.060,
        target_gate=1.0,
        confidence=0.60,
        attractor=0.0,
        margin=-2.0,
        pc_valid_prediction=0.90,
        pc_confidence=0.75,
        pc_negative_credit_enabled=True,
        low_error_positive_enabled=True,
        low_error_positive_gain=0.018,
        low_error_confidence_floor=0.55,
        target_logprob=-5.0,
        target_rank_proxy=0.02,
        source_credit_weights={"topdown": 0.65},
    )
    good_error, _, _, _, good_progress = _pc_component_valence([0.32, 0.0], **common)
    high_error, _, _, _, high_progress = _pc_component_valence([0.95, 0.0], **common)

    assert good_error == {}
    assert high_error == {}
    assert good_progress == 0.0
    assert high_progress == 0.0
    print("✅ test_pc_legacy_topdown_source_is_diagnostic_only PASSED")


def test_pc_hint_audit_does_not_select_hint_when_mix_disabled():
    """Hint audit can measure bad hints without applying them to PC prediction."""
    from spike_llm.nn.predictive_coding import PredictiveCodingController

    pc = PredictiveCodingController(2, 2, {
        "enabled": True,
        "mode": "observe",
        "sequence_samples": 1,
        "temporal_mix": 0.55,
        "topdown_mix": 0.30,
        "tcd_prediction_mix": 0.0,
        "hint_audit_mix": 1.0,
    })
    pc._prev_states[0] = mx.array([0.0, 1.0], dtype=mx.float32)
    pc.set_prediction_hint(0, mx.array([1.0, 0.0], dtype=mx.float32))
    pc.begin_forward()
    pc.record_layer_state(0, mx.array([0.0, 1.0], dtype=mx.float32))
    pc.record_layer_state(1, mx.array([0.0, 1.0], dtype=mx.float32))
    pc.end_forward()
    stats = pc.stats()

    assert "hint" not in stats["selected_source"]
    assert stats["hint_delta_mean"] <= 0.0
    print("✅ test_pc_hint_audit_does_not_select_hint_when_mix_disabled PASSED")


def test_pc_verified_low_error_control_boosts_without_damping():
    """Verified low-error control should avoid loop damp and stay within caps."""
    from spike_llm.nn.predictive_coding import PredictiveCodingController

    pc = PredictiveCodingController(2, 2, {
        "enabled": True,
        "mode": "control",
        "warmup_steps": 0,
        "sequence_samples": 1,
        "temporal_mix": 0.55,
        "topdown_mix": 0.30,
        "control_strength_multiplier": 1.25,
        "verified_low_error_boost_enabled": True,
        "low_error_loop_damp_enabled": False,
        "verified_confidence_floor": 0.55,
        "verified_error_ceiling": 0.20,
        "verified_valid_floor": 0.75,
        "vector_control": False,
    })
    pc._prev_states[0] = mx.array([1.0, 0.0], dtype=mx.float32)
    pc._prev_states[1] = mx.array([0.0, 1.0], dtype=mx.float32)
    pc.begin_forward()
    pc.record_layer_state(0, mx.array([0.0, 1.0], dtype=mx.float32))
    pc.record_layer_state(1, mx.array([1.0, 0.0], dtype=mx.float32))
    pc.end_forward()
    stats = pc.stats()
    scale = pc.residual_scale(0, "att")
    mx.eval(scale)

    assert stats["verified_control_fraction"] > 0.0
    assert scale.item() >= 1.0
    assert scale.item() <= 1.04
    print("✅ test_pc_verified_low_error_control_boosts_without_damping PASSED")


def test_pc_settled_guard_requires_verified_same_chunk_signal():
    """Settled PC training should only use controls with enough verified evidence."""
    from spike_llm.train.distill import _pc_settled_guard_passes

    good = {
        "valid_prediction_fraction": 0.90,
        "control_strength_mean": 0.70,
        "verified_control_fraction": 0.83,
        "error_mean": 0.11,
    }
    assert _pc_settled_guard_passes(good)

    weak_control = {**good, "control_strength_mean": 0.20}
    unverified = {**good, "verified_control_fraction": 0.40}
    high_error = {**good, "error_mean": 0.24}
    stale_prediction = {**good, "valid_prediction_fraction": 0.50}

    assert not _pc_settled_guard_passes(weak_control)
    assert not _pc_settled_guard_passes(unverified)
    assert not _pc_settled_guard_passes(high_error)
    assert not _pc_settled_guard_passes(stale_prediction)
    print("✅ test_pc_settled_guard_requires_verified_same_chunk_signal PASSED")


def test_pc_causal_preflight_accepts_only_verified_help():
    """Causal preflight accepts real CE/target improvement and rejects regressions."""
    from spike_llm.train.distill import _pc_causal_preflight_decision

    accept, reason = _pc_causal_preflight_decision(
        base_ce=5.7500,
        settled_ce=5.7493,
        base_margin=-1.0,
        settled_margin=-1.0,
        base_rank=0.10,
        settled_rank=0.10,
        base_logprob=-5.0,
        settled_logprob=-5.0,
        artifact_pressure=0.05,
        generic_pressure=0.04,
        spike_delta=0.002,
    )
    assert accept
    assert reason == "ce_improved"

    accept, reason = _pc_causal_preflight_decision(
        base_ce=5.7500,
        settled_ce=5.7501,
        base_margin=-1.0,
        settled_margin=-0.990,
        base_rank=0.10,
        settled_rank=0.10,
        base_logprob=-5.0,
        settled_logprob=-5.0,
        artifact_pressure=0.05,
        generic_pressure=0.04,
        spike_delta=0.002,
    )
    assert accept
    assert reason == "target_improved"

    accept, reason = _pc_causal_preflight_decision(
        base_ce=5.7500,
        settled_ce=5.7520,
        base_margin=-1.0,
        settled_margin=-0.990,
        base_rank=0.10,
        settled_rank=0.09,
        base_logprob=-5.0,
        settled_logprob=-4.9,
        artifact_pressure=0.05,
        generic_pressure=0.04,
        spike_delta=0.002,
    )
    assert not accept
    assert reason == "ce_regression"
    print("✅ test_pc_causal_preflight_accepts_only_verified_help PASSED")


def test_pc_credit_preflight_gate_preserves_negative_only_on_reject():
    """Rejected PC preflight should remove positive PC credit without hiding negatives."""
    from spike_llm.train.distill import _filter_pc_component_valence_for_preflight

    valence = {(0, "att"): 0.03, (0, "ffn"): -0.02, (1, "att"): 0.01}
    rejected = _filter_pc_component_valence_for_preflight(
        valence,
        attempted=True,
        used=False,
        progress_positive=0.0,
        enabled=True,
    )
    assert rejected == {(0, "ffn"): -0.02}

    accepted = _filter_pc_component_valence_for_preflight(
        valence,
        attempted=True,
        used=True,
        progress_positive=0.0,
        enabled=True,
    )
    assert accepted == valence
    print("✅ test_pc_credit_preflight_gate_preserves_negative_only_on_reject PASSED")


def test_pc_probe_credit_requires_component_hit_and_caps_positive():
    """ProbePC+ should pass only tiny positive component credit with eligibility."""
    from spike_llm.train.distill import _gate_pc_component_valence_for_learning

    valence = {(0, "att"): 0.03, (0, "ffn"): -0.02, (1, "att"): 0.01}
    kept, reason, kept_progress = _gate_pc_component_valence_for_learning(
        valence,
        attempted=False,
        used=False,
        progress_positive=0.02,
        enabled=True,
        probe_enabled=True,
        probe_credit_gain=0.003,
        probe_min_progress=0.008,
        pchit=12,
        target_gate=1.0,
        artifact_pressure=0.05,
        generic_pressure=0.04,
        applied_control=0.001,
        min_applied_control=1e-5,
    )
    assert reason == "probe_accept"
    assert kept[(0, "att")] == 0.003
    assert kept[(1, "att")] == 0.003
    assert kept[(0, "ffn")] == -0.02
    assert kept_progress == 0.006

    blocked, reason, kept_progress = _gate_pc_component_valence_for_learning(
        valence,
        attempted=False,
        used=False,
        progress_positive=0.02,
        enabled=True,
        probe_enabled=True,
        pchit=0,
        target_gate=1.0,
    )
    assert reason == "no_component_hit"
    assert blocked == {(0, "ffn"): -0.02}
    assert kept_progress == 0.0

    blocked, reason, kept_progress = _gate_pc_component_valence_for_learning(
        valence,
        attempted=False,
        used=False,
        progress_positive=0.02,
        enabled=True,
        probe_enabled=True,
        pchit=12,
        target_gate=1.0,
        artifact_pressure=0.05,
        generic_pressure=0.04,
        applied_control=5e-6,
        min_applied_control=1e-5,
    )
    assert reason == "not_applied"
    assert blocked == {(0, "ffn"): -0.02}
    assert kept_progress == 0.0
    print("✅ test_pc_probe_credit_requires_component_hit_and_caps_positive PASSED")


def test_pc_chunk_reset_preserves_slow_evidence_but_clears_controls():
    """New random chunks keep slow EMA memory while clearing same-chunk controls."""
    from spike_llm.nn.predictive_coding import PredictiveCodingController

    pc = PredictiveCodingController(2, 2, {
        "enabled": True,
        "mode": "control",
        "warmup_steps": 0,
        "sequence_samples": 1,
        "hidden_correction_enabled": True,
        "hidden_correction_gain": 0.05,
        "hidden_correction_cap": 0.01,
        "vector_control": False,
    })
    pc._ema_errors[0] = mx.array(0.5, dtype=mx.float32)
    pc._hidden_corrections[0] = mx.array([0.1, 0.1], dtype=mx.float32)
    pc.reset_sequence_state(preserve_controls=False, preserve_slow=True)

    mx.eval(pc._ema_errors[0], pc._hidden_corrections[0])
    assert pc._ema_errors[0].item() == 0.5
    assert mx.max(mx.abs(pc._hidden_corrections[0])).item() == 0.0
    print("✅ test_pc_chunk_reset_preserves_slow_evidence_but_clears_controls PASSED")


def test_tcd_credit_streams_are_capped_separately():
    """Target+, Artifact-, and Generic- remain visible as separate streams."""
    from spike_llm.isal.tcd_graph import TCDGraph, TCDGraphConfig

    graph = TCDGraph(
        n_layers=1,
        dim=8,
        components_per_layer=2,
        config=TCDGraphConfig(
            enabled=True,
            storage_backend="compact",
            top_k_per_post=8,
            max_events_per_component=4,
            min_event_rate=0.001,
            outcome_credit_enabled=True,
            target_credit_gain=0.060,
            artifact_negative_gain=0.055,
            generic_negative_gain=0.025,
            max_credit_delta_per_step=0.015,
            cofire_lr=0.01,
        ),
    )
    graph.update_from_snapshot({
        (0, "att"): [(0, 0.8), (1, 0.7)],
        (0, "ffn"): [(8, 0.9), (9, 0.6)],
    })
    graph.apply_outcome_credit(
        0.0,
        target_valence=1.0,
        free_valence=0.0,
        artifact_valence=-1.0,
        generic_valence=-1.0,
    )
    stats = graph.stats()

    assert stats["target_credit_positive"] == 0.060
    assert stats["artifact_credit_negative"] == 0.055
    assert stats["generic_credit_negative"] == 0.025
    assert stats["target_edge_delta_positive"] > 0.0
    assert stats["artifact_edge_delta_negative"] > 0.0
    assert stats["generic_edge_delta_negative"] > 0.0
    print("✅ test_tcd_credit_streams_are_capped_separately PASSED")


def test_tcd_prediction_hint_is_bf16_and_bounded():
    """TCD association drive should expose a compact BF16 prediction hint."""
    from spike_llm.isal.tcd_graph import TCDGraph, TCDGraphConfig

    graph = TCDGraph(
        n_layers=1,
        dim=8,
        components_per_layer=2,
        config=TCDGraphConfig(
            enabled=True,
            storage_backend="compact",
            top_k_per_post=8,
            max_events_per_component=4,
            min_event_rate=0.001,
            prediction_hint_gain=1.0,
        ),
    )
    graph.update_from_snapshot({
        (0, "att"): [(0, 0.8), (1, 0.7)],
        (0, "ffn"): [(8, 0.9), (9, 0.6)],
    })
    hint = graph.prediction_hint(0)
    mx.eval(hint)
    assert hint.shape == (8,)
    assert hint.dtype == mx.bfloat16
    assert mx.max(hint.astype(mx.float32)).item() <= 1.0
    print("✅ test_tcd_prediction_hint_is_bf16_and_bounded PASSED")


def test_astl_forward_with_local_inhibition_enabled():
    from spike_llm.nn.astl_model import ASTLModel

    model = ASTLModel({
        "n_layer": 1,
        "n_embd": 16,
        "ffn_ratio": 2,
        "vocab_size": 32,
        "alif_kwargs": {
            "tau": 2.0,
            "tau_rho": 20.0,
            "v_threshold_base_att": [0.1],
            "v_threshold_base_ffn": [0.12],
            "beta_adapt_att": [0.3],
            "beta_adapt_ffn": [0.4],
        },
        "spike_gain_att": 0.5,
        "spike_gain_ffn": 0.35,
        "local_inhibition": {
            "enabled": True,
            "ei_aware": True,
            "group_size": 8,
            "target_att": 0.03,
            "target_ffn": 0.04,
            "trace_decay_att": 0.8,
            "trace_decay_ffn": 0.88,
            "inhibitory_trace_decay_att": 0.65,
            "inhibitory_trace_decay_ffn": 0.70,
            "fatigue_trace_decay_att": 0.88,
            "fatigue_trace_decay_ffn": 0.90,
        },
        "tcd_map": {
            "enabled": True,
            "tau": 2,
            "top_k_per_post": 4,
            "max_events_per_component": 4,
            "min_event_rate": 0.01,
            "control_dtype": "bfloat16",
        },
        "gate_kwargs": {"threshold": 0.05, "max_passes": 1},
    })

    logits = model(mx.array([1, 2, 3], dtype=mx.int32))
    mx.eval(logits)
    stats = model.get_local_inhibition_stats()

    assert logits.shape == (3, 32)
    assert stats["att_trace_max"] >= 0.0
    assert stats["ffn_trace_max"] >= 0.0
    assert "att_inhibition_trace_max" in stats
    assert "ffn_fatigue_trace_max" in stats
    assert "att_exc_rate_max" in stats
    assert "ffn_inh_rate_max" in stats
    tcd_stats = model.get_tcd_stats()
    assert "edges" in tcd_stats
    assert "threshold_bias_max" in tcd_stats
    print("✅ test_astl_forward_with_local_inhibition_enabled PASSED")


def test_astl_firing_regularization_band_penalty():
    from spike_llm.nn.astl_model import ASTLModel

    model = ASTLModel({
        "n_layer": 1,
        "n_embd": 16,
        "ffn_ratio": 2,
        "vocab_size": 32,
        "alif_kwargs": {"tau": 2.0, "tau_rho": 20.0, "beta_adapt": 0.3},
        "firing_regularization": {
            "enabled": True,
            "weight": 1.0,
            "low_weight": 0.5,
            "high_weight": 1.0,
            "component_weight_att": 1.0,
            "component_weight_ffn": 1.3,
            "min_att_by_layer": [0.25],
            "min_ffn_by_layer": [0.25],
            "max_att_by_layer": [0.75],
            "max_ffn_by_layer": [0.75],
        },
        "gate_kwargs": {"threshold": 0.05, "max_passes": 1},
    })

    model.reset_state()
    model._record_firing_regularization(mx.ones((8,), dtype=mx.float32) * 0.5, 0, "att")
    low, high = model.firing_regularization_components()
    mx.eval(low, high)
    assert low.item() == 0.0
    assert high.item() == 0.0

    model.reset_state()
    model._record_firing_regularization(mx.zeros((8,), dtype=mx.float32), 0, "att")
    low, high = model.firing_regularization_components()
    mx.eval(low, high)
    assert low.item() > 0.0
    assert high.item() == 0.0

    model.reset_state()
    model._record_firing_regularization(mx.ones((8,), dtype=mx.float32), 0, "ffn")
    low, high = model.firing_regularization_components()
    mx.eval(low, high)
    assert low.item() == 0.0
    assert high.item() > 0.0
    print("✅ test_astl_firing_regularization_band_penalty PASSED")


def test_astl_attention_high_rate_penalty_is_strong():
    from spike_llm.nn.astl_model import ASTLModel

    model = ASTLModel({
        "n_layer": 1,
        "n_embd": 16,
        "ffn_ratio": 2,
        "vocab_size": 32,
        "alif_kwargs": {"tau": 2.0, "tau_rho": 20.0, "beta_adapt": 0.3},
        "firing_regularization": {
            "enabled": True,
            "weight": 1.4,
            "low_weight": 0.15,
            "high_weight": 2.2,
            "component_weight_att": 1.4,
            "component_weight_ffn": 1.3,
            "min_att_by_layer": [0.07],
            "min_ffn_by_layer": [0.08],
            "max_att_by_layer": [0.18],
            "max_ffn_by_layer": [0.18],
        },
        "gate_kwargs": {"threshold": 0.05, "max_passes": 1},
    })

    model.reset_state()
    # 4/16 = 25%, slightly above the new attention high band.
    spike_att = mx.concatenate([
        mx.ones((4,), dtype=mx.float32),
        mx.zeros((12,), dtype=mx.float32),
    ])
    model._record_firing_regularization(spike_att, 0, "att")
    _, att_high = model.firing_regularization_components()
    mx.eval(att_high)

    model.reset_state()
    model._record_firing_regularization(mx.zeros((16,), dtype=mx.float32), 0, "att")
    low, _ = model.firing_regularization_components()
    mx.eval(low)

    assert att_high.item() > 0.0
    assert low.item() > 0.0
    assert low.item() < att_high.item()
    print("✅ test_astl_attention_high_rate_penalty_is_strong PASSED")


def test_astl_firing_regularization_in_gradient_path():
    import mlx.nn as nn
    from spike_llm.nn.astl_model import ASTLModel
    from spike_llm.train.losses import cross_entropy_loss

    model = ASTLModel({
        "n_layer": 1,
        "n_embd": 16,
        "ffn_ratio": 2,
        "vocab_size": 32,
        "alif_kwargs": {
            "tau": 2.0,
            "tau_rho": 20.0,
            "v_threshold_base_att": [0.1],
            "v_threshold_base_ffn": [0.12],
            "beta_adapt_att": [0.3],
            "beta_adapt_ffn": [0.4],
        },
        "firing_regularization": {
            "enabled": True,
            "weight": 0.8,
            "min_att_by_layer": [0.07],
            "min_ffn_by_layer": [0.08],
            "max_att_by_layer": [0.15],
            "max_ffn_by_layer": [0.17],
        },
        "gate_kwargs": {"threshold": 0.05, "max_passes": 1},
    })

    def loss_fn(m, x, y):
        m.reset_state()
        logits = m(x)
        return cross_entropy_loss(logits, y) + m.firing_regularization_loss()

    loss_and_grad = nn.value_and_grad(model, loss_fn)
    loss, grads = loss_and_grad(
        model,
        mx.array([1, 2, 3], dtype=mx.int32),
        mx.array([2, 3, 4], dtype=mx.int32),
    )
    mx.eval(loss)
    flat_grads = nn.utils.tree_flatten(grads)

    assert loss.item() > 0.0
    assert len(flat_grads) > 0
    print("✅ test_astl_firing_regularization_in_gradient_path PASSED")


if __name__ == "__main__":
    print("=" * 60)
    print("Bio Curriculum Tests")
    print("=" * 60)
    test_bio_curriculum_lr_and_context_boundaries()
    test_homeostatic_controller_states_and_offsets()
    test_homeostatic_controller_growth_guard()
    test_astl_af_thresholds_and_spike_gain()
    test_alif_state_f32_output_input_dtype()
    test_alif_absolute_refractory_blocks_next_spike()
    test_alif_threshold_offset_suppresses_firing()
    test_ei_ceiling_scales_burst_current()
    test_ei_mask_can_distribute_inhibitory_neurons_locally()
    test_local_lateral_inhibition_trace_and_residual_scale()
    test_local_lateral_inhibition_trace_is_bounded_and_recovers()
    test_local_lateral_inhibition_ei_aware_rates_and_shunting()
    test_local_lateral_inhibition_ei_aware_fatigue_recovers()
    test_tcd_outcome_credit_reinforces_and_weakens_recent_edges()
    test_tcd_component_credit_targets_component_edges()
    test_target_evidence_spares_generic_target()
    test_target_evidence_detects_wrong_artifact_and_generic_top1()
    test_target_evidence_improves_when_target_logit_increases()
    test_pc_progress_credit_blocks_bad_target_or_high_pressure()
    test_pc_source_selection_prefers_verified_topdown()
    test_pc_samepass_topdown_is_audit_only()
    test_pc_invalid_causal_sources_do_not_lower_selected_error()
    test_pc_rejects_bad_tcd_hint()
    test_pc_control_requires_verified_confidence()
    test_pc_negative_credit_can_be_disabled()
    test_pc_low_error_positive_credit_requires_good_target()
    test_pc_legacy_topdown_source_is_diagnostic_only()
    test_pc_hint_audit_does_not_select_hint_when_mix_disabled()
    test_pc_verified_low_error_control_boosts_without_damping()
    test_pc_settled_guard_requires_verified_same_chunk_signal()
    test_pc_causal_preflight_accepts_only_verified_help()
    test_pc_credit_preflight_gate_preserves_negative_only_on_reject()
    test_pc_probe_credit_requires_component_hit_and_caps_positive()
    test_pc_chunk_reset_preserves_slow_evidence_but_clears_controls()
    test_tcd_credit_streams_are_capped_separately()
    test_tcd_prediction_hint_is_bf16_and_bounded()
    test_astl_forward_with_local_inhibition_enabled()
    test_astl_firing_regularization_band_penalty()
    test_astl_attention_high_rate_penalty_is_strong()
    test_astl_firing_regularization_in_gradient_path()
    print("=" * 60)
    print("ALL BIO CURRICULUM TESTS PASSED ✅")
    print("=" * 60)
