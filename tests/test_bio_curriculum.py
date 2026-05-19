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
    test_astl_forward_with_local_inhibition_enabled()
    test_astl_firing_regularization_band_penalty()
    test_astl_attention_high_rate_penalty_is_strong()
    test_astl_firing_regularization_in_gradient_path()
    print("=" * 60)
    print("ALL BIO CURRICULUM TESTS PASSED ✅")
    print("=" * 60)
