"""
Unit tests cho A5 Training Infrastructure.

Kiểm tra:
1. distill_loss: shape, gradient flow, giá trị hợp lý
2. cross_entropy_loss: tương thích
3. Training step end-to-end (small scale, fake teacher)
4. Config load
"""

import mlx.core as mx
import os
import tempfile
import mlx.nn as nn


def test_distill_loss_shape():
    """distill_loss trả về scalar."""
    from spike_llm.train.losses import distill_loss

    T, V = 5, 100
    student_logits = mx.random.normal((T, V))
    teacher_logits = mx.random.normal((T, V))
    targets = mx.array([1, 5, 10, 20, 50])

    loss = distill_loss(student_logits, teacher_logits, targets)
    mx.eval(loss)

    assert loss.ndim == 0, f"Loss phải scalar, got ndim={loss.ndim}"
    assert loss.item() > 0, f"Loss phải > 0: {loss.item()}"
    assert not mx.isnan(loss).item(), "Loss is NaN!"
    print(f"✅ test_distill_loss_shape PASSED (loss={loss.item():.4f})")


def test_distill_loss_gradient():
    """distill_loss cho gradient non-zero."""
    from spike_llm.train.losses import distill_loss

    T, V = 3, 50
    student_logits = mx.random.normal((T, V))
    teacher_logits = mx.random.normal((T, V))
    targets = mx.array([1, 5, 10])

    def fn(sl):
        return distill_loss(sl, teacher_logits, targets)

    grad_fn = mx.grad(fn)
    grads = grad_fn(student_logits)
    mx.eval(grads)

    assert grads.shape == (T, V)
    assert mx.any(grads != 0).item(), "Grads phải non-zero"
    print("✅ test_distill_loss_gradient PASSED")


def test_cross_entropy_loss():
    """CE loss cơ bản."""
    from spike_llm.train.losses import cross_entropy_loss

    T, V = 3, 50
    logits = mx.random.normal((T, V))
    targets = mx.array([1, 5, 10])

    loss = cross_entropy_loss(logits, targets)
    mx.eval(loss)

    assert loss.ndim == 0
    assert loss.item() > 0
    print(f"✅ test_cross_entropy_loss PASSED (loss={loss.item():.4f})")


def test_output_regularization_loss_penalizes_only_competitive_attractors():
    """Anti-attractor train loss should spare true targets and penalize bad repeats."""
    from spike_llm.train.losses import output_regularization_loss

    logits = mx.array([
        [0.0, 0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 0.0],  # artifact, target is not artifact
        [0.0, 0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 0.0],  # artifact is the true target
        [0.0, 0.0, 0.0, 0.0, 5.0, 0.0, 0.0, 0.0],  # immediate repeat candidate
    ], dtype=mx.float32)
    targets = mx.array([1, 3, 2], dtype=mx.int32)
    inputs = mx.array([0, 1, 4], dtype=mx.int32)

    loss = output_regularization_loss(
        logits,
        targets,
        input_ids=inputs,
        artifact_token_ids=[3],
        artifact_weight=0.1,
        repeat_weight=0.1,
        margin=0.0,
    )
    mx.eval(loss)
    assert loss.item() > 0.0

    target_artifact_only = output_regularization_loss(
        logits[:2],
        mx.array([3, 3], dtype=mx.int32),
        input_ids=inputs[:2],
        artifact_token_ids=[3],
        artifact_weight=0.1,
        repeat_weight=0.0,
    )
    mx.eval(target_artifact_only)
    assert target_artifact_only.item() == 0.0
    print("✅ test_output_regularization_loss_penalizes_only_competitive_attractors PASSED")


def test_output_attractor_pressure_reports_competitive_artifacts_and_repeats():
    """PC feedback pressure should track attractors without becoming a loss."""
    from spike_llm.train.losses import output_attractor_pressure

    logits = mx.array([
        [0.0, 1.0, 0.0, 5.0, 0.0, 0.0, 0.0, 0.0],  # artifact beats target
        [0.0, 0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 0.0],  # artifact is target
        [0.0, 0.0, 1.0, 0.0, 5.0, 0.0, 0.0, 0.0],  # repeat beats target
    ], dtype=mx.float32)
    targets = mx.array([1, 3, 2], dtype=mx.int32)
    inputs = mx.array([0, 1, 4], dtype=mx.int32)

    repeat_pressure, artifact_pressure = output_attractor_pressure(
        logits,
        targets,
        input_ids=inputs,
        artifact_token_ids=[3],
        pressure_denominator=2.0,
    )
    mx.eval(repeat_pressure, artifact_pressure)
    assert repeat_pressure.item() > 0.0
    assert artifact_pressure.item() > 0.0

    target_artifact_pressure = output_attractor_pressure(
        logits[1:2],
        mx.array([3], dtype=mx.int32),
        input_ids=inputs[1:2],
        artifact_token_ids=[3],
    )[1]
    target_repeat_pressure = output_attractor_pressure(
        logits[2:3],
        mx.array([4], dtype=mx.int32),
        input_ids=inputs[2:3],
        artifact_token_ids=[],
    )[0]
    mx.eval(target_artifact_pressure, target_repeat_pressure)
    assert target_artifact_pressure.item() == 0.0
    assert target_repeat_pressure.item() == 0.0
    print("✅ test_output_attractor_pressure_reports_competitive_artifacts_and_repeats PASSED")


def test_symbol_negative_pressure_spares_true_symbol_targets():
    """Symbol anti-credit should fire only when artifacts compete with real targets."""
    from spike_llm.train.losses import symbol_negative_pressure

    logits = mx.array([
        [0.0, 1.0, 0.0, 5.0, 0.0],  # artifact beats non-artifact target
        [0.0, 0.0, 0.0, 5.0, 0.0],  # artifact is target
    ], dtype=mx.float32)
    targets = mx.array([1, 3], dtype=mx.int32)

    pressure = symbol_negative_pressure(
        logits,
        targets,
        artifact_token_ids=[3],
        margin=0.0,
        pressure_denominator=2.0,
    )
    target_only = symbol_negative_pressure(
        logits[1:2],
        mx.array([3], dtype=mx.int32),
        artifact_token_ids=[3],
        margin=0.0,
        pressure_denominator=2.0,
    )
    mx.eval(pressure, target_only)
    assert pressure.item() > 0.0
    assert target_only.item() == 0.0
    print("✅ test_symbol_negative_pressure_spares_true_symbol_targets PASSED")


def test_pc_component_valence_requires_target_gate_and_supports_symbol_negative():
    """PC component credit should not reinforce untargeted states, but can anti-credit symbols."""
    from spike_llm.train.distill import _pc_component_valence

    positive, pos_gate, neg_gate, sym_valence, progress_pos = _pc_component_valence(
        [0.105, 0.105, 0.105],
        good_error=0.105,
        high_error=0.180,
        low_error=0.055,
        gain=0.035,
        target_gate=1.0,
        confidence=0.50,
        attractor=0.10,
        margin=-1.0,
    )
    blocked, blocked_pos_gate, blocked_neg_gate, _, blocked_progress_pos = _pc_component_valence(
        [0.105, 0.105, 0.105],
        good_error=0.105,
        high_error=0.180,
        low_error=0.055,
        gain=0.035,
        target_gate=0.0,
        confidence=0.50,
        attractor=0.10,
        margin=-1.0,
    )
    negative, neg_pos_gate, neg_neg_gate, neg_sym_valence, neg_progress_pos = _pc_component_valence(
        [0.105, 0.105, 0.105],
        good_error=0.105,
        high_error=0.180,
        low_error=0.055,
        gain=0.035,
        target_gate=0.0,
        confidence=0.20,
        attractor=0.40,
        margin=-4.0,
        artifact_pressure=0.40,
        symbol_pressure=0.40,
        symbol_negative_gain=0.045,
    )

    assert pos_gate == 1.0
    assert neg_gate == 0.0
    assert sym_valence == 0.0
    assert progress_pos == 0.0
    assert positive[(0, "att")] > 0.0
    assert blocked_pos_gate == 0.0
    assert blocked_neg_gate == 0.0
    assert blocked_progress_pos == 0.0
    assert blocked == {}
    assert neg_pos_gate == 0.0
    assert neg_neg_gate == 1.0
    assert neg_sym_valence < 0.0
    assert neg_progress_pos == 0.0
    assert negative[(0, "att")] < 0.0

    invalid, invalid_pos_gate, invalid_neg_gate, _, invalid_progress_pos = _pc_component_valence(
        [0.105, 0.105, 0.105],
        good_error=0.105,
        high_error=0.180,
        low_error=0.055,
        gain=0.035,
        target_gate=1.0,
        confidence=0.50,
        attractor=0.10,
        margin=-1.0,
        pc_valid_prediction=0.50,
    )
    invalid_negative, invalid_neg_pos_gate, invalid_neg_neg_gate, _, invalid_neg_progress_pos = _pc_component_valence(
        [0.105, 0.105, 0.105],
        good_error=0.105,
        high_error=0.180,
        low_error=0.055,
        gain=0.035,
        target_gate=1.0,
        confidence=0.50,
        attractor=0.10,
        margin=-1.0,
        repeat_pressure=0.20,
        pc_valid_prediction=0.50,
    )
    assert invalid_pos_gate == 0.0
    assert invalid_neg_gate == 0.0
    assert invalid_progress_pos == 0.0
    assert invalid == {}
    assert invalid_neg_pos_gate == 0.0
    assert invalid_neg_neg_gate == 1.0
    assert invalid_neg_progress_pos == 0.0
    assert invalid_negative[(0, "att")] < 0.0

    progress_positive, progress_gate, progress_neg_gate, _, progress_credit = _pc_component_valence(
        [0.82, 0.82, 0.82],
        layer_progress=[0.08, 0.08, 0.0],
        good_error=0.32,
        high_error=0.72,
        low_error=0.12,
        gain=0.060,
        target_gate=1.0,
        confidence=0.50,
        attractor=0.10,
        margin=-1.0,
        progress_credit_enabled=True,
        progress_floor=0.015,
        progress_strong=0.060,
        progress_credit_gain=0.035,
        progress_max_error=1.05,
    )
    progress_blocked, _, _, _, blocked_progress_credit = _pc_component_valence(
        [0.32, 0.32, 0.32],
        layer_progress=[0.08, 0.08, 0.0],
        good_error=0.32,
        high_error=0.72,
        low_error=0.12,
        gain=0.060,
        target_gate=1.0,
        confidence=0.50,
        attractor=0.10,
        margin=-1.0,
        pc_valid_prediction=0.50,
        progress_credit_enabled=True,
        progress_floor=0.015,
        progress_strong=0.060,
        progress_credit_gain=0.035,
        progress_max_error=1.05,
    )
    assert progress_gate == 1.0
    assert progress_neg_gate == 0.0
    assert progress_credit > 0.0
    assert progress_positive[(0, "att")] > 0.0
    assert blocked_progress_credit == 0.0
    assert progress_blocked == {}
    print("✅ test_pc_component_valence_requires_target_gate_and_supports_symbol_negative PASSED")


def test_predictive_coding_sequence_samples_token_local_state():
    """Sequence PC should retain token-local samples instead of only the final token."""
    from spike_llm.nn.predictive_coding import PredictiveCodingController

    pc = PredictiveCodingController(
        n_layers=2,
        dim=4,
        config={
            "enabled": True,
            "mode": "control",
            "warmup_steps": 0,
            "sequence_samples": 4,
            "state_dtype": "bfloat16",
            "control_dtype": "bfloat16",
            "error_dtype": "float32",
            "vector_control": True,
            "vector_error_center": 0.55,
        },
    )
    layer0 = mx.array([[float(i * 4 + j) for j in range(4)] for i in range(8)], dtype=mx.float32)
    layer1 = mx.array([[float((7 - i) * 4 + j) for j in range(4)] for i in range(8)], dtype=mx.float32)
    pc.begin_forward()
    pc.record_layer_state(0, layer0)
    pc.record_layer_state(1, layer1)
    pc.end_forward()
    state = pc.runtime_state()
    stats = pc.stats()

    assert state["prev_states"][0].shape == (4,)
    assert state["prev_states"][1].shape == (4,)
    assert stats["sequence_samples"] == 4.0
    assert stats["valid_prediction_fraction"] >= 0.75
    assert stats["cold_start_count"] > 0.0
    assert "shifted" in stats["temporal_source"]
    assert stats["error_max"] > 0.0
    assert pc.threshold_bias(0, "att").shape == (4,)
    print("✅ test_predictive_coding_sequence_samples_token_local_state PASSED")


def test_predictive_coding_sequence_does_not_self_predict_on_cold_start():
    """Cold sequence PC must use shifted/zero temporal context, never current=current."""
    from spike_llm.nn.predictive_coding import PredictiveCodingController

    pc = PredictiveCodingController(
        n_layers=2,
        dim=4,
        config={
            "enabled": True,
            "mode": "control",
            "warmup_steps": 0,
            "sequence_samples": 4,
            "state_dtype": "bfloat16",
            "control_dtype": "bfloat16",
            "error_dtype": "float32",
            "vector_control": True,
        },
    )
    layer0 = mx.array([[float(i + j) for j in range(4)] for i in range(8)], dtype=mx.float32)
    layer1 = mx.zeros((8, 4), dtype=mx.float32)
    pc.begin_forward()
    pc.record_layer_state(0, layer0)
    pc.record_layer_state(1, layer1)
    pc.end_forward()
    cold_stats = pc.stats()

    assert cold_stats["error_max"] > 0.25
    assert cold_stats["valid_prediction_fraction"] >= 0.75
    assert "cold_zero" in cold_stats["temporal_source"]

    pc.begin_forward()
    pc.record_layer_state(0, layer0)
    pc.record_layer_state(1, layer1)
    pc.end_forward()
    warm_stats = pc.stats()
    assert warm_stats["cold_start_count"] == 0.0
    assert "previous_chunk" in warm_stats["temporal_source"]
    assert "relative_progress_mean" in warm_stats
    assert "error_delta_mean" in warm_stats
    print("✅ test_predictive_coding_sequence_does_not_self_predict_on_cold_start PASSED")


def test_outcome_credit_signal_turns_output_quality_into_valence():
    """Good target margin should produce higher valence than artifact pressure."""
    from spike_llm.train.losses import outcome_credit_signal

    good_logits = mx.array([
        [0.0, 6.0, 0.0, 0.0],
        [0.0, 0.0, 6.0, 0.0],
    ], dtype=mx.float32)
    bad_logits = mx.array([
        [0.0, 1.0, 0.0, 6.0],
        [0.0, 0.0, 1.0, 6.0],
    ], dtype=mx.float32)
    targets = mx.array([1, 2], dtype=mx.int32)

    good = outcome_credit_signal(good_logits, targets)
    bad = outcome_credit_signal(
        bad_logits,
        targets,
        repeat_pressure=mx.array(0.0, dtype=mx.float32),
        artifact_pressure=mx.array(0.8, dtype=mx.float32),
    )
    mx.eval(*good, *bad)
    assert good[-1].item() > 0.0
    assert bad[-1].item() < good[-1].item()
    assert bad[-1].item() < 0.0
    print("✅ test_outcome_credit_signal_turns_output_quality_into_valence PASSED")


def test_target_clamped_credit_reinforces_only_safe_targets():
    """Target-clamped SSE should add positive credit only in a safe target band."""
    from spike_llm.train.losses import target_clamped_credit

    good, good_gate = target_clamped_credit(
        surprise=mx.array(0.40, dtype=mx.float32),
        confidence=mx.array(0.56, dtype=mx.float32),
        margin=mx.array(0.20, dtype=mx.float32),
        attractor=mx.array(0.10, dtype=mx.float32),
    )
    bad, bad_gate = target_clamped_credit(
        surprise=mx.array(0.90, dtype=mx.float32),
        confidence=mx.array(0.60, dtype=mx.float32),
        margin=mx.array(-6.00, dtype=mx.float32),
        attractor=mx.array(0.70, dtype=mx.float32),
    )
    mx.eval(good, good_gate, bad, bad_gate)
    assert good.item() > 0.0
    assert good_gate.item() == 1.0
    assert bad.item() == 0.0
    assert bad_gate.item() == 0.0
    print("✅ test_target_clamped_credit_reinforces_only_safe_targets PASSED")


def test_distill_loss_alpha_effect():
    """Alpha = 0 → only CE. Alpha = 1 → only KL."""
    from spike_llm.train.losses import distill_loss, cross_entropy_loss

    T, V = 3, 50
    sl = mx.random.normal((T, V))
    tl = mx.random.normal((T, V))
    targets = mx.array([1, 5, 10])

    loss_alpha0 = distill_loss(sl, tl, targets, alpha=0.0)
    loss_ce = cross_entropy_loss(sl, targets)
    mx.eval(loss_alpha0, loss_ce)

    # Alpha=0 → distill_loss ≈ cross_entropy_loss
    diff = abs(loss_alpha0.item() - loss_ce.item())
    assert diff < 0.01, f"Alpha=0 should ≈ CE: diff={diff}"
    print("✅ test_distill_loss_alpha_effect PASSED")


def test_full_training_step():
    """Full training step: model + loss + grad + optimizer."""
    import mlx.optimizers as optim
    from spike_llm.nn.astl_model import ASTLModel
    from spike_llm.train.losses import distill_loss

    config = {
        "n_layer": 1, "n_embd": 16, "ffn_ratio": 4, "vocab_size": 50,
        "alif_kwargs": {"tau": 2.0, "tau_rho": 20.0, "beta_adapt": 0.3},
        "gate_kwargs": {"threshold": 0.05, "max_passes": 4},
    }
    student = ASTLModel(config)
    optimizer = optim.Adafactor(learning_rate=1e-3)

    # Fake teacher logits
    T = 5
    input_ids = mx.array([1, 2, 3, 4, 5])
    target_ids = mx.array([2, 3, 4, 5, 6])
    fake_teacher_logits = mx.random.normal((T, 50))

    def train_step(model, inputs, targets, teacher_logits):
        model.reset_state()
        student_logits = model(inputs)
        return distill_loss(
            student_logits, mx.stop_gradient(teacher_logits),
            targets, alpha=0.7, temperature=4.0,
        )

    vg_fn = nn.value_and_grad(student, train_step)

    # Step 1
    loss1, grads = vg_fn(student, input_ids, target_ids, fake_teacher_logits)
    optimizer.update(student, grads)
    mx.eval(student.parameters(), optimizer.state, loss1)

    # Step 2
    loss2, grads = vg_fn(student, input_ids, target_ids, fake_teacher_logits)
    optimizer.update(student, grads)
    mx.eval(student.parameters(), optimizer.state, loss2)

    print(f"✅ test_full_training_step PASSED (loss: {loss1.item():.4f} → {loss2.item():.4f})")


def test_config_load():
    """Config YAML loadable."""
    from spike_llm.train.distill import load_config

    config = load_config("configs/train/distill_poc.yaml")
    assert config["model"]["n_embd"] == 6144
    assert config["model"]["n_layer"] == 6
    assert config["model"]["ffn_ratio"] == 4
    assert config["model"]["vocab_size"] == 50277
    assert config["train"]["optimizer"] == "adafactor"
    assert config["distill"]["alpha"] == 0.7
    assert config["data"]["tokenizer"] == "gpt2"

    consolidation = load_config("configs/train/distill_bio_consolidation.yaml")
    assert consolidation["train"]["resume"] is True
    assert consolidation["train"]["resume_tag"] == "best"
    assert consolidation["train"]["max_steps"] == 3200
    assert consolidation["distill"]["alpha"] == 0.55
    assert consolidation["distill"]["temperature"] == 3.0

    transfer = load_config("configs/train/distill_bio_wikitext103_transfer.yaml")
    assert transfer["train"]["resume_checkpoint_dir"].endswith("astl_bio_curriculum/")
    assert transfer["train"]["checkpoint_dir"].endswith("astl_bio_wikitext103_transfer/")
    assert transfer["train"]["reset_best_on_resume"] is True
    assert transfer["train"]["max_steps"] == 4800
    assert transfer["distill"]["alpha"] == 0.35
    assert transfer["data"]["train_mix"][0]["config"] == "wikitext-103-raw-v1"
    assert transfer["data"]["train_mix"][1]["weight"] == 0.30

    efficiency = load_config("configs/train/distill_bio_wikitext103_efficiency.yaml")
    assert efficiency["train"]["resume_checkpoint_dir"].endswith("astl_bio_wikitext103_transfer/")
    assert efficiency["train"]["checkpoint_dir"].endswith("astl_bio_wikitext103_efficiency/")
    assert efficiency["train"]["resume_tag"] == "latest"
    assert efficiency["train"]["max_steps"] == 5200
    assert efficiency["train"]["save_every"] == 200
    assert efficiency["distill"]["alpha"] == 0.25
    assert efficiency["model"]["local_inhibition"]["max_threshold_offset_att"] == 0.38
    assert efficiency["data"]["eval_sets"][1]["split"] == "test"

    unlock = load_config("configs/train/distill_bio_wikitext103_ce_unlock.yaml")
    assert unlock["train"]["resume_checkpoint_dir"].endswith("astl_bio_ce_unlock/")
    assert unlock["train"]["checkpoint_dir"].endswith("astl_bio_ce_unlock/")
    assert unlock["train"]["resume_tag"] == "best"
    assert unlock["train"]["max_steps"] == 5600
    assert unlock["train"]["save_every"] == 0
    assert unlock["train"]["checkpoint_policy"]["save_latest"] is False
    assert unlock["train"]["checkpoint_policy"]["save_best"] is True
    assert unlock["train"]["checkpoint_policy"]["save_final_latest"] is False
    assert unlock["train"]["checkpoint_policy"]["save_tcd_state"] is True
    assert unlock["train"]["checkpoint_policy"]["load_tcd_state"] is True
    assert unlock["distill"]["alpha"] == 0.05
    assert unlock["distill"]["temperature"] == 1.8
    assert unlock["model"]["local_inhibition"]["residual_floor_att"] == 0.45
    assert unlock["model"]["tcd_map"]["enabled"] is True
    assert unlock["model"]["tcd_map"]["min_event_rate"] == 0.003
    assert len(unlock["data"]["train_mix"]) == 1

    pc = load_config("configs/train/distill_bio_wikitext103_pc_hybrid.yaml")
    assert pc["train"]["resume_checkpoint_dir"].endswith("astl_tcd_dynamic_fresh/")
    assert pc["train"]["checkpoint_dir"].endswith("astl_pc_hybrid/")
    assert pc["train"]["max_steps"] == 6400
    assert pc["train"]["reset_best_on_resume"] is True
    assert pc["model"]["predictive_coding"]["enabled"] is True
    assert pc["model"]["predictive_coding"]["mode"] == "control"
    assert pc["model"]["predictive_coding"]["max_scale"] == 1.04

    pc_v2 = load_config("configs/train/distill_bio_wikitext103_pc_v2.yaml")
    assert pc_v2["train"]["checkpoint_dir"].endswith("astl_pc_v2/")
    assert pc_v2["model"]["predictive_coding"]["vector_control"] is True
    assert pc_v2["model"]["predictive_coding"]["vector_threshold_bias_cap"] == 0.060
    assert pc_v2["model"]["output_guard"]["enabled"] is True

    pc_v21 = load_config("configs/train/distill_bio_wikitext103_pc_v21.yaml")
    assert pc_v21["train"]["resume_checkpoint_dir"].endswith("astl_pc_v2/")
    assert pc_v21["train"]["checkpoint_dir"].endswith("astl_pc_v21/")
    assert pc_v21["train"]["max_steps"] == 7200
    assert pc_v21["distill"]["alpha"] == 0.02
    assert pc_v21["model"]["predictive_coding"]["warmup_steps"] == 0
    assert pc_v21["model"]["output_regularization"]["enabled"] is True
    assert pc_v21["model"]["output_regularization"]["artifact_logit_penalty_weight"] == 0.003

    pc_v22 = load_config("configs/train/distill_bio_wikitext103_pc_v22.yaml")
    assert pc_v22["train"]["resume_checkpoint_dir"].endswith("astl_pc_v21/")
    assert pc_v22["train"]["checkpoint_dir"].endswith("astl_pc_v22/")
    assert pc_v22["train"]["max_steps"] == 7800
    assert pc_v22["train"]["curriculum"]["lr_window"]["start_step"] == 7200
    assert pc_v22["train"]["curriculum"]["lr_window"]["end_step"] == 7800
    assert pc_v22["distill"]["alpha"] == 0.01
    assert pc_v22["model"]["output_regularization"]["pc_feedback_enabled"] is True
    assert pc_v22["model"]["output_regularization"]["pc_feedback_gain"] == 0.75
    assert pc_v22["model"]["output_regularization"]["pressure_denominator"] == 2.0

    pc_v23 = load_config("configs/train/distill_bio_wikitext103_pc_sse_v23.yaml")
    assert pc_v23["train"]["resume_checkpoint_dir"].endswith("astl_pc_v21/")
    assert pc_v23["train"]["checkpoint_dir"].endswith("astl_pc_sse_v23/")
    assert pc_v23["train"]["max_steps"] == 8000
    assert pc_v23["distill"]["alpha"] == 0.0
    assert pc_v23["model"]["tcd_map"]["outcome_credit_enabled"] is True
    assert pc_v23["model"]["predictive_coding"]["tcd_prediction_mix"] == 0.15
    assert pc_v23["model"]["output_regularization"]["outcome_credit"]["enabled"] is True

    pc_v24 = load_config("configs/train/distill_bio_wikitext103_pc_sse_v24.yaml")
    assert pc_v24["train"]["resume_checkpoint_dir"].endswith("astl_pc_v21/")
    assert pc_v24["train"]["checkpoint_dir"].endswith("astl_pc_sse_v24/")
    assert pc_v24["train"]["max_steps"] == 8200
    assert pc_v24["model"]["tcd_map"]["pc_error_credit_gain"] == 0.03
    assert pc_v24["model"]["tcd_map"]["max_credit_delta_per_step"] == 0.015
    assert pc_v24["model"]["tcd_map"]["prediction_hint_gain"] == 0.75
    assert pc_v24["model"]["output_regularization"]["outcome_credit"]["pc_weight"] == 0.10

    pc_v25 = load_config("configs/train/distill_bio_wikitext103_pc_sse_v25.yaml")
    assert pc_v25["train"]["resume_checkpoint_dir"].endswith("astl_pc_sse_v24/")
    assert pc_v25["train"]["checkpoint_dir"].endswith("astl_pc_sse_v25/")
    assert pc_v25["train"]["max_steps"] == 8000
    assert pc_v25["train"]["curriculum"]["lr_window"]["start_step"] == 7400
    assert pc_v25["model"]["output_regularization"]["outcome_credit"]["pc_good_error"] == 0.105
    assert pc_v25["model"]["output_regularization"]["outcome_credit"]["target_confidence_good"] == 0.55

    pc_v27 = load_config("configs/train/distill_bio_wikitext103_pc_sse_v27.yaml")
    assert pc_v27["train"]["resume_checkpoint_dir"].endswith("astl_pc_sse_v26/")
    assert pc_v27["train"]["checkpoint_dir"].endswith("astl_pc_sse_v27/")
    assert pc_v27["train"]["max_steps"] == 9000
    assert pc_v27["train"]["curriculum"]["lr_window"]["start_step"] == 8600
    assert pc_v27["train"]["curriculum"]["lr_window"]["end_step"] == 9000
    assert pc_v27["model"]["tcd_map"]["pc_error_credit_gain"] == 0.035
    assert pc_v27["model"]["output_regularization"]["outcome_credit"]["pc_weight"] == 0.14
    assert pc_v27["model"]["output_regularization"]["outcome_credit"]["pc_positive_requires_target_gate"] is True
    assert pc_v27["model"]["output_regularization"]["outcome_credit"]["symbol_negative_gain"] == 0.045

    pc_v28 = load_config("configs/train/distill_bio_wikitext103_pc_sse_v28.yaml")
    assert pc_v28["train"]["resume_checkpoint_dir"].endswith("astl_pc_sse_v27/")
    assert pc_v28["train"]["checkpoint_dir"].endswith("astl_pc_sse_v28/")
    assert pc_v28["train"]["max_steps"] == 9400
    assert pc_v28["train"]["eval_every"] == 100
    assert pc_v28["train"]["curriculum"]["lr_window"]["start_step"] == 9000
    assert pc_v28["train"]["curriculum"]["lr_window"]["end_step"] == 9400
    assert pc_v28["train"]["curriculum"]["lr_window"]["start_lr"] == 3.5e-6
    assert pc_v28["train"]["curriculum"]["lr_window"]["end_lr"] == 2.4e-6
    assert pc_v28["model"]["tcd_map"]["pc_error_credit_gain"] == 0.045
    assert pc_v28["model"]["output_regularization"]["artifact_logit_penalty_weight"] == 0.0045
    assert pc_v28["model"]["output_regularization"]["repeat_unlikelihood_weight"] == 0.010
    assert pc_v28["model"]["output_regularization"]["outcome_credit"]["pc_weight"] == 0.18
    assert pc_v28["model"]["output_regularization"]["outcome_credit"]["pc_error_credit_gain"] == 0.045
    assert pc_v28["model"]["output_regularization"]["outcome_credit"]["pc_confidence_positive_floor"] == 0.33
    assert pc_v28["model"]["output_regularization"]["outcome_credit"]["pc_attractor_positive_ceiling"] == 0.265
    assert pc_v28["model"]["output_regularization"]["outcome_credit"]["pc_attractor_negative_threshold"] == 0.285
    assert pc_v28["model"]["output_regularization"]["outcome_credit"]["symbol_negative_gain"] == 0.050

    pc_v29 = load_config("configs/train/distill_bio_wikitext103_pc_sse_v29.yaml")
    assert pc_v29["train"]["resume_checkpoint_dir"].endswith("astl_pc_sse_v28/")
    assert pc_v29["train"]["checkpoint_dir"].endswith("astl_pc_sse_v29/")
    assert pc_v29["train"]["max_steps"] == 9800
    assert pc_v29["train"]["curriculum"]["lr_window"]["start_step"] == 9400
    assert pc_v29["train"]["curriculum"]["lr_window"]["end_step"] == 9800
    assert pc_v29["train"]["curriculum"]["lr_window"]["start_lr"] == 3.2e-6
    assert pc_v29["train"]["curriculum"]["lr_window"]["end_lr"] == 2.2e-6
    assert pc_v29["model"]["tcd_map"]["pc_error_credit_gain"] == 0.060
    assert pc_v29["model"]["predictive_coding"]["sequence_samples"] == 8
    assert pc_v29["model"]["predictive_coding"]["control_gain"] == 0.10
    assert pc_v29["model"]["predictive_coding"]["vector_error_center"] == 0.55
    assert pc_v29["model"]["predictive_coding"]["min_scale"] == 0.88
    assert pc_v29["model"]["predictive_coding"]["token_feedback_cap"] == 0.090
    assert pc_v29["model"]["output_regularization"]["outcome_credit"]["pc_weight"] == 0.24
    assert pc_v29["model"]["output_regularization"]["outcome_credit"]["pc_error_credit_gain"] == 0.060
    assert pc_v29["model"]["output_regularization"]["outcome_credit"]["pc_good_error"] == 0.32
    assert pc_v29["model"]["output_regularization"]["outcome_credit"]["pc_high_error"] == 0.72
    assert pc_v29["model"]["output_regularization"]["outcome_credit"]["pc_low_error"] == 0.12

    pc_v30 = load_config("configs/train/distill_bio_wikitext103_pc_sse_v30.yaml")
    assert pc_v30["train"]["resume_checkpoint_dir"].endswith("astl_pc_sse_v29/")
    assert pc_v30["train"]["checkpoint_dir"].endswith("astl_pc_sse_v30/")
    assert pc_v30["train"]["max_steps"] == 10000
    assert pc_v30["train"]["eval_every"] == 100
    assert pc_v30["train"]["reset_predictive_coding_for_eval"] is False
    assert pc_v30["train"]["curriculum"]["lr_window"]["start_step"] == 9600
    assert pc_v30["train"]["curriculum"]["lr_window"]["end_step"] == 10000
    assert pc_v30["train"]["curriculum"]["lr_window"]["start_lr"] == 2.8e-6
    assert pc_v30["train"]["curriculum"]["lr_window"]["end_lr"] == 2.0e-6
    assert pc_v30["model"]["predictive_coding"]["sequence_samples"] == 8

    pc_v31 = load_config("configs/train/distill_bio_wikitext103_pc_sse_v31.yaml")
    assert pc_v31["train"]["resume_checkpoint_dir"].endswith("astl_pc_sse_v30/")
    assert pc_v31["train"]["checkpoint_dir"].endswith("astl_pc_sse_v31/")
    assert pc_v31["train"]["max_steps"] == 10400
    assert pc_v31["train"]["curriculum"]["lr_window"]["start_step"] == 10000
    assert pc_v31["train"]["curriculum"]["lr_window"]["end_step"] == 10400
    assert pc_v31["train"]["curriculum"]["lr_window"]["start_lr"] == 2.6e-6
    assert pc_v31["train"]["curriculum"]["lr_window"]["end_lr"] == 1.9e-6
    assert pc_v31["model"]["predictive_coding"]["progress_cap"] == 0.25
    assert pc_v31["model"]["output_regularization"]["outcome_credit"]["pc_progress_credit_enabled"] is True
    assert pc_v31["model"]["output_regularization"]["outcome_credit"]["pc_progress_credit_gain"] == 0.035
    print("✅ test_config_load PASSED")


def test_create_student_passes_tcd_map_config():
    """Training factory must not silently drop TCD map config."""
    from spike_llm.train.distill import create_student

    config = {
        "model": {
            "n_layer": 1,
            "n_embd": 16,
            "ffn_ratio": 2,
            "vocab_size": 64,
            "alif_kwargs": {"tau": 2.0, "tau_rho": 20.0, "beta_adapt": 0.3},
            "tcd_map": {
                "enabled": True,
                "min_event_rate": 0.003,
                "max_events_per_component": 8,
                "control_dtype": "bfloat16",
            },
        },
        "train": {"param_dtype": "bfloat16"},
    }
    student = create_student(config)
    assert student._tracker.tcd_graph.enabled is True
    assert student._tracker.tcd_graph.config.min_event_rate == 0.003
    print("✅ test_create_student_passes_tcd_map_config PASSED")


def test_predictive_coding_controller_modes_and_caps():
    """PC controller should stay bounded and observe mode must not apply control."""
    from spike_llm.nn.predictive_coding import PredictiveCodingController

    cfg = {
        "enabled": True,
        "mode": "control",
        "warmup_steps": 0,
        "layer_weights": [1.0, 1.0, 0.0],
        "threshold_bias_cap": 0.035,
        "threshold_relief_cap": 0.025,
        "min_scale": 0.92,
        "max_scale": 1.04,
    }
    pc = PredictiveCodingController(n_layers=3, dim=8, config=cfg)
    pc.begin_forward()
    pc.record_layer_state(0, mx.ones((8,), dtype=mx.bfloat16))
    pc.record_layer_state(1, -mx.ones((8,), dtype=mx.bfloat16))
    pc.record_layer_state(2, mx.zeros((8,), dtype=mx.bfloat16))
    pc.end_forward()
    stats = pc.stats()

    assert stats["enabled"] is True
    assert stats["active_control"] is True
    assert stats["scale_min"] >= 0.92
    assert stats["scale_max"] <= 1.04
    assert stats["bias_max"] <= 0.035
    assert stats["bias_min"] >= -0.025
    scale_min_before = stats["scale_min"]
    pc.reset_sequence_state(preserve_controls=True)
    preserved = pc.stats()
    assert preserved["scale_min"] == scale_min_before
    assert preserved["active_control"] is True

    pc.set_mode("observe")
    pc.begin_forward()
    pc.record_layer_state(0, mx.ones((8,), dtype=mx.bfloat16))
    pc.record_layer_state(1, mx.ones((8,), dtype=mx.bfloat16))
    pc.record_layer_state(2, mx.ones((8,), dtype=mx.bfloat16))
    pc.end_forward()
    stats = pc.stats()
    assert stats["mode"] == "observe"
    assert stats["scale_min"] == 1.0
    assert stats["scale_max"] == 1.0
    assert stats["bias_min"] == 0.0
    assert stats["bias_max"] == 0.0
    print("✅ test_predictive_coding_controller_modes_and_caps PASSED")


def test_predictive_coding_vector_control_and_token_feedback():
    """Vector PC should emit BF16 per-neuron controls and react to token attractors."""
    from spike_llm.nn.predictive_coding import PredictiveCodingController

    cfg = {
        "enabled": True,
        "mode": "control",
        "warmup_steps": 0,
        "layer_weights": [1.0, 0.0],
        "vector_control": True,
        "vector_threshold_bias_cap": 0.060,
        "vector_residual_damp_cap": 0.100,
        "min_scale": 0.90,
        "max_scale": 1.04,
        "token_feedback_cap": 0.070,
    }
    pc = PredictiveCodingController(n_layers=2, dim=8, config=cfg)
    pc.observe_token_feedback(repeat_score=1.0, artifact_score=1.0, entropy=0.5, margin=4.0)
    pc.begin_forward()
    pc.record_layer_state(0, mx.arange(8, dtype=mx.float32).astype(mx.bfloat16))
    pc.record_layer_state(1, -mx.arange(8, dtype=mx.float32).astype(mx.bfloat16))
    pc.end_forward()

    bias = pc.threshold_bias(0, "att")
    scale = pc.residual_scale(0, "att")
    stats = pc.stats()
    assert bias.shape == (8,)
    assert scale.shape == (8,)
    assert bias.dtype == mx.bfloat16
    assert scale.dtype == mx.bfloat16
    assert stats["vector_control"] is True
    assert stats["bias_max"] <= 0.0601
    assert stats["scale_min"] >= 0.899
    assert stats["token_feedback_max"] > 0.0
    print("✅ test_predictive_coding_vector_control_and_token_feedback PASSED")


def test_output_attractor_guard_penalizes_artifacts_and_repeats():
    """Generation guard should penalize repeated n-grams and WikiText artifacts."""
    import importlib.util
    import numpy as np

    script_path = os.path.join(os.path.dirname(__file__), "..", "scripts", "generate_astl.py")
    spec = importlib.util.spec_from_file_location("generate_astl", script_path)
    generate_astl = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(generate_astl)

    class TinyTokenizer:
        vocab_size = 8
        def __len__(self):
            return self.vocab_size
        def decode(self, ids, clean_up_tokenization_spaces=False):
            table = ["a", "b", "c", "=", "@", "-", "x", "y"]
            return "".join(table[i] for i in ids)

    guard = generate_astl.OutputAttractorGuard(
        TinyTokenizer(),
        enabled=True,
        min_tokens_before_guard=3,
        recent_window=8,
        artifact_token_penalty=1.8,
        artifact_sequence_penalty=2.2,
        repeated_ngram_penalty=1.4,
        max_total_penalty=3.0,
    )
    logits = np.zeros(8, dtype=np.float32)
    guarded, stats = guard.apply(logits, [0, 1, 0, 1, 3, 3, 3, 4, 5, 4])
    assert guarded[3] < logits[3]
    assert guarded[4] < logits[4]
    assert stats.penalty_max > 0.0
    assert stats.artifact_score > 0.0
    print("✅ test_output_attractor_guard_penalizes_artifacts_and_repeats PASSED")


def test_generation_no_tcd_disables_runtime_tcd_config():
    """--no-tcd should disable the graph, not merely skip sidecar loading."""
    import importlib.util

    script_path = os.path.join(os.path.dirname(__file__), "..", "scripts", "generate_astl.py")
    spec = importlib.util.spec_from_file_location("generate_astl", script_path)
    generate_astl = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(generate_astl)

    config = {
        "model": {
            "n_layer": 2,
            "n_embd": 16,
            "ffn_ratio": 2,
            "vocab_size": 64,
            "tcd_map": {"enabled": True, "max_events_per_component": 384},
        },
        "train": {"checkpoint_dir": "unused"},
    }
    disabled = generate_astl.disable_tcd_in_config(config)
    assert config["model"]["tcd_map"]["enabled"] is True
    assert disabled["model"]["tcd_map"]["enabled"] is False
    assert disabled["model"]["tcd_map"]["max_events_per_component"] == 384
    print("✅ test_generation_no_tcd_disables_runtime_tcd_config PASSED")


def test_create_student_passes_predictive_coding_config():
    """Training factory must wire predictive-coding config into ASTLModel."""
    from spike_llm.train.distill import create_student

    config = {
        "model": {
            "n_layer": 2,
            "n_embd": 16,
            "ffn_ratio": 2,
            "vocab_size": 64,
            "alif_kwargs": {"tau": 2.0, "tau_rho": 20.0, "beta_adapt": 0.3},
            "predictive_coding": {
                "enabled": True,
                "mode": "control",
                "warmup_steps": 0,
                "layer_weights": [1.0, 0.0],
            },
        },
        "train": {"param_dtype": "bfloat16"},
    }
    student = create_student(config)
    student.reset_state()
    logits = student(mx.array([1, 2, 3], dtype=mx.int32))
    mx.eval(logits)
    stats = student.get_predictive_coding_stats()
    assert logits.shape == (3, 64)
    assert stats["enabled"] is True
    assert stats["mode"] == "control"
    assert stats["updates"] >= 1.0
    print("✅ test_create_student_passes_predictive_coding_config PASSED")


def test_causal_pc_adapter_adds_trainable_loss_and_shifted_seed():
    """Causal PC adapter must be trainable and use upper[t-1], not same-token upper."""
    from spike_llm.nn.astl_model import ASTLModel

    base_cfg = {
        "n_layer": 2,
        "n_embd": 16,
        "ffn_ratio": 2,
        "vocab_size": 64,
        "alif_kwargs": {"tau": 2.0, "tau_rho": 20.0, "beta_adapt": 0.3},
        "predictive_coding": {
            "enabled": True,
            "mode": "observe",
            "warmup_steps": 0,
            "layer_weights": [1.0, 0.0],
        },
    }
    without_adapter = ASTLModel(base_cfg)
    with_adapter = ASTLModel({
        **base_cfg,
        "predictive_coding": {
            **base_cfg["predictive_coding"],
            "causal_adapter": {
                "enabled": True,
                "rank": 4,
                "detach_inputs": True,
                "detach_targets": True,
            },
        },
    })
    upper = mx.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=mx.float32)
    shifted, valid = with_adapter._pc_adapter.shifted_upper(upper)
    mx.eval(shifted)

    assert with_adapter.count_params() > without_adapter.count_params()
    assert valid == 2.0 / 3.0
    expected_shifted = mx.array([[0.0, 0.0], [1.0, 2.0], [3.0, 4.0]], dtype=mx.float32)
    assert bool(mx.all(mx.isclose(shifted, expected_shifted)).item())

    with_adapter.reset_state()
    logits = with_adapter(mx.array([1, 2, 3, 4], dtype=mx.int32))
    adapter_loss = with_adapter.predictive_coding_adapter_loss()
    mx.eval(logits, adapter_loss)
    adapter_stats = with_adapter.get_predictive_coding_adapter_stats()
    pc_stats = with_adapter.get_predictive_coding_stats()

    assert logits.shape == (4, 64)
    assert adapter_loss.item() > 0.0
    assert adapter_stats["valid_fraction"] > 0.0
    assert pc_stats["source_learned_causal_topdown_fraction"] >= 0.0
    print("✅ test_causal_pc_adapter_adds_trainable_loss_and_shifted_seed PASSED")


def test_causal_pc_adapter_loss_updates_adapter_only_when_detached():
    """Adapter auxiliary loss should train adapter params without pulling backbone early."""
    from spike_llm.nn.astl_model import ASTLModel

    model = ASTLModel({
        "n_layer": 2,
        "n_embd": 16,
        "ffn_ratio": 2,
        "vocab_size": 64,
        "alif_kwargs": {"tau": 2.0, "tau_rho": 20.0, "beta_adapt": 0.3},
        "predictive_coding": {
            "enabled": True,
            "mode": "observe",
            "warmup_steps": 0,
            "layer_weights": [1.0, 0.0],
            "causal_adapter": {
                "enabled": True,
                "rank": 4,
                "detach_inputs": True,
                "detach_targets": True,
            },
        },
    })

    def adapter_loss_fn(m, tokens):
        _ = m(tokens)
        return m.predictive_coding_adapter_loss()

    loss, grads = nn.value_and_grad(model, adapter_loss_fn)(
        model,
        mx.array([1, 2, 3, 4, 5], dtype=mx.int32),
    )
    mx.eval(loss)
    adapter_grad = 0.0
    other_grad = 0.0
    for name, grad in nn.utils.tree_flatten(grads):
        total = mx.sum(mx.abs(grad.astype(mx.float32)))
        mx.eval(total)
        if "pc_adapter" in name:
            adapter_grad += float(total.item())
        else:
            other_grad += float(total.item())

    assert loss.item() > 0.0
    assert adapter_grad > 0.0
    assert other_grad == 0.0
    print("✅ test_causal_pc_adapter_loss_updates_adapter_only_when_detached PASSED")


def test_evaluate_restores_predictive_coding_runtime_state():
    """Validation should not push PC back into warm mode or overwrite slow controls."""
    from spike_llm.nn.astl_model import ASTLModel
    from spike_llm.train.distill import evaluate

    model = ASTLModel({
        "n_layer": 2,
        "n_embd": 16,
        "ffn_ratio": 2,
        "vocab_size": 32,
        "alif_kwargs": {"tau": 2.0, "tau_rho": 20.0, "beta_adapt": 0.3},
        "predictive_coding": {
            "enabled": True,
            "mode": "control",
            "warmup_steps": 0,
            "layer_weights": [1.0, 0.0],
        },
    })
    model.reset_state(reset_predictive_coding=False)
    logits = model(mx.array([1, 2, 3], dtype=mx.int32))
    mx.eval(logits)
    before = model.get_predictive_coding_stats()
    val = evaluate(
        model,
        [mx.array([1, 2, 3, 4], dtype=mx.int32)],
        reset_predictive_coding=False,
    )
    after = model.get_predictive_coding_stats()
    assert val > 0.0
    assert after["updates"] == before["updates"]
    assert after["active_control"] == before["active_control"]
    print("✅ test_evaluate_restores_predictive_coding_runtime_state PASSED")


def test_checkpoint_saves_and_loads_tcd_sidecar():
    """Checkpoint sidecar must preserve compact TCD state without bloating weights."""
    from spike_llm.train.distill import create_student, save_checkpoint, load_checkpoint
    import mlx.optimizers as optim

    config = {
        "model": {
            "n_layer": 1,
            "n_embd": 16,
            "ffn_ratio": 2,
            "vocab_size": 64,
            "alif_kwargs": {"tau": 2.0, "tau_rho": 20.0, "beta_adapt": 0.3},
            "tcd_map": {
                "enabled": True,
                "min_event_rate": 0.01,
                "max_events_per_component": 8,
                "storage_backend": "compact",
            },
        },
        "train": {"param_dtype": "bfloat16"},
    }
    policy = {"save_tcd_state": True, "load_tcd_state": True, "tcd_state_tags": ["best"]}
    student = create_student(config)
    optimizer = optim.Adafactor(learning_rate=1e-4)
    optimizer.init(student.trainable_parameters())
    student._tracker.tcd_graph.update_from_snapshot({
        (0, "att"): [(0, 1.0), (1, 0.8), (2, 0.7), (3, 0.6)]
    })
    student._tracker.tcd_graph.update_from_snapshot({
        (0, "att"): [(2, 0.9), (3, 0.8), (4, 0.7), (5, 0.6)]
    })

    with tempfile.TemporaryDirectory() as tmp:
        save_checkpoint(
            student,
            optimizer,
            12,
            3,
            1.23,
            tmp,
            "best",
            checkpoint_policy=policy,
        )
        assert os.path.exists(os.path.join(tmp, "best_tcd.pkl.gz"))

        restored = create_student(config)
        restored_optimizer = optim.Adafactor(learning_rate=1e-4)
        restored_optimizer.init(restored.trainable_parameters())
        loaded = load_checkpoint(
            restored,
            restored_optimizer,
            tmp,
            "best",
            checkpoint_policy=policy,
        )

    assert loaded == (12, 3, 1.23)
    assert restored.get_tcd_stats()["edges"] == student.get_tcd_stats()["edges"]
    assert restored.get_tcd_stats()["assembly_count"] == student.get_tcd_stats()["assembly_count"]
    print("✅ test_checkpoint_saves_and_loads_tcd_sidecar PASSED")


def test_non_strict_checkpoint_skips_mismatched_optimizer_state():
    """Adding PC adapter params must not reuse an optimizer state from the old param tree."""
    from spike_llm.train.distill import create_student, save_checkpoint, load_checkpoint
    import mlx.optimizers as optim

    base_model = {
        "n_layer": 2,
        "n_embd": 16,
        "ffn_ratio": 2,
        "vocab_size": 64,
        "alif_kwargs": {"tau": 2.0, "tau_rho": 20.0, "beta_adapt": 0.3},
        "predictive_coding": {
            "enabled": True,
            "mode": "observe",
            "warmup_steps": 0,
            "layer_weights": [1.0, 0.0],
        },
    }
    base_cfg = {"model": base_model, "train": {"param_dtype": "bfloat16"}}
    adapter_cfg = {
        "model": {
            **base_model,
            "predictive_coding": {
                **base_model["predictive_coding"],
                "causal_adapter": {
                    "enabled": True,
                    "rank": 4,
                    "detach_inputs": True,
                    "detach_targets": True,
                },
            },
        },
        "train": {"param_dtype": "bfloat16"},
    }

    source = create_student(base_cfg)
    source_optimizer = optim.Adafactor(learning_rate=1e-4)
    source_optimizer.init(source.trainable_parameters())

    with tempfile.TemporaryDirectory() as tmp:
        save_checkpoint(source, source_optimizer, 7, 7, 9.0, tmp, "best")

        restored = create_student(adapter_cfg)
        restored_optimizer = optim.Adafactor(learning_rate=1e-4)
        loaded = load_checkpoint(
            restored,
            restored_optimizer,
            tmp,
            "best",
            checkpoint_policy={"strict_model_load": False},
        )

    assert loaded == (7, 7, 9.0)
    opt_keys = [name for name, _ in nn.utils.tree_flatten(restored_optimizer.state)]
    assert "step" in opt_keys
    assert not any(name.startswith("pc_adapter.") for name in opt_keys)
    assert any(name.startswith("pc_adapter.") for name, _ in nn.utils.tree_flatten(restored.parameters()))
    print("✅ test_non_strict_checkpoint_skips_mismatched_optimizer_state PASSED")


def test_generation_sampling_filters():
    """Generation smoke helper should respect top-k and top-p filtering."""
    import importlib.util
    import numpy as np
    import mlx.core as mx

    script_path = os.path.join(os.path.dirname(__file__), "..", "scripts", "generate_astl.py")
    spec = importlib.util.spec_from_file_location("generate_astl", script_path)
    generate_astl = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(generate_astl)

    logits = np.array([0.0, 1.0, 2.0, 3.0], dtype=np.float32)
    filtered = generate_astl._top_k_top_p_filter(logits, top_k=2, top_p=1.0)
    assert np.isneginf(filtered[0])
    assert np.isneginf(filtered[1])
    assert np.isfinite(filtered[2])
    assert np.isfinite(filtered[3])

    rng = np.random.default_rng(123)
    for _ in range(20):
        token = generate_astl.sample_token(
            mx.array(logits),
            temperature=1.0,
            top_k=1,
            top_p=1.0,
            greedy=False,
            rng=rng,
        )
        assert token == 3

    assert generate_astl.sample_token(
        mx.array(logits),
        temperature=1.0,
        top_k=0,
        top_p=1.0,
        greedy=True,
        rng=rng,
    ) == 3
    print("✅ test_generation_sampling_filters PASSED")


# ─── Runner ─────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("ASTL Phase A5 — Training Infrastructure Tests")
    print("=" * 60)

    test_distill_loss_shape()
    test_distill_loss_gradient()
    test_cross_entropy_loss()
    test_output_regularization_loss_penalizes_only_competitive_attractors()
    test_output_attractor_pressure_reports_competitive_artifacts_and_repeats()
    test_symbol_negative_pressure_spares_true_symbol_targets()
    test_pc_component_valence_requires_target_gate_and_supports_symbol_negative()
    test_predictive_coding_sequence_samples_token_local_state()
    test_predictive_coding_sequence_does_not_self_predict_on_cold_start()
    test_outcome_credit_signal_turns_output_quality_into_valence()
    test_target_clamped_credit_reinforces_only_safe_targets()
    test_distill_loss_alpha_effect()
    test_full_training_step()
    test_config_load()
    test_create_student_passes_tcd_map_config()
    test_predictive_coding_controller_modes_and_caps()
    test_predictive_coding_vector_control_and_token_feedback()
    test_output_attractor_guard_penalizes_artifacts_and_repeats()
    test_generation_no_tcd_disables_runtime_tcd_config()
    test_create_student_passes_predictive_coding_config()
    test_evaluate_restores_predictive_coding_runtime_state()
    test_checkpoint_saves_and_loads_tcd_sidecar()
    test_generation_sampling_filters()

    print("=" * 60)
    print("ALL A5 TRAINING TESTS PASSED ✅")
    print("=" * 60)
