"""
Distillation loss — KL divergence + Cross-Entropy.

Loss = α × KL(teacher_soft, student_soft) × T² + (1-α) × CE(student, target)

QUAN TRỌNG: Tất cả tính toán loss trong float32 để đảm bảo numerical stability.
Model weights cũng float32 (MLX optimizer yêu cầu). Upcast logits.astype(float32)
trong forward_token() là no-op nhưng giữ lại phòng trường hợp future mixed-precision.

Ref: Hinton et al. "Distilling the Knowledge in a Neural Network" (2015)
Ref: plan.md Phase A — A5
"""

from __future__ import annotations

from dataclasses import dataclass

import mlx.core as mx


@dataclass(frozen=True)
class TargetEvidence:
    """Target-token evidence and top-1 attractor diagnostics."""

    target_logprob: mx.array
    target_margin: mx.array
    target_rank_proxy: mx.array
    top1_is_target: mx.array
    top1_is_artifact: mx.array
    top1_is_generic: mx.array
    artifact_negative_pressure: mx.array
    generic_negative_pressure: mx.array


def distill_loss(
    student_logits: mx.array,
    teacher_logits: mx.array,
    target_ids: mx.array,
    *,
    alpha: float = 0.7,
    temperature: float = 4.0,
    return_components: bool = False,
) -> mx.array | tuple[mx.array, mx.array, mx.array]:
    """
    Knowledge Distillation loss — numerically stable.

    Upcast logits to float32 before softmax/log to prevent
    float16 overflow (exp of large logits → inf → NaN).
    """
    T_seq = student_logits.shape[0]

    # === CRITICAL: Upcast to float32 for numerical stability ===
    s_logits = student_logits.astype(mx.float32)
    t_logits = teacher_logits.astype(mx.float32)

    # CRITICAL NaN Shield: Clip logits to prevent float32 exponent overflow (exp(50) -> 5.18e21 is safe)
    s_logits = mx.clip(s_logits, -50.0, 50.0)
    t_logits = mx.clip(t_logits, -50.0, 50.0)

    # ─── KL Divergence (soft targets) ───
    soft_teacher = mx.softmax(t_logits / temperature, axis=-1)
    log_soft_student = mx.log(
        mx.softmax(s_logits / temperature, axis=-1) + 1e-8
    )

    kl = -mx.sum(soft_teacher * log_soft_student) / T_seq
    kl = kl * (temperature ** 2)

    # ─── Cross-Entropy (hard targets) ───
    log_probs = mx.log(mx.softmax(s_logits, axis=-1) + 1e-8)
    ce = -mx.mean(
        mx.take_along_axis(log_probs, target_ids.reshape(T_seq, 1), axis=1)
    )

    total_loss = alpha * kl + (1.0 - alpha) * ce
    if return_components:
        return total_loss, kl, ce
    return total_loss


def cross_entropy_loss(
    logits: mx.array,
    targets: mx.array,
) -> mx.array:
    """Standard cross-entropy loss — numerically stable."""
    T_seq = logits.shape[0]
    # Upcast for numerical stability
    logits_f32 = logits.astype(mx.float32)
    # Clip to prevent overflow
    logits_f32 = mx.clip(logits_f32, -50.0, 50.0)
    log_probs = mx.log(mx.softmax(logits_f32, axis=-1) + 1e-8)
    return -mx.mean(
        mx.take_along_axis(log_probs, targets.reshape(T_seq, 1), axis=1)
    )


def output_regularization_loss(
    logits: mx.array,
    targets: mx.array,
    *,
    input_ids: mx.array | None = None,
    artifact_token_ids: tuple[int, ...] | list[int] = (),
    artifact_weight: float = 0.0,
    repeat_weight: float = 0.0,
    margin: float = 0.0,
) -> mx.array:
    """Small anti-attractor loss for output artifacts and immediate repeats.

    The penalty is margin-based against the true target logit, so it is active
    only when an unwanted attractor is competitive with the supervised target.
    """
    logits_f32 = mx.clip(logits.astype(mx.float32), -50.0, 50.0)
    targets_i = targets.astype(mx.int32)
    target_logits = mx.take_along_axis(
        logits_f32, targets_i.reshape(targets_i.shape[0], 1), axis=1
    ).reshape(targets_i.shape[0])
    total = mx.array(0.0, dtype=mx.float32)

    if artifact_weight > 0.0 and artifact_token_ids:
        ids = mx.array([int(i) for i in artifact_token_ids], dtype=mx.int32)
        artifact_logits = mx.take(logits_f32, ids, axis=1)
        max_artifact = mx.max(artifact_logits, axis=1)
        target_matches = mx.sum(
            targets_i.reshape((-1, 1)) == ids.reshape((1, -1)), axis=1
        ).astype(mx.float32)
        non_target_artifact = 1.0 - mx.minimum(target_matches, 1.0)
        artifact_penalty = mx.maximum(max_artifact - target_logits + margin, 0.0)
        total = total + artifact_weight * mx.mean(artifact_penalty * non_target_artifact)

    if repeat_weight > 0.0 and input_ids is not None:
        prev_ids = input_ids.astype(mx.int32)
        repeat_logits = mx.take_along_axis(
            logits_f32, prev_ids.reshape(prev_ids.shape[0], 1), axis=1
        ).reshape(prev_ids.shape[0])
        non_target_repeat = (targets_i != prev_ids).astype(mx.float32)
        repeat_penalty = mx.maximum(repeat_logits - target_logits + margin, 0.0)
        total = total + repeat_weight * mx.mean(repeat_penalty * non_target_repeat)

    return total


def output_attractor_pressure(
    logits: mx.array,
    targets: mx.array,
    *,
    input_ids: mx.array | None = None,
    artifact_token_ids: tuple[int, ...] | list[int] = (),
    margin: float = 0.0,
    pressure_denominator: float = 2.0,
) -> tuple[mx.array, mx.array]:
    """Return non-loss artifact/repeat pressure signals for PC feedback.

    Scores are sequence means in [0, 1].  They intentionally use the same
    margin competition as output_regularization_loss, but without loss weights.
    """
    logits_f32 = mx.clip(logits.astype(mx.float32), -50.0, 50.0)
    targets_i = targets.astype(mx.int32)
    target_logits = mx.take_along_axis(
        logits_f32, targets_i.reshape(targets_i.shape[0], 1), axis=1
    ).reshape(targets_i.shape[0])
    denom = max(1e-6, float(pressure_denominator))

    artifact_pressure = mx.array(0.0, dtype=mx.float32)
    if artifact_token_ids:
        ids = mx.array([int(i) for i in artifact_token_ids], dtype=mx.int32)
        artifact_logits = mx.take(logits_f32, ids, axis=1)
        max_artifact = mx.max(artifact_logits, axis=1)
        target_matches = mx.sum(
            targets_i.reshape((-1, 1)) == ids.reshape((1, -1)), axis=1
        ).astype(mx.float32)
        non_target_artifact = 1.0 - mx.minimum(target_matches, 1.0)
        artifact_competition = mx.maximum(max_artifact - target_logits + margin, 0.0)
        artifact_pressure = mx.mean(
            mx.minimum(artifact_competition / denom, 1.0) * non_target_artifact
        )

    repeat_pressure = mx.array(0.0, dtype=mx.float32)
    if input_ids is not None:
        prev_ids = input_ids.astype(mx.int32)
        repeat_logits = mx.take_along_axis(
            logits_f32, prev_ids.reshape(prev_ids.shape[0], 1), axis=1
        ).reshape(prev_ids.shape[0])
        non_target_repeat = (targets_i != prev_ids).astype(mx.float32)
        repeat_competition = mx.maximum(repeat_logits - target_logits + margin, 0.0)
        repeat_pressure = mx.mean(
            mx.minimum(repeat_competition / denom, 1.0) * non_target_repeat
        )

    return repeat_pressure, artifact_pressure


def target_evidence(
    logits: mx.array,
    targets: mx.array,
    *,
    artifact_token_ids: tuple[int, ...] | list[int] = (),
    generic_token_ids: tuple[int, ...] | list[int] = (),
    bad_margin_threshold: float = -3.0,
    bad_rank_threshold: float = 0.20,
) -> TargetEvidence:
    """Return target-aware credit evidence for positive and negative streams.

    Rank proxy is the mean fraction of vocabulary logits above the target logit.
    Lower is better, and 0.0 means target is top-1 for every token.
    """
    logits_f32 = mx.clip(logits.astype(mx.float32), -50.0, 50.0)
    targets_i = targets.astype(mx.int32)
    seq_len = targets_i.shape[0]
    target_logits = mx.take_along_axis(
        logits_f32, targets_i.reshape(seq_len, 1), axis=1
    ).reshape(seq_len)
    top1 = mx.argmax(logits_f32, axis=1).astype(mx.int32)
    top1_is_target_per_token = top1 == targets_i
    vocab = logits_f32.shape[-1]
    token_ids = mx.arange(vocab, dtype=mx.int32)
    non_target_mask = token_ids.reshape((1, vocab)) != targets_i.reshape((-1, 1))
    other_logits = mx.max(
        mx.where(non_target_mask, logits_f32, mx.array(-50.0, dtype=mx.float32)),
        axis=1,
    )
    target_margin_per_token = target_logits - other_logits

    log_probs = logits_f32 - mx.logsumexp(logits_f32, axis=-1, keepdims=True)
    target_logprob = mx.mean(
        mx.take_along_axis(log_probs, targets_i.reshape(seq_len, 1), axis=1)
    )
    target_margin = mx.mean(target_margin_per_token)
    rank_proxy_per_token = mx.mean((logits_f32 > target_logits.reshape(seq_len, 1)).astype(mx.float32), axis=1)
    target_rank_proxy = mx.mean(rank_proxy_per_token)
    top1_is_target = mx.mean(top1_is_target_per_token.astype(mx.float32))

    evidence_bad = (
        (target_margin_per_token <= float(bad_margin_threshold))
        | (rank_proxy_per_token >= float(bad_rank_threshold))
    ).astype(mx.float32)

    top1_is_artifact = mx.array(0.0, dtype=mx.float32)
    artifact_negative_pressure = mx.array(0.0, dtype=mx.float32)
    if artifact_token_ids:
        ids = mx.array([int(i) for i in artifact_token_ids], dtype=mx.int32)
        top1_matches = mx.sum(top1.reshape((-1, 1)) == ids.reshape((1, -1)), axis=1).astype(mx.float32)
        target_matches = mx.sum(targets_i.reshape((-1, 1)) == ids.reshape((1, -1)), axis=1).astype(mx.float32)
        wrong_artifact = mx.minimum(top1_matches, 1.0) * (1.0 - mx.minimum(target_matches, 1.0))
        top1_is_artifact = mx.mean(wrong_artifact)
        artifact_negative_pressure = mx.mean(wrong_artifact)

    top1_is_generic = mx.array(0.0, dtype=mx.float32)
    generic_negative_pressure = mx.array(0.0, dtype=mx.float32)
    if generic_token_ids:
        ids = mx.array([int(i) for i in generic_token_ids], dtype=mx.int32)
        top1_matches = mx.sum(top1.reshape((-1, 1)) == ids.reshape((1, -1)), axis=1).astype(mx.float32)
        target_matches = mx.sum(targets_i.reshape((-1, 1)) == ids.reshape((1, -1)), axis=1).astype(mx.float32)
        wrong_generic = (
            mx.minimum(top1_matches, 1.0)
            * (1.0 - mx.minimum(target_matches, 1.0))
            * evidence_bad
        )
        top1_is_generic = mx.mean(wrong_generic)
        generic_negative_pressure = mx.mean(wrong_generic)

    return TargetEvidence(
        target_logprob=target_logprob,
        target_margin=target_margin,
        target_rank_proxy=target_rank_proxy,
        top1_is_target=top1_is_target,
        top1_is_artifact=top1_is_artifact,
        top1_is_generic=top1_is_generic,
        artifact_negative_pressure=artifact_negative_pressure,
        generic_negative_pressure=generic_negative_pressure,
    )


def symbol_negative_pressure(
    logits: mx.array,
    targets: mx.array,
    *,
    artifact_token_ids: tuple[int, ...] | list[int] = (),
    margin: float = 0.0,
    pressure_denominator: float = 2.0,
) -> mx.array:
    """Artifact-token competition signal for durable negative credit.

    This is intentionally not an output patch.  It identifies cases where a
    known bad symbol attractor is competing with the supervised target, while
    sparing examples where the target itself is that symbol.
    """
    if not artifact_token_ids:
        return mx.array(0.0, dtype=mx.float32)

    logits_f32 = mx.clip(logits.astype(mx.float32), -50.0, 50.0)
    targets_i = targets.astype(mx.int32)
    target_logits = mx.take_along_axis(
        logits_f32, targets_i.reshape(targets_i.shape[0], 1), axis=1
    ).reshape(targets_i.shape[0])
    ids = mx.array([int(i) for i in artifact_token_ids], dtype=mx.int32)
    artifact_logits = mx.take(logits_f32, ids, axis=1)
    max_artifact = mx.max(artifact_logits, axis=1)
    target_matches = mx.sum(
        targets_i.reshape((-1, 1)) == ids.reshape((1, -1)), axis=1
    ).astype(mx.float32)
    non_target_artifact = 1.0 - mx.minimum(target_matches, 1.0)
    denom = max(1e-6, float(pressure_denominator))
    competition = mx.maximum(max_artifact - target_logits + float(margin), 0.0)
    return mx.mean(mx.minimum(competition / denom, 1.0) * non_target_artifact)


def outcome_credit_signal(
    logits: mx.array,
    targets: mx.array,
    *,
    repeat_pressure: mx.array | None = None,
    artifact_pressure: mx.array | None = None,
    margin_scale: float = 4.0,
    surprise_scale: float = 8.0,
    attractor_weight: float = 0.70,
) -> tuple[mx.array, mx.array, mx.array, mx.array, mx.array]:
    """Three-factor scalar credit for TCD/SSE.

    Returns (surprise, confidence, margin, attractor_pressure, valence).
    Positive valence reinforces recently eligible TCD edges; negative valence
    weakens the edges that participated in bad output attractors.
    """
    logits_f32 = mx.clip(logits.astype(mx.float32), -50.0, 50.0)
    targets_i = targets.astype(mx.int32)
    target_logits = mx.take_along_axis(
        logits_f32, targets_i.reshape(targets_i.shape[0], 1), axis=1
    ).reshape(targets_i.shape[0])

    vocab = logits_f32.shape[-1]
    token_ids = mx.arange(vocab, dtype=mx.int32)
    non_target_mask = token_ids.reshape((1, vocab)) != targets_i.reshape((-1, 1))
    masked_logits = mx.where(non_target_mask, logits_f32, mx.array(-50.0, dtype=mx.float32))
    other_logits = mx.max(masked_logits, axis=1)
    margin_per_token = target_logits - other_logits
    margin = mx.mean(margin_per_token)
    confidence = mx.mean(mx.sigmoid(margin_per_token / max(1e-6, margin_scale)))

    log_probs = logits_f32 - mx.logsumexp(logits_f32, axis=-1, keepdims=True)
    ce = -mx.take_along_axis(
        log_probs, targets_i.reshape(targets_i.shape[0], 1), axis=1
    ).reshape(targets_i.shape[0])
    surprise = mx.minimum(mx.mean(ce) / max(1e-6, surprise_scale), 1.0)

    repeat = repeat_pressure if repeat_pressure is not None else mx.array(0.0, dtype=mx.float32)
    artifact = artifact_pressure if artifact_pressure is not None else mx.array(0.0, dtype=mx.float32)
    attractor = mx.minimum(mx.maximum(repeat, artifact), 1.0)

    margin_score = mx.tanh(margin / max(1e-6, margin_scale))
    surprise_penalty = mx.maximum(surprise - 0.65, 0.0)
    valence = margin_score - attractor_weight * attractor - 0.25 * surprise_penalty
    valence = mx.minimum(mx.maximum(valence, -1.0), 1.0)
    return surprise, confidence, margin, attractor, valence


def outcome_credit_components(
    logits: mx.array,
    targets: mx.array,
    *,
    repeat_pressure: mx.array | None = None,
    artifact_pressure: mx.array | None = None,
    margin_scale: float = 4.0,
    surprise_scale: float = 8.0,
    attractor_weight: float = 0.70,
    task_weight: float = 0.65,
    attractor_component_weight: float = 0.25,
    pc_weight: float = 0.10,
    pc_valence: mx.array | None = None,
) -> tuple[mx.array, mx.array, mx.array, mx.array, mx.array, mx.array, mx.array, mx.array]:
    """Return decomposed credit signals for TCD/SSE.

    Components are (surprise, confidence, margin, attractor, task_valence,
    attractor_valence, pc_valence, total_valence).
    """
    surprise, confidence, margin, attractor, _legacy = outcome_credit_signal(
        logits,
        targets,
        repeat_pressure=repeat_pressure,
        artifact_pressure=artifact_pressure,
        margin_scale=margin_scale,
        surprise_scale=surprise_scale,
        attractor_weight=attractor_weight,
    )
    margin_score = mx.tanh(margin / max(1e-6, margin_scale))
    surprise_penalty = mx.maximum(surprise - 0.65, 0.0)
    task_valence = mx.minimum(mx.maximum(margin_score - 0.25 * surprise_penalty, -1.0), 1.0)
    attractor_valence = -mx.minimum(mx.maximum(attractor_weight * attractor, 0.0), 1.0)
    pc_part = pc_valence if pc_valence is not None else mx.array(0.0, dtype=mx.float32)
    total = (
        float(task_weight) * task_valence
        + float(attractor_component_weight) * attractor_valence
        + float(pc_weight) * pc_part
    )
    total = mx.minimum(mx.maximum(total, -1.0), 1.0)
    return surprise, confidence, margin, attractor, task_valence, attractor_valence, pc_part, total


def target_clamped_credit(
    *,
    surprise: mx.array,
    confidence: mx.array,
    margin: mx.array,
    attractor: mx.array,
    confidence_floor: float = 0.30,
    confidence_good: float = 0.55,
    attractor_gate: float = 0.55,
    margin_gate: float = -5.0,
    surprise_gate: float = 0.85,
    surprise_damp: float = 0.50,
) -> tuple[mx.array, mx.array]:
    """Positive, target-clamped SSE credit and its learning gate.

    This is deliberately separate from free-running negative credit: the TCD
    graph should reinforce recent links only when the supervised target is
    competitive enough and bad output attractors are not dominating.
    """
    conf_span = max(1e-6, float(confidence_good) - float(confidence_floor))
    target = mx.minimum(
        mx.maximum((confidence - float(confidence_floor)) / conf_span, 0.0),
        1.0,
    )
    target = target * (1.0 - mx.minimum(mx.maximum(attractor, 0.0), 1.0))
    target = mx.where(surprise > float(surprise_gate), target * float(surprise_damp), target)
    gate = (
        (attractor <= float(attractor_gate))
        & (margin >= float(margin_gate))
        & (target >= 0.05)
    ).astype(mx.float32)
    target = mx.minimum(mx.maximum(target * gate, 0.0), 1.0)
    return target, gate
