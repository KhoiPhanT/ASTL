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

import mlx.core as mx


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
