"""
Unit tests cho A5 Training Infrastructure.

Kiểm tra:
1. distill_loss: shape, gradient flow, giá trị hợp lý
2. cross_entropy_loss: tương thích
3. Training step end-to-end (small scale, fake teacher)
4. Config load
"""

import mlx.core as mx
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
    print("✅ test_config_load PASSED")


# ─── Runner ─────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("ASTL Phase A5 — Training Infrastructure Tests")
    print("=" * 60)

    test_distill_loss_shape()
    test_distill_loss_gradient()
    test_cross_entropy_loss()
    test_distill_loss_alpha_effect()
    test_full_training_step()
    test_config_load()

    print("=" * 60)
    print("ALL A5 TRAINING TESTS PASSED ✅")
    print("=" * 60)
