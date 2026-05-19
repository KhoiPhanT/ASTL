"""
Unit tests cho ASTLModel (nn.Module).

Kiểm tra:
1. Forward pass shape đúng (single token + sequence)
2. Parameter count
3. Thalamic Gate hoạt động trong model
4. ISAL tracker ghi sparsity
5. nn.value_and_grad chạy được (gradient flow)
6. Adafactor update hoạt động
"""

import mlx.core as mx
import mlx.nn as nn


SMALL_CONFIG = {
    "n_layer": 2,
    "n_embd": 32,
    "ffn_ratio": 4,
    "vocab_size": 100,
    "alif_kwargs": {"tau": 2.0, "tau_rho": 20.0, "beta_adapt": 0.3},
    "gate_kwargs": {"threshold": 0.05, "max_passes": 4},
    "ei_ratio": 0.2,
}


def test_model_init():
    """Model khởi tạo đúng."""
    from spike_llm.nn.astl_model import ASTLModel

    model = ASTLModel(SMALL_CONFIG)
    n_params = model.count_params()
    print(f"   Small model params: {n_params:,}")
    assert n_params > 0, "Phải có params"
    # 2 layers, D=32, FFN=128: ~= 2*(4*32² + 9*32²) + 100*32 + 32*100 ≈ 2*13*1024 + 6400 ≈ 33K
    assert n_params > 10_000, f"Quá ít params: {n_params}"
    print(f"✅ test_model_init PASSED ({n_params:,} params)")


def test_forward_single_token():
    """Forward 1 token cho logits đúng shape."""
    from spike_llm.nn.astl_model import ASTLModel

    model = ASTLModel(SMALL_CONFIG)
    model.reset_state()

    token = mx.array(5)
    logits = model.forward_token(token)
    mx.eval(logits)

    assert logits.shape == (100,), f"Shape sai: {logits.shape}"
    # Logits phải là số thực (không NaN)
    assert not mx.any(mx.isnan(logits)).item(), "Có NaN!"
    print("✅ test_forward_single_token PASSED")


def test_forward_sequence():
    """Forward sequence cho logits đúng shape."""
    from spike_llm.nn.astl_model import ASTLModel

    model = ASTLModel(SMALL_CONFIG)
    model.reset_state()

    tokens = mx.array([1, 5, 10, 20, 50])  # 5 tokens
    logits = model(tokens)
    mx.eval(logits)

    assert logits.shape == (5, 100), f"Shape sai: {logits.shape}"
    assert not mx.any(mx.isnan(logits)).item(), "Có NaN!"
    print("✅ test_forward_sequence PASSED")


def test_thalamic_gate_in_model():
    """Gate ghi pass counts khi forward."""
    from spike_llm.nn.astl_model import ASTLModel

    model = ASTLModel(SMALL_CONFIG)
    model.reset_state()

    # Forward vài tokens
    for tok_id in [1, 2, 3, 4, 5]:
        logits = model.forward_token(mx.array(tok_id))
        mx.eval(logits)

    avg = model._gate.avg_passes()
    dist = model._gate.pass_distribution()
    assert avg > 0, f"avg_passes phải > 0: {avg}"
    assert len(dist) > 0, "Distribution phải có entries"
    print(f"✅ test_thalamic_gate_in_model PASSED (avg={avg:.1f}, dist={dist})")


def test_isal_tracker_in_model():
    """ISAL tracker ghi sparsity khi forward."""
    from spike_llm.nn.astl_model import ASTLModel

    model = ASTLModel(SMALL_CONFIG)
    model.reset_state()

    for tok_id in [1, 2, 3]:
        model.forward_token(mx.array(tok_id))

    avg_sp = model._tracker.get_avg_sparsity()
    # Sparsity phải trong [0, 1]
    assert 0.0 <= avg_sp <= 1.0, f"Sparsity ngoài range: {avg_sp}"
    print(f"✅ test_isal_tracker_in_model PASSED (avg_sparsity={avg_sp:.3f})")


def test_gradient_flow():
    """nn.value_and_grad chạy được — gradient flow qua model."""
    from spike_llm.nn.astl_model import ASTLModel

    model = ASTLModel(SMALL_CONFIG)

    def loss_fn(model, tokens, targets):
        model.reset_state()
        logits = model(tokens)  # (T, V)
        # Simple CE loss
        log_probs = mx.log(mx.softmax(logits, axis=-1) + 1e-8)
        T = targets.shape[0]
        loss = -mx.mean(
            mx.take_along_axis(log_probs, targets.reshape(T, 1), axis=1)
        )
        return loss

    vg_fn = nn.value_and_grad(model, loss_fn)

    tokens = mx.array([1, 5, 10])
    targets = mx.array([5, 10, 20])

    loss, grads = vg_fn(model, tokens, targets)
    mx.eval(loss)

    assert not mx.isnan(loss).item(), f"Loss is NaN!"
    assert loss.item() > 0, f"Loss phải > 0: {loss.item()}"

    # Kiểm tra grads có tồn tại
    grad_flat = nn.utils.tree_flatten(grads)
    n_grad_params = len(grad_flat)
    assert n_grad_params > 0, "Phải có gradients"

    # Kiểm tra ít nhất 1 grad non-zero
    has_nonzero = False
    for name, g in grad_flat:
        if mx.any(g != 0).item():
            has_nonzero = True
            break
    assert has_nonzero, "Ít nhất 1 gradient phải non-zero"

    print(f"✅ test_gradient_flow PASSED (loss={loss.item():.4f}, grads={n_grad_params} params)")


def test_adafactor_step():
    """Adafactor optimizer update hoạt động."""
    import mlx.optimizers as optim
    from spike_llm.nn.astl_model import ASTLModel

    model = ASTLModel(SMALL_CONFIG)
    optimizer = optim.Adafactor(learning_rate=3e-4)

    def loss_fn(model, tokens, targets):
        model.reset_state()
        logits = model(tokens)
        log_probs = mx.log(mx.softmax(logits, axis=-1) + 1e-8)
        T = targets.shape[0]
        return -mx.mean(
            mx.take_along_axis(log_probs, targets.reshape(T, 1), axis=1)
        )

    vg_fn = nn.value_and_grad(model, loss_fn)
    tokens = mx.array([1, 5, 10])
    targets = mx.array([5, 10, 20])

    # Step 1
    loss1, grads = vg_fn(model, tokens, targets)
    optimizer.update(model, grads)
    mx.eval(model.parameters(), optimizer.state)
    mx.eval(loss1)

    # Step 2
    loss2, grads = vg_fn(model, tokens, targets)
    optimizer.update(model, grads)
    mx.eval(model.parameters(), optimizer.state)
    mx.eval(loss2)

    print(f"✅ test_adafactor_step PASSED (loss1={loss1.item():.4f}, loss2={loss2.item():.4f})")


# ─── Runner ─────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("ASTL Phase A5 — ASTLModel Unit Tests")
    print("=" * 60)

    test_model_init()
    test_forward_single_token()
    test_forward_sequence()
    test_thalamic_gate_in_model()
    test_isal_tracker_in_model()
    test_gradient_flow()
    test_adafactor_step()

    print("=" * 60)
    print("ALL A5 MODEL TESTS PASSED ✅")
    print("=" * 60)
