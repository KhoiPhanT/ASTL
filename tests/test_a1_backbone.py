"""
Unit tests cho ALIF neuron, E/I mask, và ASTLBlock.

Kiểm tra:
1. ALIF: spike dynamics + threshold adaptation
2. E/I mask: 80/20 split, inhibitory sign
3. ASTLBlock: forward shape + end-to-end qua 1 block
"""

import mlx.core as mx

# ─── Test 1: ALIF neuron cơ bản ────────────────────────────────────────

def test_alif_basic_spike():
    """ALIF phải bắn xung khi input đủ lớn."""
    from spike_llm.nn.alif import ALIFNeuron

    neuron = ALIFNeuron(tau=2.0, v_threshold_base=1.0)
    # Input lớn → charge lên nhanh → bắn
    x = mx.ones((8,)) * 3.0
    spike = neuron(x)
    mx.eval(spike)

    assert spike.shape == (8,), f"Shape sai: {spike.shape}"
    # Với input=3.0 và tau=2.0: v = 0 + (3-0)/2 = 1.5 > 1.0 → bắn
    assert mx.sum(spike).item() == 8.0, f"Phải bắn hết: {spike}"
    print("✅ test_alif_basic_spike PASSED")


def test_alif_no_spike_low_input():
    """ALIF không bắn khi input quá nhỏ."""
    from spike_llm.nn.alif import ALIFNeuron

    neuron = ALIFNeuron(tau=2.0, v_threshold_base=1.0)
    x = mx.ones((8,)) * 0.5
    spike = neuron(x)
    mx.eval(spike)

    # v = 0 + (0.5-0)/2 = 0.25 < 1.0 → không bắn
    assert mx.sum(spike).item() == 0.0, f"Không được bắn: {spike}"
    print("✅ test_alif_no_spike_low_input PASSED")


def test_alif_threshold_adaptation():
    """Sau khi bắn liên tục, threshold phải tăng lên."""
    from spike_llm.nn.alif import ALIFNeuron

    neuron = ALIFNeuron(tau=2.0, tau_rho=20.0, beta_adapt=0.3, v_threshold_base=1.0)

    x = mx.ones((4,)) * 3.0  # input mạnh, luôn bắn

    # Timestep 1: bắn, rho tăng
    spike1 = neuron(x)
    mx.eval(spike1)
    rho1 = neuron.rho.tolist()  # type: ignore

    # Timestep 2: bắn tiếp, rho tăng thêm
    spike2 = neuron(x)
    mx.eval(spike2)
    rho2 = neuron.rho.tolist()  # type: ignore

    # rho phải tăng sau mỗi spike
    for r1, r2 in zip(rho1, rho2):
        assert r2 > r1, f"rho phải tăng: {r1} → {r2}"

    # V_th cũng phải tăng
    v_th = neuron.v_threshold
    mx.eval(v_th)
    assert mx.min(v_th).item() > 1.0, f"V_th phải > base: {v_th}"
    print("✅ test_alif_threshold_adaptation PASSED")


def test_alif_fatigue():
    """Sau nhiều spike liên tục, neuron phải ngừng bắn (mệt mỏi)."""
    from spike_llm.nn.alif import ALIFNeuron

    # beta_adapt cao để mệt nhanh
    neuron = ALIFNeuron(tau=2.0, tau_rho=50.0, beta_adapt=1.0, v_threshold_base=1.0)
    x = mx.ones((4,)) * 2.0  # input vừa đủ

    fired_count = 0
    for step in range(20):
        spike = neuron(x)
        mx.eval(spike)
        if mx.sum(spike).item() > 0:
            fired_count += 1

    # Neuron phải ngừng bắn trước step 20 (vì V_th tăng quá cao)
    assert fired_count < 20, f"Neuron phải mệt trước 20 steps, fired {fired_count}/20"
    print(f"✅ test_alif_fatigue PASSED (fired {fired_count}/20 steps)")


def test_alif_recovery():
    """Sau khi nghỉ, rho phải giảm dần (recovery)."""
    from spike_llm.nn.alif import ALIFNeuron

    neuron = ALIFNeuron(tau=2.0, tau_rho=5.0, beta_adapt=0.5, v_threshold_base=1.0)

    # Bắn vài phát
    x_high = mx.ones((4,)) * 3.0
    for _ in range(3):
        neuron(x_high)
        mx.eval(neuron.rho)

    rho_after_firing = mx.max(neuron.rho).item()  # type: ignore

    # Nghỉ ngơi (input = 0)
    x_low = mx.zeros((4,))
    for _ in range(20):
        neuron(x_low)
        mx.eval(neuron.rho)

    rho_after_rest = mx.max(neuron.rho).item()  # type: ignore
    assert rho_after_rest < rho_after_firing, \
        f"rho phải giảm khi nghỉ: {rho_after_firing} → {rho_after_rest}"
    print("✅ test_alif_recovery PASSED")


def test_alif_reset_state():
    """reset_state() phải xóa sạch v và rho."""
    from spike_llm.nn.alif import ALIFNeuron

    neuron = ALIFNeuron()
    neuron(mx.ones((4,)) * 3.0)
    assert neuron.v is not None
    assert neuron.rho is not None

    neuron.reset_state()
    assert neuron.v is None
    assert neuron.rho is None
    print("✅ test_alif_reset_state PASSED")


# ─── Test 2: E/I Mask ──────────────────────────────────────────────────

def test_ei_mask_shape_and_ratio():
    """Mask phải đúng shape và tỷ lệ 80:20."""
    from spike_llm.nn.ei_mask import EIMask

    dim = 100
    mask = EIMask(dim, inhibitory_ratio=0.2)

    assert mask.mask.shape == (dim,), f"Shape sai: {mask.mask.shape}"
    assert mask.n_excitatory == 80
    assert mask.n_inhibitory == 20

    # Kiểm tra sign: 80 cái +1, 20 cái -1
    mx.eval(mask.mask)
    positive = mx.sum(mask.mask > 0).item()
    negative = mx.sum(mask.mask < 0).item()
    assert positive == 80, f"Excitatory count sai: {positive}"
    assert negative == 20, f"Inhibitory count sai: {negative}"
    print("✅ test_ei_mask_shape_and_ratio PASSED")


def test_ei_mask_apply():
    """Mask phải đảo sign cho inhibitory neurons."""
    from spike_llm.nn.ei_mask import EIMask

    mask = EIMask(10, inhibitory_ratio=0.2)
    x = mx.ones((10,))
    result = mask(x)
    mx.eval(result)

    # 8 cái +1, 2 cái -1
    assert result[0].item() == 1.0, "Excitatory phải giữ +1"
    assert result[-1].item() == -1.0, "Inhibitory phải đảo thành -1"
    print("✅ test_ei_mask_apply PASSED")


def test_ei_mask_d9216():
    """Kiểm tra mask hoạt động đúng ở D=9216 (kích thước thực)."""
    from spike_llm.nn.ei_mask import EIMask

    mask = EIMask(9216, inhibitory_ratio=0.2)
    assert mask.mask.shape == (9216,)
    assert mask.n_excitatory == 7373  # int(9216 * 0.8) = 7372.8 → 9216 - 1843 = 7373
    assert mask.n_inhibitory == 1843  # int(9216 * 0.2) = 1843.2 → 1843
    print("✅ test_ei_mask_d9216 PASSED")


# ─── Test 3: ASTLBlock (smoke test nhỏ) ────────────────────────────────

def _make_fake_weights(n_layer: int = 1, dim: int = 32) -> dict[str, mx.array]:
    """Tạo weights giả cho test — dim nhỏ để chạy nhanh."""
    w: dict[str, mx.array] = {}
    ffn_dim = dim * 4  # FFN ratio = 4x

    for i in range(n_layer):
        # LN0 (chỉ block 0)
        if i == 0:
            w[f"blocks.{i}.ln0.weight"] = mx.ones((dim,))
            w[f"blocks.{i}.ln0.bias"] = mx.zeros((dim,))

        # LN1, LN2
        w[f"blocks.{i}.ln1.weight"] = mx.ones((dim,))
        w[f"blocks.{i}.ln1.bias"] = mx.zeros((dim,))
        w[f"blocks.{i}.ln2.weight"] = mx.ones((dim,))
        w[f"blocks.{i}.ln2.bias"] = mx.zeros((dim,))

        # ATT weights
        for name in ["key", "value", "receptance", "output"]:
            w[f"blocks.{i}.att.{name}.weight"] = mx.random.normal((dim, dim)) * 0.02
        w[f"blocks.{i}.att.time_mix_k"] = mx.random.uniform(shape=(dim,))
        w[f"blocks.{i}.att.time_mix_v"] = mx.random.uniform(shape=(dim,))
        w[f"blocks.{i}.att.time_mix_r"] = mx.random.uniform(shape=(dim,))
        w[f"blocks.{i}.att.time_first"] = mx.zeros((dim,))
        w[f"blocks.{i}.att.time_decay"] = -mx.ones((dim,))  # already exponentiated

        # FFN weights — key/value are D×4D / 4D×D
        w[f"blocks.{i}.ffn.key.weight"] = mx.random.normal((ffn_dim, dim)) * 0.02
        w[f"blocks.{i}.ffn.value.weight"] = mx.random.normal((dim, ffn_dim)) * 0.02
        w[f"blocks.{i}.ffn.receptance.weight"] = mx.random.normal((dim, dim)) * 0.02
        w[f"blocks.{i}.ffn.time_mix_k"] = mx.random.uniform(shape=(dim,))
        w[f"blocks.{i}.ffn.time_mix_r"] = mx.random.uniform(shape=(dim,))

    mx.eval(w)
    return w


def test_astl_block_forward_shape():
    """ASTLBlock forward phải trả về shape đúng."""
    from spike_llm.nn.astl_block import ASTLBlock

    dim = 32
    w = _make_fake_weights(n_layer=1, dim=dim)
    block = ASTLBlock(layer_idx=0, weights=w, dim=dim)

    state = [mx.zeros((dim,)) for _ in range(5)]
    state[4] = state[4] - 1e30  # init att_pp

    x = mx.random.normal((dim,))
    mx.eval(x)
    y = block.forward(x, state)
    mx.eval(y)

    assert y.shape == (dim,), f"Output shape sai: {y.shape}"
    print("✅ test_astl_block_forward_shape PASSED")


def test_astl_block_alif_active():
    """Kiểm tra ALIF trong block thực sự bắn xung."""
    from spike_llm.nn.astl_block import ASTLBlock

    dim = 32
    w = _make_fake_weights(n_layer=1, dim=dim)
    block = ASTLBlock(layer_idx=0, weights=w, dim=dim,
                      alif_kwargs={"v_threshold_base": 0.01})  # threshold thấp → dễ bắn

    state = [mx.zeros((dim,)) for _ in range(5)]
    state[4] = state[4] - 1e30

    x = mx.ones((dim,))
    mx.eval(x)
    block.forward(x, state)

    # Kiểm tra ALIF có state (đã được gọi)
    assert block.alif_att.v is not None, "ALIF att phải có state"
    assert block.alif_ffn.v is not None, "ALIF ffn phải có state"
    assert block.alif_att.rho is not None, "ALIF att phải có rho"
    print("✅ test_astl_block_alif_active PASSED")


def test_astl_block_ei_mask_effect():
    """E/I mask phải tạo ra giá trị âm ở vùng inhibitory."""
    from spike_llm.nn.astl_block import ASTLBlock

    dim = 32
    w = _make_fake_weights(n_layer=1, dim=dim)
    block = ASTLBlock(layer_idx=0, weights=w, dim=dim,
                      inhibitory_ratio=0.5)  # 50% để dễ thấy effect

    assert block.ei_mask.n_inhibitory == 16
    assert block.ei_mask.n_excitatory == 16

    # Mask phải có cả +1 và -1
    mask_vals = block.ei_mask.mask
    mx.eval(mask_vals)
    has_positive = mx.sum(mask_vals > 0).item() > 0
    has_negative = mx.sum(mask_vals < 0).item() > 0
    assert has_positive and has_negative, "Mask phải có cả dương và âm"
    print("✅ test_astl_block_ei_mask_effect PASSED")


# ─── Runner ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("ASTL Phase A1 — Unit Tests")
    print("=" * 60)

    # ALIF tests
    test_alif_basic_spike()
    test_alif_no_spike_low_input()
    test_alif_threshold_adaptation()
    test_alif_fatigue()
    test_alif_recovery()
    test_alif_reset_state()

    # E/I mask tests
    test_ei_mask_shape_and_ratio()
    test_ei_mask_apply()
    test_ei_mask_d9216()

    # ASTLBlock tests
    test_astl_block_forward_shape()
    test_astl_block_alif_active()
    test_astl_block_ei_mask_effect()

    print("=" * 60)
    print("ALL A1 TESTS PASSED ✅")
    print("=" * 60)
