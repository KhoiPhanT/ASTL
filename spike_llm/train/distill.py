"""
Knowledge Distillation training loop — MEMORY-OPTIMIZED for 48GB Mac.

Thiết kế:
  - float32 bắt buộc (MLX optimizers tạo NaN với float16 params)
  - Truncated BPTT: chunk 32 tokens, detach state giữa chunks → comp graph nhỏ
  - Thalamic Gate max_passes=1 lúc train — tiết kiệm compute + graph
  - Teacher (216M) chạy on-the-fly, eval() ngay, stop_gradient trước khi
    truyền vào student loss.
  - Resume: lưu checkpoint mỗi eval_every steps, resume tự động nếu có
  - Graceful stop: Ctrl+C lưu checkpoint trước khi thoát

Budget RAM (D=6144, 6L, 3.6B params):
  Student weights float32:     14.3 GB
  Gradients float32:           14.3 GB  (tạm thời, freed mỗi chunk qua mx.eval)
  Teacher weights float32:      0.9 GB
  Adafactor states (factored):  0.007 GB
  Comp graph (chunk=32, 1pass): ~0.1 GB
  ─────────────────────────────
  TỔNG PEAK:                   ~30 GB / 48 GB ← headroom 18GB

Ref: plan.md Phase A — A5
"""

from __future__ import annotations

import os
import gc
import signal
import json
import time
import math
import yaml
import random

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import mlx.utils as utils

from spike_llm.nn.astl_model import ASTLModel
from spike_llm.train.bio_curriculum import BioCurriculumSchedule, HomeostaticController
from spike_llm.train.losses import distill_loss, cross_entropy_loss


# ─── Graceful Stop ───────────────────────────────────────────────────

_STOP_REQUESTED = False

def _signal_handler(signum, frame):
    """Ctrl+C → set flag, training loop sẽ dừng sau step hiện tại."""
    global _STOP_REQUESTED
    if _STOP_REQUESTED:
        # Ctrl+C lần 2 → force quit
        print("\n⚠️  Force quit (Ctrl+C ×2). Checkpoint NOT saved.")
        raise SystemExit(1)
    _STOP_REQUESTED = True
    print("\n⏸️  Stop requested — saving checkpoint after current step...")


def load_config(path: str) -> dict:
    """Load YAML config."""
    with open(path) as f:
        return yaml.safe_load(f)


def _cast_optimizer_state_float32(optimizer: optim.Optimizer) -> None:
    """Keep Adafactor accumulators in float32 even when trainable weights are BF16."""
    def cast_leaf(x):
        if hasattr(x, "dtype") and x.dtype in {mx.float16, mx.bfloat16}:
            return x.astype(mx.float32)
        return x

    optimizer.state = utils.tree_map(cast_leaf, optimizer.state)
    optimizer._initialized = True  # MLX sets this private flag after init(); preserve it after state reset.


def create_student(config: dict) -> ASTLModel:
    """Create student ASTL model with BF16 trainable weights when requested."""
    model_config = {
        "n_layer": config["model"]["n_layer"],
        "n_embd": config["model"]["n_embd"],
        "ffn_ratio": config["model"]["ffn_ratio"],
        "vocab_size": config["model"]["vocab_size"],
        "alif_kwargs": config["model"].get("alif_kwargs", {}),
        "ei_ratio": config["model"].get("ei_ratio", 0.2),
        "spike_gain_att": config["model"].get("spike_gain_att", 1.0),
        "spike_gain_ffn": config["model"].get("spike_gain_ffn", 1.0),
        "inhibition_ceiling_att": config["model"].get("inhibition_ceiling_att", None),
        "inhibition_ceiling_ffn": config["model"].get("inhibition_ceiling_ffn", None),
        "local_inhibition": config["model"].get("local_inhibition", {}),
        "firing_regularization": config["model"].get("firing_regularization", {}),
        # 1 pass only during training (Gate refinement = inference)
        "gate_kwargs": {"threshold": 0.05, "max_passes": 1},
    }
    model = ASTLModel(model_config)

    train_cfg = config.get("train", {})
    param_dtype = train_cfg.get("param_dtype", train_cfg.get("precision", "bfloat16"))
    if param_dtype in {"bf16", "bfloat16"}:
        model.set_dtype(mx.bfloat16)
        print("Model dtype: BF16 trainable weights, F32 state/loss hot spots")
    else:
        print("Model dtype: float32 trainable weights")

    n_params = model.count_params()
    bytes_per_param = 2 if param_dtype in {"bf16", "bfloat16"} else 4
    weights_gb = n_params * bytes_per_param / 1e9
    peak_gb = weights_gb * 2 + 2
    print(f"Student: {n_params:,} parameters ({n_params/1e9:.2f}B)")
    print(f"RAM estimate: weights={weights_gb:.1f}GB, peak≈{peak_gb:.0f}GB")
    if peak_gb > 45:
        print(f"⚠️  WARNING: Peak RAM {peak_gb:.0f}GB may exceed 48GB! Consider reducing D.")
    return model


def load_teacher(config: dict) -> tuple[dict, dict]:
    """Load teacher SpikeGPT weights."""
    weights_path = config["teacher"]["weights"]
    teacher_config = {
        "n_layer": config["teacher"]["n_layer"],
        "n_embd": config["teacher"]["n_embd"],
    }

    if weights_path.endswith(".safetensors"):
        try:
            from safetensors import safe_open
            weights = {}
            with safe_open(weights_path, framework="mlx") as f:
                for key in f.keys():
                    weights[key] = f.get_tensor(key)
            print(f"Teacher loaded from safetensors: {len(weights)} keys")
            return weights, teacher_config
        except ImportError:
            weights_path = weights_path.replace(".safetensors", ".pth")

    import torch
    checkpoint = torch.load(weights_path, map_location="cpu", weights_only=True)
    weights = {}
    for k, v in checkpoint.items():
        arr = mx.array(v.float().numpy())
        if "time_mix" in k and arr.ndim == 3:
            arr = arr.squeeze()
        weights[k] = arr
    print(f"Teacher loaded from .pth: {len(weights)} keys")
    return weights, teacher_config


def teacher_forward_token(
    weights: dict,
    token_id: int,
    state: list[mx.array],
    n_layer: int,
    n_embd: int,
) -> tuple[mx.array, list[mx.array]]:
    """Teacher SpikeGPT forward — 1 token, RNN mode."""
    x = weights["emb.weight"][token_id]

    for i in range(n_layer):
        if i == 0 and f"blocks.{i}.ln0.weight" in weights:
            ln_w = weights[f"blocks.{i}.ln0.weight"]
            ln_b = weights[f"blocks.{i}.ln0.bias"]
            mean = mx.mean(x)
            var = mx.mean(mx.square(x - mean))
            x = (x - mean) / mx.sqrt(var + 1e-5) * ln_w + ln_b

        def _ln(x, prefix):
            w = weights[f"{prefix}.weight"]
            b = weights[f"{prefix}.bias"]
            mean = mx.mean(x)
            var = mx.mean(mx.square(x - mean))
            return (x - mean) / mx.sqrt(var + 1e-5) * w + b

        xn = _ln(x, f"blocks.{i}.ln1")
        prefix = f"blocks.{i}.att"
        tmk = weights[f"{prefix}.time_mix_k"]
        tmv = weights[f"{prefix}.time_mix_v"]
        tmr = weights[f"{prefix}.time_mix_r"]
        tf = weights[f"{prefix}.time_first"]
        td = weights[f"{prefix}.time_decay"]
        kw = weights[f"{prefix}.key.weight"]
        vw = weights[f"{prefix}.value.weight"]
        rw = weights[f"{prefix}.receptance.weight"]
        ow = weights[f"{prefix}.output.weight"]

        s1 = state[5*i+1]
        xk = xn * tmk + s1 * (1.0 - tmk)
        xv = xn * tmv + s1 * (1.0 - tmv)
        xr = xn * tmr + s1 * (1.0 - tmr)
        state[5*i+1] = xn

        r = mx.sigmoid(mx.matmul(rw, xr))
        k = mx.matmul(kw, xk)
        v = mx.matmul(vw, xv)

        aa, bb, pp = state[5*i+2], state[5*i+3], state[5*i+4]
        ww = tf + k
        p = mx.maximum(pp, ww)
        e1 = mx.exp(pp - p)
        e2 = mx.exp(ww - p)
        a = e1 * aa + e2 * v
        b = e1 * bb + e2

        ww2 = pp + td
        p2 = mx.maximum(ww2, k)
        state[5*i+2] = mx.exp(ww2 - p2) * aa + mx.exp(k - p2) * v
        state[5*i+3] = mx.exp(ww2 - p2) * bb + mx.exp(k - p2)
        state[5*i+4] = p2

        wkv = a / b
        att_out = mx.matmul(ow, r * wkv)
        x = x + att_out

        xn = _ln(x, f"blocks.{i}.ln2")
        prefix = f"blocks.{i}.ffn"
        tmk = weights[f"{prefix}.time_mix_k"]
        tmr = weights[f"{prefix}.time_mix_r"]
        kw = weights[f"{prefix}.key.weight"]
        vw = weights[f"{prefix}.value.weight"]
        rw = weights[f"{prefix}.receptance.weight"]

        s0 = state[5*i+0]
        xk = xn * tmk + s0 * (1.0 - tmk)
        xr = xn * tmr + s0 * (1.0 - tmr)
        state[5*i+0] = xn

        r = mx.sigmoid(mx.matmul(rw, xr))
        k = mx.square(mx.maximum(mx.matmul(kw, xk), 0.0))
        ffn_out = r * mx.matmul(vw, k)
        x = x + ffn_out

    if "ln_out.weight" in weights:
        x = _ln(x, "ln_out")
    logits = mx.matmul(weights["head.weight"], x)
    return logits, state


def compute_teacher_logits_for_chunk(
    chunk: mx.array,
    teacher_weights: dict,
    teacher_n_layer: int,
    teacher_n_embd: int,
    student_vocab: int,
) -> mx.array:
    """
    Compute teacher logits cho 1 chunk, eval ngay, stop_gradient.
    Teacher nhỏ (216M) → chạy nhanh, không tốn nhiều RAM.
    """
    T = chunk.shape[0] - 1  # input tokens
    teacher_state = [mx.zeros((teacher_n_embd,)) for _ in range(5 * teacher_n_layer)]
    for si in range(teacher_n_layer):
        teacher_state[5*si+4] = mx.full((teacher_n_embd,), -1e30)

    logits_list = []
    for t in range(T):
        tok = chunk[t].item()
        tl, teacher_state = teacher_forward_token(
            teacher_weights, tok, teacher_state,
            teacher_n_layer, teacher_n_embd,
        )
        logits_list.append(tl)

    teacher_logits = mx.stack(logits_list)  # (T, V_teacher)
    mx.eval(teacher_logits)  # Force compute, free teacher graph

    # Pad/truncate vocab
    V_teacher = teacher_logits.shape[-1]
    if V_teacher < student_vocab:
        pad = mx.full((T, student_vocab - V_teacher), -1e10)
        teacher_logits = mx.concatenate([teacher_logits, pad], axis=-1)
    elif V_teacher > student_vocab:
        teacher_logits = teacher_logits[:, :student_vocab]

    mx.eval(teacher_logits)
    return mx.stop_gradient(teacher_logits)


# ─── Checkpoint / Resume ────────────────────────────────────────────

def save_checkpoint(
    model: ASTLModel,
    optimizer: optim.Optimizer,
    step: int,
    epoch: int,
    best_val_loss: float,
    ckpt_dir: str,
    tag: str = "latest",
) -> str:
    """Lưu checkpoint đầy đủ: model weights + training state."""
    os.makedirs(ckpt_dir, exist_ok=True)

    # 1. Save model weights
    weights_path = os.path.join(ckpt_dir, f"{tag}.npz")
    flat = dict(nn.utils.tree_flatten(model.parameters()))
    mx.savez(weights_path, **flat)

    # 2. Save optimizer state
    opt_path = os.path.join(ckpt_dir, f"{tag}_optimizer.npz")
    opt_flat = dict(nn.utils.tree_flatten(optimizer.state))
    if opt_flat:
        mx.savez(opt_path, **opt_flat)

    # 3. Save training metadata (step, epoch, best_val_loss)
    meta_path = os.path.join(ckpt_dir, f"{tag}_meta.json")
    meta = {
        "step": step,
        "epoch": epoch,
        "best_val_loss": best_val_loss,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    return weights_path


def load_checkpoint(
    model: ASTLModel,
    optimizer: optim.Optimizer,
    ckpt_dir: str,
    tag: str = "latest",
) -> tuple[int, int, float] | None:
    """
    Nạp checkpoint nếu tồn tại. Trả về (step, epoch, best_val_loss) hoặc None.
    """
    meta_path = os.path.join(ckpt_dir, f"{tag}_meta.json")
    weights_path = os.path.join(ckpt_dir, f"{tag}.npz")

    if not os.path.exists(meta_path) or not os.path.exists(weights_path):
        return None

    # 1. Load metadata
    with open(meta_path) as f:
        meta = json.load(f)

    # 2. Load model weights
    loaded = mx.load(weights_path)
    target_dtype = model.head.weight.dtype
    loaded_weights = [(k, mx.array(v.astype(target_dtype))) for k, v in loaded.items()]
    mx.eval(*[v for _, v in loaded_weights])
    del loaded
    import gc
    gc.collect()
    if hasattr(mx, "clear_cache"):
        mx.clear_cache()

    # Unflatten: "blocks.0.att.key.weight" → nested dict
    model.load_weights(loaded_weights)
    model.set_dtype(target_dtype)

    # 3. Load optimizer state (nếu có)
    opt_path = os.path.join(ckpt_dir, f"{tag}_optimizer.npz")
    if os.path.exists(opt_path):
        opt_loaded = mx.load(opt_path)
        opt_state_list = list(opt_loaded.items())
        if opt_state_list:
            # Rebuild optimizer state tree
            optimizer.state = nn.utils.tree_unflatten(opt_state_list)

    mx.eval(model.parameters(), optimizer.state)

    return meta["step"], meta["epoch"], meta["best_val_loss"]


# ─── Training Loop ──────────────────────────────────────────────────

def train(config_path: str) -> None:
    """Main distillation training loop — with resume + graceful stop."""
    global _STOP_REQUESTED
    _STOP_REQUESTED = False

    # Register Ctrl+C handler
    signal.signal(signal.SIGINT, _signal_handler)
    signal.signal(signal.SIGTERM, _signal_handler)

    config = load_config(config_path)

    print("=" * 60)
    print("ASTL Knowledge Distillation — Memory-Optimized")
    print("=" * 60)

    # ─── Load data ───
    from spike_llm.data.wikitext import load_wikitext2

    train_cfg = config["train"]
    curriculum_enabled = train_cfg.get("schedule", "legacy") == "bio_curriculum"
    if curriculum_enabled:
        curriculum_cfg = train_cfg.get("curriculum", {})
        curriculum = BioCurriculumSchedule({
            **curriculum_cfg,
            "lr_peak": train_cfg.get("lr_peak", train_cfg.get("lr", 3.0e-4)),
            "max_steps": train_cfg["max_steps"],
        })
        contexts = sorted({64, 128, 256})
        train_chunks_by_ctx = {
            ctx: load_wikitext2("train", ctx + 1, config["data"]["tokenizer"])
            for ctx in contexts
        }
        val_chunks = load_wikitext2("validation", 257, config["data"]["tokenizer"])
    else:
        curriculum = None
        max_length = config["model"]["ctx_len"] + 1
        train_chunks = load_wikitext2("train", max_length, config["data"]["tokenizer"])
        train_chunks_by_ctx = {config["model"]["ctx_len"]: train_chunks}
        val_chunks = load_wikitext2("validation", max_length, config["data"]["tokenizer"])

    # ─── Create student (float32) ───
    student = create_student(config)

    # ─── Load teacher (keep in float32, small model) ───
    teacher_weights, teacher_cfg = load_teacher(config)
    teacher_n_layer = teacher_cfg["n_layer"]
    teacher_n_embd = teacher_cfg["n_embd"]
    student_vocab = config["model"]["vocab_size"]

    # ─── Optimizer ───
    lr = train_cfg.get("lr", train_cfg.get("lr_peak", 3.0e-4))
    warmup = train_cfg.get("warmup_steps", 0)
    max_steps = train_cfg["max_steps"]

    if curriculum_enabled:
        schedule = curriculum
    else:
        schedule = optim.join_schedules(
            [optim.linear_schedule(0, lr, warmup),
             optim.cosine_decay(lr, max_steps - warmup)],
            [warmup],
        )
    optimizer = optim.Adafactor(
        learning_rate=schedule,
        relative_step=False,
        scale_parameter=train_cfg.get("scale_parameter", False),
    )

    controller = None
    if curriculum_enabled:
        controller = HomeostaticController(
            n_layers=config["model"]["n_layer"],
            config=train_cfg.get("homeostasis", {}),
        )

    # ─── Resume from checkpoint ───
    ckpt_dir = config["train"]["checkpoint_dir"]
    start_step = 0
    start_epoch = 0
    best_val_loss = float("inf")

    resume_enabled = bool(train_cfg.get("resume", True))
    resume_tag = str(train_cfg.get("resume_tag", "latest"))
    resume_info = load_checkpoint(student, optimizer, ckpt_dir, resume_tag) if resume_enabled else None
    if resume_info is not None:
        start_step, start_epoch, best_val_loss = resume_info
        print(f"\n🔄 RESUMED from step {start_step}, epoch {start_epoch}")
        print(f"   Best val loss so far: {best_val_loss:.4f}")
        print(f"   Checkpoint: {ckpt_dir}/{resume_tag}.npz")
    else:
        reason = "resume disabled" if not resume_enabled else "no checkpoint found"
        print(f"\n🆕 Starting fresh ({reason})")

    # CRITICAL: detach the lazy computation graph so BF16 weights do not keep
    # references to initialization expressions.
    mx.eval(student.parameters())
    from mlx.utils import tree_map
    student.update(tree_map(lambda x: mx.array(x), student.parameters()))
    mx.eval(student.parameters())
    optimizer.init(student.trainable_parameters())
    _cast_optimizer_state_float32(optimizer)
    mx.eval(optimizer.state)
    gc.collect()
    if hasattr(mx, "clear_cache"):
        mx.clear_cache()

    # ─── Params ───
    alpha = config["distill"]["alpha"]
    temperature = config["distill"]["temperature"]
    eval_every = train_cfg["eval_every"]
    save_every = train_cfg.get("save_every", eval_every)  # default = eval_every
    configured_chunk_size = train_cfg.get("tbptt_chunk", 8)
    ctx_len = config["model"]["ctx_len"]
    clip_grad_norm = train_cfg.get("clip_grad_norm", None)

    # Truncated BPTT — train on 1 chunk at a time
    def train_step_chunk(model, chunk_input, chunk_target, chunk_teacher):
        """Forward + loss cho 1 CHUNK nhỏ (Sequence Mode)."""
        student_logits = model(chunk_input)
        loss, kl, ce = distill_loss(
            student_logits, chunk_teacher, chunk_target,
            alpha=alpha, temperature=temperature,
            return_components=True,
        )
        firing_reg = model.firing_regularization_loss()
        firing_reg_low, firing_reg_high = model.firing_regularization_components()
        return loss + firing_reg, kl, ce, firing_reg, firing_reg_low, firing_reg_high

    # Để tối ưu hóa và đảm bảo cập nhật trọng số hoạt động hoàn hảo 100% trong MLX,
    # chúng ta sẽ thực thi Eager Mode cho bước forward/backward. Nhờ cơ chế lazy của MLX,
    # eager mode vẫn cực kỳ nhanh mà không có bất kỳ rủi ro đóng băng đồ thị tính toán tĩnh nào!
    loss_and_grad = nn.value_and_grad(student, train_step_chunk)

    chunk_label = "auto(ctx)" if configured_chunk_size == "auto" else configured_chunk_size
    print(f"\nConfig: {config['model']['n_layer']}L, D={config['model']['n_embd']}, "
          f"ctx={ctx_len}, chunk={chunk_label}")
    print(f"Distill: α={alpha}, T={temperature}")
    print(
        "Optimizer: Adafactor, "
        f"lr={lr}, warmup={warmup}, relative_step=False, "
        f"scale_parameter={train_cfg.get('scale_parameter', False)}, clip={clip_grad_norm}"
    )
    if curriculum_enabled:
        chunk_counts = ", ".join(f"ctx{ctx}={len(v)}" for ctx, v in train_chunks_by_ctx.items())
        print(f"Train chunks: {chunk_counts}, steps={max_steps}")
        print("Schedule: bio_curriculum + closed-loop homeostasis")
    else:
        only_chunks = next(iter(train_chunks_by_ctx.values()))
        print(f"Train chunks: {len(only_chunks)}, steps={max_steps}")
    print("Memory: BF16 trainable weights + F32 WKV/ALIF/loss hot spots + Gate(1 pass)")
    print(f"Checkpoint: save every {save_every} steps → {ckpt_dir}")
    print(f"Resume: {'YES' if resume_info else 'NO'}")
    print(f"Graceful stop: Ctrl+C → save + exit")
    print("-" * 60)

    step = start_step
    epoch = start_epoch
    running_loss = 0.0
    running_kl = 0.0
    running_ce = 0.0
    running_freg = 0.0
    running_freg_low = 0.0
    running_freg_high = 0.0
    log_interval = max(1, min(10, max_steps // 50))
    train_start_time = time.time()

    while step < max_steps and not _STOP_REQUESTED:
        epoch += 1
        t0 = time.time()
        schedule_step = step
        current_ctx = curriculum.ctx_for_step(schedule_step) if curriculum else ctx_len
        chunks_for_ctx = train_chunks_by_ctx[current_ctx]
        chunk = chunks_for_ctx[random.randrange(len(chunks_for_ctx))]
        input_ids = chunk[:-1]
        target_ids = chunk[1:]

        teacher_logits = compute_teacher_logits_for_chunk(
            chunk, teacher_weights, teacher_n_layer, teacher_n_embd, student_vocab,
        )
        gc.collect()

        student.reset_state()
        if controller is not None:
            student.set_homeostatic_offsets(controller.att_offsets, controller.ffn_offsets)

        if configured_chunk_size == "auto":
            chunk_size = current_ctx
        else:
            chunk_size = min(int(configured_chunk_size), current_ctx)

        if chunk_size != current_ctx:
            raise ValueError(
                "Bio-safe training requires one optimizer update per curriculum step. "
                "Set train.tbptt_chunk: auto or equal to current context."
            )

        c_input = input_ids[:current_ctx]
        c_target = target_ids[:current_ctx]
        c_teacher = teacher_logits[:current_ctx]

        (loss, kl, ce, firing_reg, firing_reg_low, firing_reg_high), grads = loss_and_grad(
            student, c_input, c_target, c_teacher
        )

        tensors_to_eval, keys = student._tracker.commit_current_step()
        mx.eval(loss, kl, ce, firing_reg, firing_reg_low, firing_reg_high, *tensors_to_eval)
        student._tracker.append_evaluated_stats(tensors_to_eval, keys)

        ratios = student._tracker.get_layer_active_ratios()
        decision = None
        if controller is not None and curriculum is not None:
            decision = controller.observe(ratios)
            student.set_homeostatic_offsets(decision.att_offsets, decision.ffn_offsets)
            curriculum.set_lr_multiplier(decision.lr_multiplier)
            if decision.skip_update:
                print(f"  ⏭️  Homeostasis skipped weight update: {decision.reason}")
                save_checkpoint(student, optimizer, step, epoch, best_val_loss, ckpt_dir, "diagnostic")
                del loss, kl, ce, firing_reg, firing_reg_low, firing_reg_high, grads
                student.eval_and_detach_state()
                step += 1
                print(
                    f"Step {step:5d}/{max_steps} (Ep {epoch:>3d}) | "
                    f"SKIP update | Status: {decision.status} | "
                    f"Max: {decision.max_component:.2%} | "
                    f"DeepF: {decision.deep_ffn_max:.2%} | "
                    f"Global: {decision.global_active:.2%} | "
                    f"Growth: {decision.max_growth:.2%} | "
                    f"Cooldown: {decision.cooldown_steps}"
                )
                if decision.should_stop:
                    _STOP_REQUESTED = True
                continue

        if clip_grad_norm is not None:
            total_norm = mx.sqrt(
                sum(mx.sum(mx.square(g)) for _, g in nn.utils.tree_flatten(grads))
            )
            scale = mx.minimum(1.0, clip_grad_norm / (total_norm + 1e-6))
            grads = utils.tree_map(lambda x: x * scale, grads)

        optimizer.update(student, grads)

        mx.eval(student.parameters(), optimizer.state)

        avg_loss = loss.item()
        avg_kl = kl.item()
        avg_ce = ce.item()
        avg_freg = firing_reg.item()
        avg_freg_low = firing_reg_low.item()
        avg_freg_high = firing_reg_high.item()
        running_loss += avg_loss
        running_kl += avg_kl
        running_ce += avg_ce
        running_freg += avg_freg
        running_freg_low += avg_freg_low
        running_freg_high += avg_freg_high
        step += 1
        dt = time.time() - t0

        del loss, kl, ce, firing_reg, firing_reg_low, firing_reg_high, grads
        student.eval_and_detach_state()

        gc.collect()
        if hasattr(mx, "clear_cache"):
            mx.clear_cache()

        if step % log_interval == 0 or step == 1 or _STOP_REQUESTED:
            elapsed = time.time() - train_start_time
            eta_s = elapsed / max(step - start_step, 1) * (max_steps - step)
            eta_h = eta_s / 3600
            denom = max(1, min(step - start_step, log_interval))
            rl = running_loss / denom
            rkl = running_kl / denom
            rce = running_ce / denom
            rfreg = running_freg / denom
            rfreg_low = running_freg_low / denom
            rfreg_high = running_freg_high / denom
            phase = curriculum.phase_for_step(schedule_step).name if curriculum else "legacy"
            lr_now = curriculum.lr_float(schedule_step) if curriculum else lr
            print(
                f"Step {step:5d}/{max_steps} (Ep {epoch:>3d}) | "
                f"Phase: {phase:<20} | Ctx: {current_ctx:>3d} | "
                f"Lr: {lr_now:.3e} | "
                f"Loss: {rl:.4f} [CE: {rce:.4f} | KL: {rkl:.4f} | "
                f"FReg: {rfreg:.4f}/{rfreg_low:.4f}/{rfreg_high:.4f}] | "
                f"{dt:.2f}s/seq | ETA {eta_h:.1f}h"
            )

            att_act_strs = [f"{ratios[i]['att']*100:>5.2f}%" for i in range(student.n_layer)]
            ffn_act_strs = [f"{ratios[i]['ffn']*100:>5.2f}%" for i in range(student.n_layer)]
            print(f"  ⚡ Spikes | Att: {' '.join(att_act_strs)} | Ffn: {' '.join(ffn_act_strs)}")
            if decision is not None:
                print(
                    f"  🧠 Homeo  | Status: {decision.status:<10} | "
                    f"Lr-Mult: {decision.lr_multiplier:.2f} | "
                    f"Max-Act: {decision.max_component * 100:>5.2f}% | "
                    f"Deep-FFN: {decision.deep_ffn_max * 100:>5.2f}% | "
                    f"Global: {decision.global_active * 100:>5.2f}% | "
                    f"Growth: {decision.max_growth * 100:>5.2f}% | "
                    f"Cooldown: {decision.cooldown_steps}"
                )
            local_stats = student.get_local_inhibition_stats()
            if student.local_inhibition_enabled:
                print(
                    f"  🧩 Local  | OffMax A/F: "
                    f"{local_stats['att_offset_max']:.3f}/{local_stats['ffn_offset_max']:.3f} | "
                    f"TraceMax A/F: "
                    f"{local_stats['att_trace_max']:.2%}/{local_stats['ffn_trace_max']:.2%}"
                )
                print(
                    f"  🧩 E/I    | InhTrace A/F: "
                    f"{local_stats['att_inhibition_trace_max']:.2%}/"
                    f"{local_stats['ffn_inhibition_trace_max']:.2%} | "
                    f"Fatigue A/F: "
                    f"{local_stats['att_fatigue_trace_max']:.2%}/"
                    f"{local_stats['ffn_fatigue_trace_max']:.2%} | "
                    f"Exc/Inh A: "
                    f"{local_stats['att_exc_rate_max']:.2%}/"
                    f"{local_stats['att_inh_rate_max']:.2%} | "
                    f"Exc/Inh F: "
                    f"{local_stats['ffn_exc_rate_max']:.2%}/"
                    f"{local_stats['ffn_inh_rate_max']:.2%}"
                )

            student._tracker.reset_metrics()
            running_loss = 0.0
            running_kl = 0.0
            running_ce = 0.0
            running_freg = 0.0
            running_freg_low = 0.0
            running_freg_high = 0.0

        if step % save_every == 0:
            save_checkpoint(student, optimizer, step, epoch, best_val_loss, ckpt_dir, "latest")
            print(f"  💾 Checkpoint saved: step={step}")

        if step % eval_every == 0:
            val_loss = evaluate(student, val_chunks[:200])
            ppl = math.exp(min(val_loss, 20.0))
            print(f"  → Val loss={val_loss:.4f}, PPL={ppl:.1f}")

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                save_checkpoint(student, optimizer, step, epoch, best_val_loss, ckpt_dir, "best")
                print(f"  🏆 New best! Saved best checkpoint.")

    # ─── Final save ───
    final_tag = "interrupted" if _STOP_REQUESTED else "final"
    save_checkpoint(student, optimizer, step, epoch, best_val_loss, ckpt_dir, "latest")
    print(f"\n{'⏸️  PAUSED' if _STOP_REQUESTED else '✅ DONE'} at step {step}/{max_steps}")
    print(f"💾 Checkpoint saved: {ckpt_dir}/latest.npz")
    print(f"🏆 Best val loss: {best_val_loss:.4f}")
    print(f"\n{'▶️  Resume: re-run same command to continue.' if _STOP_REQUESTED else ''}")
    print("=" * 60)


def evaluate(model: ASTLModel, val_chunks: list[mx.array]) -> float:
    """Evaluate — no gradients needed, highly optimized Sequence-Mode."""
    total_loss = 0.0
    count = 0

    for chunk in val_chunks:
        input_ids = chunk[:-1]
        target_ids = chunk[1:]

        model.reset_state()
        logits = model(input_ids)
        loss = cross_entropy_loss(logits, target_ids)
        mx.eval(loss)
        
        total_loss += loss.item()
        count += 1
        
        # Detach states and clear memory cache to maintain 18.4GB peak RAM
        model.reset_state()
        del logits, loss
        gc.collect()
        if hasattr(mx, "clear_cache"):
            mx.clear_cache()

    return total_loss / max(count, 1)


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 3 or sys.argv[1] != "--config":
        print("Usage: python -m spike_llm.train.distill --config <path>")
        sys.exit(1)
    train(sys.argv[2])
