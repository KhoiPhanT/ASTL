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
import gzip
import signal
import json
import time
import math
import pickle
import yaml
import random

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import mlx.utils as utils

from spike_llm.nn.astl_model import ASTLModel
from spike_llm.train.bio_curriculum import BioCurriculumSchedule, HomeostaticController
from spike_llm.train.losses import (
    distill_loss,
    cross_entropy_loss,
    output_regularization_loss,
    output_attractor_pressure,
    symbol_negative_pressure,
    target_evidence,
    outcome_credit_components,
    target_clamped_credit,
)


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
    # Preserve initialized state only when a real optimizer state exists.  A
    # non-strict checkpoint resume may intentionally leave state empty so MLX
    # can lazily initialize Adafactor with the new parameter tree on update.
    optimizer._initialized = "step" in optimizer.state


def _is_finite_float(value: float) -> bool:
    """Return True only for finite Python scalar values."""
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _safe_metric_float(value: float, default: float = 0.0) -> tuple[float, bool]:
    """Sanitize audit-only metrics without hiding optimizer/loss failures."""
    if _is_finite_float(value):
        return float(value), True
    return float(default), False


def _nonfinite_array_count(x: mx.array) -> mx.array:
    """Count NaN/Inf elements in an MLX array as a scalar array."""
    x32 = x.astype(mx.float32)
    bad = mx.logical_or(mx.isnan(x32), mx.isinf(x32))
    return mx.sum(bad.astype(mx.int32))


def _first_nonfinite_leaf(tree, *, name_filter=None) -> tuple[str, int] | None:
    """Stream over tree leaves and return the first non-finite leaf, if any."""
    for name, leaf in nn.utils.tree_flatten(tree):
        if name_filter is not None and not name_filter(name):
            continue
        if not hasattr(leaf, "astype"):
            continue
        count = _nonfinite_array_count(leaf)
        mx.eval(count)
        bad = int(count.item())
        if bad > 0:
            return name, bad
    return None


def _mask_grad_tree(grads, *, keep_prefix: str):
    """Keep gradients under one parameter prefix and zero the rest."""
    masked = []
    for name, leaf in nn.utils.tree_flatten(grads):
        if name.startswith(keep_prefix):
            masked.append((name, leaf))
        elif hasattr(leaf, "astype"):
            masked.append((name, mx.zeros_like(leaf)))
        else:
            masked.append((name, leaf))
    return nn.utils.tree_unflatten(masked)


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
        "tcd_map": config["model"].get("tcd_map", {}),
        "predictive_coding": config["model"].get("predictive_coding", {}),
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
    *,
    checkpoint_policy: dict | None = None,
) -> str:
    """Lưu checkpoint đầy đủ: model weights + training state."""
    os.makedirs(ckpt_dir, exist_ok=True)
    policy = checkpoint_policy or {}
    tcd_tags = set(policy.get("tcd_state_tags", ["best"]))
    save_tcd = bool(policy.get("save_tcd_state", False)) and tag in tcd_tags

    # 1. Save model weights
    weights_path = os.path.join(ckpt_dir, f"{tag}.npz")
    flat = dict(nn.utils.tree_flatten(model.parameters()))
    mx.savez(weights_path, **flat)

    # 2. Save optimizer state
    opt_path = os.path.join(ckpt_dir, f"{tag}_optimizer.npz")
    opt_flat = dict(nn.utils.tree_flatten(optimizer.state))
    if opt_flat:
        mx.savez(opt_path, **opt_flat)

    # 3. Save optional TCD sidecar state
    tcd_path = os.path.join(ckpt_dir, f"{tag}_tcd.pkl.gz")
    tcd_stats = model.get_tcd_stats()
    tcd_saved = False
    if save_tcd:
        tcd_state = model.get_tcd_state()
        if tcd_state.get("storage_backend") == "compact":
            with gzip.open(tcd_path, "wb") as f:
                pickle.dump(tcd_state, f, protocol=pickle.HIGHEST_PROTOCOL)
            tcd_saved = True
        else:
            print("  ⚠️  TCD sidecar skipped: only compact backend is serialized")

    # 4. Save training metadata (step, epoch, best_val_loss)
    meta_path = os.path.join(ckpt_dir, f"{tag}_meta.json")
    meta = {
        "step": step,
        "epoch": epoch,
        "best_val_loss": best_val_loss,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "tcd_saved": tcd_saved,
        "tcd_edges": int(tcd_stats.get("edges", 0.0)),
        "tcd_assemblies": int(tcd_stats.get("assembly_count", 0.0)),
        "tcd_backend": model.get_tcd_state().get("storage_backend"),
    }
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    return weights_path


def load_checkpoint(
    model: ASTLModel,
    optimizer: optim.Optimizer,
    ckpt_dir: str,
    tag: str = "latest",
    *,
    checkpoint_policy: dict | None = None,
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
    loaded_param_keys = set(loaded.keys())
    model_param_keys = {name for name, _ in nn.utils.tree_flatten(model.parameters())}
    param_keys_match = loaded_param_keys == model_param_keys
    target_dtype = model.head.weight.dtype
    loaded_weights = [(k, mx.array(v.astype(target_dtype))) for k, v in loaded.items()]
    mx.eval(*[v for _, v in loaded_weights])
    del loaded
    gc.collect()
    if hasattr(mx, "clear_cache"):
        mx.clear_cache()

    # Unflatten: "blocks.0.att.key.weight" → nested dict. v36 can add
    # freshly initialized adapter params on top of an older base checkpoint.
    policy = checkpoint_policy or {}
    strict_model_load = bool(policy.get("strict_model_load", True))
    model.load_weights(loaded_weights, strict=strict_model_load)
    if not strict_model_load:
        print("   ⚠️  Model checkpoint loaded non-strict; new params keep initialization")
    model.set_dtype(target_dtype)
    del loaded_weights
    gc.collect()
    if hasattr(mx, "clear_cache"):
        mx.clear_cache()

    # 3. Load optimizer state (nếu có)
    load_optimizer_state = bool(policy.get("load_optimizer_state", True))
    force_load_optimizer_state = bool(policy.get("force_load_optimizer_state", False))
    skip_reason = None
    if not load_optimizer_state:
        skip_reason = "disabled"
    elif not strict_model_load and not force_load_optimizer_state:
        skip_reason = "non_strict_model_load"
    elif not param_keys_match and not force_load_optimizer_state:
        skip_reason = "param_mismatch"

    opt_path = os.path.join(ckpt_dir, f"{tag}_optimizer.npz")
    if skip_reason is not None:
        optimizer.state = {"step": mx.array(0, mx.uint64)}
        if hasattr(optimizer, "_initialized"):
            optimizer._initialized = False
        if skip_reason == "param_mismatch":
            missing = len(model_param_keys - loaded_param_keys)
            extra = len(loaded_param_keys - model_param_keys)
            print(
                "   OptimizerState: skipped_param_mismatch "
                f"(missing_in_ckpt={missing}, extra_in_ckpt={extra})"
            )
        else:
            print(f"   OptimizerState: skipped_{skip_reason}")
    elif os.path.exists(opt_path):
        opt_loaded = mx.load(opt_path)
        opt_state_list = list(opt_loaded.items())
        if opt_state_list:
            # Rebuild optimizer state tree
            optimizer.state = nn.utils.tree_unflatten(opt_state_list)
            print("   OptimizerState: loaded")
        del opt_loaded, opt_state_list
        gc.collect()
        if hasattr(mx, "clear_cache"):
            mx.clear_cache()
    else:
        print("   OptimizerState: missing")

    # 4. Load optional TCD sidecar state
    if bool(policy.get("load_tcd_state", False)):
        tcd_path = os.path.join(ckpt_dir, f"{tag}_tcd.pkl.gz")
        if os.path.exists(tcd_path):
            with gzip.open(tcd_path, "rb") as f:
                tcd_state = pickle.load(f)
            if model.load_tcd_state(tcd_state):
                stats = model.get_tcd_stats()
                print(
                    "   TCD state restored: "
                    f"edges={int(stats.get('edges', 0.0))}, "
                    f"assemblies={int(stats.get('assembly_count', 0.0))}"
                )
            else:
                print("   ⚠️  TCD state incompatible; rebuilding TCD map")
        else:
            print("   ⚠️  TCD state missing; rebuilding TCD map")

    mx.eval(model.parameters(), optimizer.state)

    return meta["step"], meta["epoch"], meta["best_val_loss"]


# ─── Data Loading ───────────────────────────────────────────────────

def _max_chunks_for_ctx(source_cfg: dict, ctx: int) -> int | None:
    by_ctx = source_cfg.get("max_chunks_by_ctx", {})
    if ctx in by_ctx:
        return by_ctx[ctx]
    if str(ctx) in by_ctx:
        return by_ctx[str(ctx)]
    return source_cfg.get("max_chunks")


def _load_hf_source_chunks(source_cfg: dict, *, max_length: int, tokenizer_name: str) -> list[mx.array]:
    from spike_llm.data.wikitext import load_hf_text_chunks, load_wikitext2

    dataset = source_cfg.get("dataset", "wikitext")
    dataset_config = source_cfg.get("config", source_cfg.get("dataset_config"))
    split = source_cfg.get("split", "train")
    max_chunks = source_cfg.get("max_chunks")

    if dataset == "wikitext-2-raw-v1":
        chunks = load_wikitext2(split, max_length, tokenizer_name)
        return chunks[:max_chunks] if max_chunks is not None else chunks

    return load_hf_text_chunks(
        dataset_name=dataset,
        dataset_config=dataset_config,
        split=split,
        max_length=max_length,
        tokenizer_name=tokenizer_name,
        text_field=source_cfg.get("text_field", "text"),
        max_chunks=max_chunks,
        streaming=bool(source_cfg.get("streaming", False)),
    )


def _load_training_chunks_by_ctx(config: dict, curriculum_enabled: bool) -> tuple[dict, dict[str, list[mx.array]]]:
    from spike_llm.data.wikitext import load_wikitext2

    data_cfg = config["data"]
    tokenizer_name = data_cfg["tokenizer"]

    if curriculum_enabled:
        contexts = sorted({64, 128, 256})
    else:
        contexts = [config["model"]["ctx_len"]]

    train_mix = data_cfg.get("train_mix")
    if train_mix:
        train_chunks_by_ctx = {}
        for ctx in contexts:
            source_entries = []
            for raw_source in train_mix:
                source_cfg = dict(raw_source)
                source_cfg["max_chunks"] = _max_chunks_for_ctx(source_cfg, ctx)
                chunks = _load_hf_source_chunks(
                    source_cfg,
                    max_length=ctx + 1,
                    tokenizer_name=tokenizer_name,
                )
                if not chunks:
                    raise ValueError(f"Training source {source_cfg.get('name', source_cfg.get('dataset'))} produced no chunks")
                source_entries.append({
                    "name": source_cfg.get("name", source_cfg.get("dataset", "source")),
                    "weight": float(source_cfg.get("weight", 1.0)),
                    "chunks": chunks,
                })
            train_chunks_by_ctx[ctx] = source_entries
        return train_chunks_by_ctx, _load_eval_sets(data_cfg, tokenizer_name)

    if curriculum_enabled:
        train_chunks_by_ctx = {
            ctx: load_wikitext2("train", ctx + 1, tokenizer_name)
            for ctx in contexts
        }
        val_chunks = load_wikitext2("validation", 257, tokenizer_name)
    else:
        max_length = config["model"]["ctx_len"] + 1
        train_chunks = load_wikitext2("train", max_length, tokenizer_name)
        train_chunks_by_ctx = {config["model"]["ctx_len"]: train_chunks}
        val_chunks = load_wikitext2("validation", max_length, tokenizer_name)
    return train_chunks_by_ctx, {"wikitext2": val_chunks}


def _load_eval_sets(data_cfg: dict, tokenizer_name: str) -> dict[str, list[mx.array]]:
    eval_sets_cfg = data_cfg.get("eval_sets")
    if not eval_sets_cfg:
        from spike_llm.data.wikitext import load_wikitext2
        return {"wikitext2": load_wikitext2("validation", 257, tokenizer_name)}

    eval_sets: dict[str, list[mx.array]] = {}
    for raw_source in eval_sets_cfg:
        source_cfg = dict(raw_source)
        source_cfg.setdefault("split", "validation")
        source_cfg.setdefault("max_chunks", 200)
        name = source_cfg.get("name", source_cfg.get("dataset", "validation"))
        chunks = _load_hf_source_chunks(source_cfg, max_length=257, tokenizer_name=tokenizer_name)
        if not chunks:
            raise ValueError(f"Eval source {name} produced no chunks")
        eval_sets[name] = chunks
    return eval_sets


def _sample_train_chunk(chunks_for_ctx):
    if not chunks_for_ctx:
        raise ValueError("No training chunks available for current context")

    if isinstance(chunks_for_ctx[0], dict):
        weights = [max(0.0, float(src["weight"])) for src in chunks_for_ctx]
        if sum(weights) <= 0:
            weights = [1.0] * len(chunks_for_ctx)
        source = random.choices(chunks_for_ctx, weights=weights, k=1)[0]
        chunks = source["chunks"]
        return chunks[random.randrange(len(chunks))]

    return chunks_for_ctx[random.randrange(len(chunks_for_ctx))]


def _describe_train_chunks(train_chunks_by_ctx: dict) -> str:
    parts = []
    for ctx, entries in train_chunks_by_ctx.items():
        if entries and isinstance(entries[0], dict):
            detail = "+".join(f"{src['name']}:{len(src['chunks'])}" for src in entries)
            parts.append(f"ctx{ctx}={detail}")
        else:
            parts.append(f"ctx{ctx}={len(entries)}")
    return ", ".join(parts)


def _pc_settled_guard_passes(
    stats: dict[str, float | str],
    *,
    min_valid_fraction: float = 0.75,
    min_control_strength: float = 0.45,
    min_verified_fraction: float = 0.60,
    max_error: float = 0.18,
) -> bool:
    """Return whether a same-chunk PC control pass is safe enough to train on."""
    return (
        float(stats.get("valid_prediction_fraction", 0.0)) >= min_valid_fraction
        and float(stats.get("control_strength_mean", 0.0)) >= min_control_strength
        and float(stats.get("verified_control_fraction", 0.0)) >= min_verified_fraction
        and float(stats.get("error_mean", 1.0)) <= max_error
    )


def _pc_causal_preflight_decision(
    *,
    base_ce: float,
    settled_ce: float,
    base_margin: float,
    settled_margin: float,
    base_rank: float,
    settled_rank: float,
    base_logprob: float,
    settled_logprob: float,
    artifact_pressure: float,
    generic_pressure: float,
    spike_delta: float,
    improve_ce: float = 0.0005,
    neutral_ce: float = 0.0002,
    regression_ce: float = 0.0015,
    margin_improve: float = 0.005,
    rank_improve: float = 0.0005,
    logprob_improve: float = 0.002,
    artifact_ceiling: float = 0.30,
    generic_ceiling: float = 0.32,
    spike_delta_ceiling: float = 0.012,
) -> tuple[bool, str]:
    """Decide whether a same-chunk PC settled pass causally helped enough."""
    delta_ce = settled_ce - base_ce
    if delta_ce > regression_ce:
        return False, "ce_regression"
    if artifact_pressure > artifact_ceiling:
        return False, "artifact_pressure"
    if generic_pressure > generic_ceiling:
        return False, "generic_pressure"
    if spike_delta > spike_delta_ceiling:
        return False, "spike_growth"
    if delta_ce <= -improve_ce:
        return True, "ce_improved"
    target_improved = (
        settled_margin >= base_margin + margin_improve
        or settled_rank <= base_rank - rank_improve
        or settled_logprob >= base_logprob + logprob_improve
    )
    if delta_ce <= neutral_ce and target_improved:
        return True, "target_improved"
    return False, "no_causal_gain"


def _filter_pc_component_valence_for_preflight(
    component_valence: dict[tuple[int, str], float],
    *,
    attempted: bool,
    used: bool,
    progress_positive: float,
    enabled: bool,
) -> dict[tuple[int, str], float]:
    """Keep PC negative credit, but require causal evidence for PC positive credit."""
    if not enabled or not component_valence:
        return component_valence
    allow_positive = (attempted and used) or (not attempted and progress_positive > 0.0)
    if allow_positive:
        return component_valence
    return {comp_key: comp_val for comp_key, comp_val in component_valence.items() if comp_val < 0.0}


def _component_valence_stats(component_valence: dict[tuple[int, str], float]) -> dict[str, float]:
    pos = [float(v) for v in component_valence.values() if float(v) > 0.0]
    neg = [float(v) for v in component_valence.values() if float(v) < 0.0]
    return {
        "count": float(len(component_valence)),
        "positive_count": float(len(pos)),
        "negative_count": float(len(neg)),
        "positive_sum": float(sum(pos)),
        "negative_sum": float(sum(neg)),
    }


def _gate_pc_component_valence_for_learning(
    component_valence: dict[tuple[int, str], float],
    *,
    attempted: bool,
    used: bool,
    progress_positive: float,
    enabled: bool,
    probe_enabled: bool = False,
    probe_credit_gain: float = 0.006,
    probe_min_progress: float = 0.008,
    pchit: int = 0,
    target_gate: float = 0.0,
    artifact_pressure: float = 0.0,
    generic_pressure: float = 0.0,
    artifact_ceiling: float = 0.30,
    generic_ceiling: float = 0.32,
    applied_control: float = 0.0,
    min_applied_control: float = 1e-7,
) -> tuple[dict[tuple[int, str], float], str, float]:
    """Gate PC component credit and report whether causal/probe credit survived."""
    if not enabled or not component_valence:
        return component_valence, "disabled_or_empty", progress_positive

    if attempted:
        if used:
            return component_valence, "causal_accept", progress_positive
        kept = {comp_key: comp_val for comp_key, comp_val in component_valence.items() if comp_val < 0.0}
        return kept, "preflight_reject", 0.0

    probe_ok = (
        probe_enabled
        and progress_positive >= probe_min_progress
        and pchit > 0
        and target_gate > 0.0
        and applied_control >= min_applied_control
        and artifact_pressure <= artifact_ceiling
        and generic_pressure <= generic_ceiling
    )
    if probe_ok:
        kept: dict[tuple[int, str], float] = {}
        kept_progress = 0.0
        for comp_key, raw_val in component_valence.items():
            comp_val = float(raw_val)
            if comp_val > 0.0:
                capped = min(comp_val, probe_credit_gain)
                kept[comp_key] = capped
                kept_progress += capped
            elif comp_val < 0.0:
                kept[comp_key] = comp_val
        return kept, "probe_accept", kept_progress

    kept = {comp_key: comp_val for comp_key, comp_val in component_valence.items() if comp_val < 0.0}
    if progress_positive <= 0.0:
        reason = "no_progress"
    elif pchit <= 0:
        reason = "no_component_hit"
    elif target_gate <= 0.0:
        reason = "target_gate"
    elif applied_control < min_applied_control:
        reason = "not_applied"
    elif artifact_pressure > artifact_ceiling or generic_pressure > generic_ceiling:
        reason = "pressure"
    else:
        reason = "probe_disabled"
    return kept, reason, 0.0


def _max_active_ratio_from_snapshot(ratios) -> float:
    if not ratios:
        return 0.0
    layers = ratios.values() if isinstance(ratios, dict) else ratios
    return max(
        (
            max(float(layer.get("att", 0.0)), float(layer.get("ffn", 0.0)))
            for layer in layers
            if isinstance(layer, dict)
        ),
        default=0.0,
    )


def _pc_component_valence(
    layer_errors: list[float],
    *,
    layer_progress: list[float] | None = None,
    layer_sources: list[str] | None = None,
    good_error: float,
    high_error: float,
    low_error: float,
    gain: float,
    target_gate: float = 1.0,
    confidence: float = 1.0,
    attractor: float = 0.0,
    margin: float = 0.0,
    repeat_pressure: float = 0.0,
    artifact_pressure: float = 0.0,
    symbol_pressure: float = 0.0,
    pc_valid_prediction: float = 1.0,
    pc_confidence: float = 1.0,
    pc_selected_error: float | None = None,
    pc_confidence_floor: float = 0.25,
    pc_progress_error_ceiling: float | None = None,
    pc_negative_credit_enabled: bool = True,
    positive_requires_target_gate: bool = True,
    confidence_positive_floor: float = 0.34,
    attractor_positive_ceiling: float = 0.27,
    margin_positive_floor: float = -3.0,
    attractor_negative_threshold: float = 0.28,
    repeat_negative_threshold: float = 0.11,
    margin_negative_threshold: float = -3.25,
    negative_gain_multiplier: float = 1.8,
    symbol_negative_gain: float = 0.045,
    generic_pressure: float = 0.0,
    target_logprob: float = -10.0,
    target_rank_proxy: float = 0.0,
    target_rank_bad_threshold: float = 0.20,
    low_error_positive_enabled: bool = False,
    low_error_positive_gain: float = 0.018,
    low_error_confidence_floor: float = 0.55,
    token_alignment_enabled: bool = False,
    token_alignment_logprob_floor: float = -6.0,
    source_credit_weights: dict[str, float] | None = None,
    progress_credit_enabled: bool = False,
    progress_floor: float = 0.008,
    progress_strong: float = 0.060,
    progress_credit_gain: float = 0.035,
    progress_max_error: float = 1.10,
    progress_artifact_pressure_ceiling: float = 0.32,
    progress_generic_pressure_ceiling: float = 0.35,
) -> tuple[dict[tuple[int, str], float], float, float, float, float]:
    """Convert PC layer errors into gated component-local credit signals.

    Positive PC credit is allowed only when the supervised target is plausible.
    Negative artifact/generic credit is routed separately at the TCD stream
    level, so PC progress cannot erase target credit through a global gate.
    """
    out: dict[tuple[int, str], float] = {}
    if gain <= 0.0:
        return out, 0.0, 0.0, 0.0, 0.0
    scalar_inputs = [
        good_error,
        high_error,
        low_error,
        gain,
        target_gate,
        confidence,
        attractor,
        margin,
        repeat_pressure,
        artifact_pressure,
        symbol_pressure,
        pc_valid_prediction,
        pc_confidence,
        generic_pressure,
        target_logprob,
        target_rank_proxy,
    ]
    if pc_selected_error is not None:
        scalar_inputs.append(pc_selected_error)
    if not all(_is_finite_float(v) for v in scalar_inputs):
        return out, 0.0, 0.0, 0.0, 0.0

    positive_gate = (
        pc_valid_prediction >= 0.75
        and pc_confidence >= pc_confidence_floor
        and (not positive_requires_target_gate or target_gate > 0.0)
        and confidence >= confidence_positive_floor
        and attractor <= attractor_positive_ceiling
        and margin > margin_positive_floor
        and target_rank_proxy <= target_rank_bad_threshold
    )
    margin_negative = margin <= margin_negative_threshold
    negative_gate = (
        artifact_pressure >= attractor_negative_threshold
        or symbol_pressure >= attractor_negative_threshold
        or generic_pressure >= attractor_negative_threshold
        or repeat_pressure >= repeat_negative_threshold
        or margin_negative
    )
    symbol_valence = -min(1.0, symbol_pressure) * symbol_negative_gain if negative_gate and symbol_pressure > 0.0 else 0.0

    good_den = max(1e-6, high_error - low_error)
    high_den = max(1e-6, 1.0 - high_error)
    low_den = max(1e-6, low_error)
    progress = layer_progress or [0.0] * len(layer_errors)
    sources_provided = layer_sources is not None
    sources = layer_sources or ["unknown"] * len(layer_errors)
    source_weights = source_credit_weights or {}
    progress_den = max(1e-6, progress_strong - progress_floor)
    progress_positive_total = 0.0
    token_alignment = 1.0
    if token_alignment_enabled:
        rank_strength = max(0.0, min(1.0, (target_rank_bad_threshold - target_rank_proxy) / max(1e-6, target_rank_bad_threshold)))
        margin_strength = 1.0 if margin > margin_positive_floor else 0.0
        logprob_strength = 1.0 if target_logprob >= token_alignment_logprob_floor else 0.0
        token_alignment = 0.35 + 0.65 * max(rank_strength, 0.5 * (margin_strength + logprob_strength))
    for layer_idx, err in enumerate(layer_errors):
        if not _is_finite_float(err):
            continue
        if layer_idx >= len(layer_errors) - 1:
            continue
        source = sources[layer_idx] if layer_idx < len(sources) else "unknown"
        source_lookup = source
        if source == "causal_topdown":
            source_lookup = "topdown"
        elif source == "learned_causal_topdown":
            source_lookup = "learned_topdown"
        elif source == "mixed_causal":
            source_lookup = "mixed"
        elif source == "mixed_learned_causal":
            source_lookup = "mixed_learned"
        elif source == "topdown":
            source_lookup = "samepass_topdown"
        source_weight = float(source_weights.get(source, source_weights.get(source_lookup, 1.0)))
        source_credit_allowed = (not sources_provided) or source in {
            "learned_causal_topdown",
            "mixed_learned_causal",
        }
        source_diagnostic_only = sources_provided and not source_credit_allowed
        if err > high_error:
            valence = (
                -min(1.0, (err - high_error) / high_den) * gain
                if pc_negative_credit_enabled and not source_diagnostic_only
                else 0.0
            )
        elif err < low_error:
            if pc_negative_credit_enabled and not source_diagnostic_only:
                valence = -min(1.0, (low_error - err) / low_den) * gain * 0.5
            elif (
                low_error_positive_enabled
                and positive_gate
                and pc_confidence >= low_error_confidence_floor
            ):
                low_strength = min(1.0, (low_error - err) / low_den)
                valence = low_strength * low_error_positive_gain
            else:
                valence = 0.0
        else:
            closeness = max(0.0, 1.0 - abs(err - good_error) / good_den)
            valence = closeness * gain if positive_gate and source_credit_allowed else 0.0

        progress_error_limit = progress_max_error if pc_progress_error_ceiling is None else min(progress_max_error, pc_progress_error_ceiling)
        progress_blocked_by_attractor = (
            artifact_pressure >= progress_artifact_pressure_ceiling
            or generic_pressure >= progress_generic_pressure_ceiling
        )
        if (
            progress_credit_enabled
            and positive_gate
            and source_credit_allowed
            and not progress_blocked_by_attractor
            and err <= progress_error_limit
            and (pc_selected_error is None or pc_selected_error <= progress_error_limit)
        ):
            rel_progress = progress[layer_idx] if layer_idx < len(progress) else 0.0
            if not _is_finite_float(rel_progress):
                rel_progress = 0.0
            progress_strength = max(0.0, min(1.0, (rel_progress - progress_floor) / progress_den))
            progress_valence = progress_strength * float(progress_credit_gain)
            if progress_valence > 0.0:
                valence = max(valence, progress_valence)
                progress_positive_total += progress_valence * max(0.0, source_weight) * token_alignment

        if abs(valence) < 1e-6 and negative_gate and pc_negative_credit_enabled and not source_diagnostic_only:
            pressure_strength = max(artifact_pressure, symbol_pressure, generic_pressure, repeat_pressure)
            valence = -min(1.0, max(pressure_strength, 0.5 if margin_negative else 0.0)) * gain * negative_gain_multiplier

        if valence > 0.0:
            valence *= source_weight * token_alignment
        if abs(valence) < 1e-6:
            continue
        out[(layer_idx, "att")] = valence
        out[(layer_idx, "ffn")] = valence * 0.65
    return out, float(positive_gate), float(negative_gate), symbol_valence, progress_positive_total


# ─── Training Loop ──────────────────────────────────────────────────

def train(config_path: str) -> None:
    """Main distillation training loop — with resume + graceful stop."""
    global _STOP_REQUESTED
    _STOP_REQUESTED = False

    # Register Ctrl+C handler
    signal.signal(signal.SIGINT, _signal_handler)
    signal.signal(signal.SIGTERM, _signal_handler)

    config = load_config(config_path)
    train_cfg = config["train"]
    if "seed" in train_cfg:
        random.seed(int(train_cfg["seed"]))

    print("=" * 60)
    print("ASTL Knowledge Distillation — Memory-Optimized")
    print("=" * 60)

    curriculum_enabled = train_cfg.get("schedule", "legacy") == "bio_curriculum"
    if curriculum_enabled:
        curriculum_cfg = train_cfg.get("curriculum", {})
        curriculum = BioCurriculumSchedule({
            **curriculum_cfg,
            "lr_peak": train_cfg.get("lr_peak", train_cfg.get("lr", 3.0e-4)),
            "max_steps": train_cfg["max_steps"],
        })
    else:
        curriculum = None

    train_chunks_by_ctx, eval_sets = _load_training_chunks_by_ctx(config, curriculum_enabled)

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
    resume_ckpt_dir = train_cfg.get("resume_checkpoint_dir", ckpt_dir)
    start_step = 0
    start_epoch = 0
    best_val_loss = float("inf")

    resume_enabled = bool(train_cfg.get("resume", True))
    resume_tag = str(train_cfg.get("resume_tag", "latest"))
    checkpoint_policy = train_cfg.get("checkpoint_policy", {}) or {}
    resume_info = (
        load_checkpoint(
            student,
            optimizer,
            resume_ckpt_dir,
            resume_tag,
            checkpoint_policy=checkpoint_policy,
        )
        if resume_enabled else None
    )
    if resume_info is not None:
        start_step, start_epoch, best_val_loss = resume_info
        print(f"\n🔄 RESUMED from step {start_step}, epoch {start_epoch}")
        print(f"   Best val loss so far: {best_val_loss:.4f}")
        print(f"   Checkpoint: {resume_ckpt_dir}/{resume_tag}.npz")
        if bool(train_cfg.get("reset_best_on_resume", False)):
            best_val_loss = float("inf")
            print("   Best tracking reset for this run's primary eval set")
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
    output_reg_cfg = config["model"].get("output_regularization", {})
    output_reg_enabled = bool(output_reg_cfg.get("enabled", False))
    artifact_token_ids = tuple(int(x) for x in output_reg_cfg.get("artifact_token_ids", ()))
    generic_token_ids = tuple(int(x) for x in output_reg_cfg.get("generic_token_ids", ()))
    output_reg_artifact_weight = float(output_reg_cfg.get("artifact_logit_penalty_weight", 0.0))
    output_reg_repeat_weight = float(output_reg_cfg.get("repeat_unlikelihood_weight", 0.0))
    output_reg_margin = float(output_reg_cfg.get("margin", 0.0))
    output_reg_pc_feedback = bool(output_reg_cfg.get("pc_feedback_enabled", False))
    output_reg_pressure_denominator = float(output_reg_cfg.get("pressure_denominator", 2.0))
    output_reg_pc_feedback_gain = float(output_reg_cfg.get("pc_feedback_gain", 1.0))
    outcome_cfg = output_reg_cfg.get("outcome_credit", {}) or {}
    outcome_credit_enabled = bool(outcome_cfg.get("enabled", False))
    outcome_margin_scale = float(outcome_cfg.get("margin_scale", 4.0))
    outcome_surprise_scale = float(outcome_cfg.get("surprise_scale", 8.0))
    outcome_attractor_weight = float(outcome_cfg.get("attractor_weight", 0.70))
    outcome_task_weight = float(outcome_cfg.get("task_weight", 0.65))
    outcome_attractor_component_weight = float(outcome_cfg.get("attractor_component_weight", 0.25))
    outcome_pc_weight = float(outcome_cfg.get("pc_weight", 0.10))
    pc_error_credit_gain = float(outcome_cfg.get("pc_error_credit_gain", 0.03))
    pc_good_error = float(outcome_cfg.get("pc_good_error", 0.45))
    pc_high_error = float(outcome_cfg.get("pc_high_error", 0.85))
    pc_low_error = float(outcome_cfg.get("pc_low_error", 0.20))
    pc_negative_gain_multiplier = float(outcome_cfg.get("pc_negative_gain_multiplier", 1.8))
    pc_positive_requires_target_gate = bool(outcome_cfg.get("pc_positive_requires_target_gate", True))
    pc_attractor_negative_threshold = float(outcome_cfg.get("pc_attractor_negative_threshold", 0.28))
    pc_repeat_negative_threshold = float(outcome_cfg.get("pc_repeat_negative_threshold", 0.11))
    pc_margin_negative_threshold = float(outcome_cfg.get("pc_margin_negative_threshold", -3.25))
    pc_confidence_positive_floor = float(outcome_cfg.get("pc_confidence_positive_floor", 0.34))
    pc_attractor_positive_ceiling = float(outcome_cfg.get("pc_attractor_positive_ceiling", 0.27))
    pc_margin_positive_floor = float(outcome_cfg.get("pc_margin_positive_floor", -3.0))
    symbol_negative_gain = float(outcome_cfg.get("symbol_negative_gain", 0.045))
    target_rank_bad_threshold = float(outcome_cfg.get("target_rank_bad_threshold", 0.20))
    target_bad_margin_threshold = float(outcome_cfg.get("target_bad_margin_threshold", -3.0))
    pc_progress_credit_enabled = bool(outcome_cfg.get("pc_progress_credit_enabled", False))
    pc_progress_floor = float(outcome_cfg.get("pc_progress_floor", 0.008))
    pc_progress_strong = float(outcome_cfg.get("pc_progress_strong", 0.060))
    pc_progress_credit_gain = float(outcome_cfg.get("pc_progress_credit_gain", 0.035))
    pc_progress_max_error = float(outcome_cfg.get("pc_progress_max_error", 1.10))
    pc_progress_error_ceiling = float(outcome_cfg.get("pc_progress_error_ceiling", pc_progress_max_error))
    pc_credit_confidence_floor = float(outcome_cfg.get("pc_credit_confidence_floor", 0.25))
    pc_negative_credit_enabled = bool(outcome_cfg.get("pc_negative_credit_enabled", True))
    pc_low_error_positive_enabled = bool(outcome_cfg.get("pc_low_error_positive_enabled", False))
    pc_low_error_positive_gain = float(outcome_cfg.get("pc_low_error_positive_gain", 0.018))
    pc_low_error_confidence_floor = float(outcome_cfg.get("pc_low_error_confidence_floor", 0.55))
    pc_token_alignment_enabled = bool(outcome_cfg.get("pc_token_alignment_enabled", False))
    pc_token_alignment_logprob_floor = float(outcome_cfg.get("pc_token_alignment_logprob_floor", -6.0))
    pc_credit_requires_preflight_accept = bool(outcome_cfg.get("pc_credit_requires_preflight_accept", False))
    pc_probe_credit_enabled = bool(outcome_cfg.get("pc_probe_credit_enabled", False))
    pc_probe_credit_gain = float(outcome_cfg.get("pc_probe_credit_gain", 0.006))
    pc_probe_min_progress = float(outcome_cfg.get("pc_probe_min_progress", pc_progress_floor))
    pc_probe_artifact_ceiling = float(outcome_cfg.get("pc_probe_artifact_ceiling", 0.30))
    pc_probe_generic_ceiling = float(outcome_cfg.get("pc_probe_generic_ceiling", 0.32))
    pc_min_applied_control = float(outcome_cfg.get("pc_min_applied_control", 1e-5))
    pc_probe_disable_after_windows = max(1, int(outcome_cfg.get("pc_probe_disable_after_windows", 2)))
    pc_probe_bad_windows = 0
    pc_probe_dormant = False
    pc_source_credit_weights = {
        str(k): float(v)
        for k, v in (outcome_cfg.get("pc_source_credit_weights", {}) or {}).items()
    }
    pc_progress_artifact_pressure_ceiling = float(outcome_cfg.get("pc_progress_artifact_pressure_ceiling", 0.32))
    pc_progress_generic_pressure_ceiling = float(outcome_cfg.get("pc_progress_generic_pressure_ceiling", 0.35))
    target_credit_confidence_floor = float(outcome_cfg.get("target_confidence_floor", 0.30))
    target_credit_confidence_good = float(outcome_cfg.get("target_confidence_good", 0.55))
    target_credit_attractor_gate = float(outcome_cfg.get("target_attractor_gate", 0.55))
    target_credit_margin_gate = float(outcome_cfg.get("target_margin_gate", -5.0))
    target_credit_surprise_gate = float(outcome_cfg.get("target_surprise_gate", 0.85))
    target_credit_surprise_damp = float(outcome_cfg.get("target_surprise_damp", 0.50))
    eval_every = train_cfg["eval_every"]
    force_eval_steps = {int(x) for x in (train_cfg.get("force_eval_steps", []) or [])}
    save_every = train_cfg.get("save_every", eval_every)  # default = eval_every
    save_latest = bool(checkpoint_policy.get("save_latest", True))
    save_best = bool(checkpoint_policy.get("save_best", True))
    save_final_latest = bool(checkpoint_policy.get("save_final_latest", save_latest))
    save_diagnostic = bool(checkpoint_policy.get("save_diagnostic", True))
    configured_chunk_size = train_cfg.get("tbptt_chunk", 8)
    ctx_len = config["model"]["ctx_len"]
    clip_grad_norm = train_cfg.get("clip_grad_norm", None)
    pc_ablation_cfg = train_cfg.get("pc_ablation", {}) or {}
    pc_ablation_enabled = bool(pc_ablation_cfg.get("enabled", False))
    pc_ablation_max_chunks = int(pc_ablation_cfg.get("max_chunks", 64))
    pc_ablation_auto_observe = bool(pc_ablation_cfg.get("auto_observe_on_regression", False))
    pc_ablation_regression_threshold = float(pc_ablation_cfg.get("regression_threshold", 0.01))
    pc_ablation_improvement_threshold = float(pc_ablation_cfg.get("improvement_threshold", 0.002))
    pc_ablation_patience = int(pc_ablation_cfg.get("patience", 2))
    pc_ablation_reset_pc = bool(pc_ablation_cfg.get("reset_predictive_coding", True))
    pc_ablation_bad_count = 0
    pc_ablation_better_count = 0
    pc_ablation_worse_count = 0
    pc_fallback_active = False
    pc_settling_cfg = train_cfg.get("pc_settling_probe", {}) or {}
    pc_settling_enabled = bool(pc_settling_cfg.get("enabled", False))
    pc_settling_max_chunks = int(pc_settling_cfg.get("max_chunks", 32))
    thought_probe_cfg = train_cfg.get("thought_probe", {}) or {}
    thought_probe_enabled = bool(thought_probe_cfg.get("enabled", False))
    thought_probe_max_chunks = int(thought_probe_cfg.get("max_chunks", 16))
    thought_probe_passes = max(1, int(thought_probe_cfg.get("passes", 2)))
    pc_settled_cfg = train_cfg.get("pc_settled_training", {}) or {}
    pc_settled_enabled = bool(pc_settled_cfg.get("enabled", False))
    pc_settled_interval = max(1, int(pc_settled_cfg.get("interval", 2)))
    pc_settled_min_valid = float(pc_settled_cfg.get("min_valid_fraction", 0.75))
    pc_settled_min_strength = float(pc_settled_cfg.get("min_control_strength", 0.45))
    pc_settled_min_verified = float(pc_settled_cfg.get("min_verified_fraction", 0.60))
    pc_settled_max_error = float(pc_settled_cfg.get("max_error", 0.18))
    pc_settled_regression_threshold = float(pc_settled_cfg.get("regression_threshold", 0.006))
    pc_settled_patience = max(1, int(pc_settled_cfg.get("patience", 2)))
    pc_settled_auto_fallback = bool(pc_settled_cfg.get("auto_fallback", True))
    pc_settled_preflight_enabled = bool(pc_settled_cfg.get("preflight_enabled", True))
    pc_settled_improve_ce = float(pc_settled_cfg.get("preflight_improve_ce", 0.0005))
    pc_settled_neutral_ce = float(pc_settled_cfg.get("preflight_neutral_ce", 0.0002))
    pc_settled_margin_improve = float(pc_settled_cfg.get("preflight_margin_improve", 0.005))
    pc_settled_rank_improve = float(pc_settled_cfg.get("preflight_rank_improve", 0.0005))
    pc_settled_logprob_improve = float(pc_settled_cfg.get("preflight_logprob_improve", 0.002))
    pc_settled_artifact_ceiling = float(pc_settled_cfg.get("preflight_artifact_ceiling", 0.30))
    pc_settled_generic_ceiling = float(pc_settled_cfg.get("preflight_generic_ceiling", 0.32))
    pc_settled_spike_delta_ceiling = float(pc_settled_cfg.get("preflight_spike_delta_ceiling", 0.012))
    pc_settled_bad_count = 0
    pc_settled_fallback_active = False
    pc_bootstrap_cfg = train_cfg.get("pc_bootstrap", {}) or {}
    pc_bootstrap_enabled = bool(pc_bootstrap_cfg.get("enabled", False))
    pc_bootstrap_warmup_steps = max(0, int(pc_bootstrap_cfg.get("warmup_steps", 50)))
    pc_bootstrap_interval = max(1, int(pc_bootstrap_cfg.get("interval", 8)))
    pc_bootstrap_starvation_steps = max(1, int(pc_bootstrap_cfg.get("starvation_steps", 100)))
    pc_bootstrap_control_start = float(pc_bootstrap_cfg.get("control_start", 0.05))
    pc_bootstrap_control_end = float(pc_bootstrap_cfg.get("control_end", 0.10))
    pc_bootstrap_control_warmup = max(1, int(pc_bootstrap_cfg.get("control_warmup_steps", 400)))
    pc_bootstrap_error_ceiling = float(pc_bootstrap_cfg.get("error_ceiling", 2.0))
    pc_bootstrap_hidden_cap = float(pc_bootstrap_cfg.get("hidden_cap", 0.001))
    pc_bootstrap_accept_window = max(1, int(pc_bootstrap_cfg.get("accept_window", 32)))
    pc_bootstrap_accept_required = max(1, int(pc_bootstrap_cfg.get("accept_required", 2)))
    pc_bootstrap_accept_ema_floor = float(pc_bootstrap_cfg.get("accept_ema_floor", 0.08))
    pc_bootstrap_accept_ema_decay = float(pc_bootstrap_cfg.get("accept_ema_decay", 0.90))
    pc_bootstrap_artifact_ceiling = float(pc_bootstrap_cfg.get("artifact_ceiling", pc_settled_artifact_ceiling))
    pc_bootstrap_generic_ceiling = float(pc_bootstrap_cfg.get("generic_ceiling", pc_settled_generic_ceiling))
    pc_bootstrap_enabled_for_step = [False]
    pc_bootstrap_strength_ref = [0.0]
    pc_bootstrap_starvation = 0
    pc_bootstrap_accept_history: list[int] = []
    pc_bootstrap_accept_ema = 0.0
    pc_hidden_sched_cfg = train_cfg.get("pc_hidden_correction_schedule", {}) or {}
    pc_hidden_sched_enabled = bool(pc_hidden_sched_cfg.get("enabled", False))
    pc_hidden_gain = float(pc_hidden_sched_cfg.get("start_gain", 0.0))
    pc_hidden_cap = float(pc_hidden_sched_cfg.get("start_cap", 0.0))
    pc_hidden_max_gain = float(pc_hidden_sched_cfg.get("max_gain", pc_hidden_gain))
    pc_hidden_max_cap = float(pc_hidden_sched_cfg.get("max_cap", pc_hidden_cap))
    pc_hidden_gain_step = float(pc_hidden_sched_cfg.get("gain_step", 0.005))
    pc_hidden_cap_step = float(pc_hidden_sched_cfg.get("cap_step", 0.0015))
    pc_hidden_min_cap = float(pc_hidden_sched_cfg.get("min_cap", 0.0))
    pc_hidden_increase_after = max(1, int(pc_hidden_sched_cfg.get("increase_after_windows", 3)))
    pc_hidden_reduce_after = max(1, int(pc_hidden_sched_cfg.get("reduce_after_windows", 2)))
    pc_hidden_good_windows = 0
    pc_hidden_bad_windows = 0
    if pc_hidden_sched_enabled:
        student.set_predictive_hidden_correction(enabled=True, gain=pc_hidden_gain, cap=pc_hidden_cap)
    pc_hint_cfg = train_cfg.get("pc_hint_schedule", {}) or {}
    pc_hint_enabled = bool(pc_hint_cfg.get("enabled", False))
    pc_hint_mix = float(pc_hint_cfg.get("start_mix", 0.0))
    pc_hint_max_mix = float(pc_hint_cfg.get("max_mix", pc_hint_mix))
    pc_hint_bad_delta_threshold = float(pc_hint_cfg.get("bad_hint_delta_threshold", 0.0))
    pc_hint_disable_after_windows = max(1, int(pc_hint_cfg.get("disable_after_windows", 2)))
    pc_hint_bad_windows = 0
    if pc_hint_enabled:
        student.set_predictive_tcd_mix(pc_hint_mix)
    pc_adapter_loss_cfg = train_cfg.get("pc_adapter_loss", {}) or {}
    pc_adapter_loss_enabled = bool(pc_adapter_loss_cfg.get("enabled", False))
    pc_adapter_loss_start = float(pc_adapter_loss_cfg.get("start_weight", 0.003))
    pc_adapter_loss_end = float(pc_adapter_loss_cfg.get("end_weight", 0.015))
    pc_adapter_loss_warmup = max(1, int(pc_adapter_loss_cfg.get("warmup_steps", 300)))
    pc_adapter_loss_delay = max(0, int(pc_adapter_loss_cfg.get("delay_steps", 0)))
    pc_adapter_loss_weight_ref = [0.0]
    pc_warmstart_cfg = train_cfg.get("pc_warmstart", {}) or {}
    pc_warmstart_enabled = bool(pc_warmstart_cfg.get("enabled", False))
    pc_warmstart_steps = max(0, int(pc_warmstart_cfg.get("steps", 0)))
    pc_warmstart_adapter_only = bool(pc_warmstart_cfg.get("adapter_only", True))

    def _pc_adapter_loss_weight_for_step(local_step: int) -> float:
        if not pc_adapter_loss_enabled:
            return 0.0
        elapsed = max(0, int(local_step) - int(start_step) - pc_adapter_loss_delay)
        if elapsed <= 0:
            return pc_adapter_loss_start
        frac = min(1.0, elapsed / float(pc_adapter_loss_warmup))
        return pc_adapter_loss_start + frac * (pc_adapter_loss_end - pc_adapter_loss_start)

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
        output_reg = output_regularization_loss(
            student_logits,
            chunk_target,
            input_ids=chunk_input,
            artifact_token_ids=artifact_token_ids,
            artifact_weight=output_reg_artifact_weight if output_reg_enabled else 0.0,
            repeat_weight=output_reg_repeat_weight if output_reg_enabled else 0.0,
            margin=output_reg_margin,
        )
        repeat_pressure, artifact_pressure = output_attractor_pressure(
            student_logits,
            chunk_target,
            input_ids=chunk_input,
            artifact_token_ids=artifact_token_ids,
            margin=output_reg_margin,
            pressure_denominator=output_reg_pressure_denominator,
        )
        symbol_pressure = symbol_negative_pressure(
            student_logits,
            chunk_target,
            artifact_token_ids=artifact_token_ids,
            margin=output_reg_margin,
            pressure_denominator=output_reg_pressure_denominator,
        )
        evidence = target_evidence(
            student_logits,
            chunk_target,
            artifact_token_ids=artifact_token_ids,
            generic_token_ids=generic_token_ids,
            bad_margin_threshold=target_bad_margin_threshold,
            bad_rank_threshold=target_rank_bad_threshold,
        )
        (
            surprise,
            confidence,
            margin,
            attractor,
            task_valence,
            attractor_valence,
            pc_valence,
            valence,
        ) = outcome_credit_components(
            student_logits,
            chunk_target,
            repeat_pressure=repeat_pressure,
            artifact_pressure=artifact_pressure,
            margin_scale=outcome_margin_scale,
            surprise_scale=outcome_surprise_scale,
            attractor_weight=outcome_attractor_weight,
            task_weight=outcome_task_weight,
            attractor_component_weight=outcome_attractor_component_weight,
            pc_weight=outcome_pc_weight,
        )
        target_credit, target_gate = target_clamped_credit(
            surprise=surprise,
            confidence=confidence,
            margin=margin,
            attractor=attractor,
            confidence_floor=target_credit_confidence_floor,
            confidence_good=target_credit_confidence_good,
            attractor_gate=target_credit_attractor_gate,
            margin_gate=target_credit_margin_gate,
            surprise_gate=target_credit_surprise_gate,
            surprise_damp=target_credit_surprise_damp,
        )
        free_valence = mx.minimum(valence, mx.array(0.0, dtype=mx.float32))
        pc_adapter_loss = model.predictive_coding_adapter_loss()
        pc_adapter_weight = mx.array(pc_adapter_loss_weight_ref[0], dtype=mx.float32)
        pc_adapter_weighted = pc_adapter_weight * pc_adapter_loss
        return (
            loss + firing_reg + output_reg + pc_adapter_weighted,
            kl,
            ce,
            firing_reg,
            firing_reg_low,
            firing_reg_high,
            output_reg,
            pc_adapter_loss,
            pc_adapter_weighted,
            repeat_pressure,
            artifact_pressure,
            symbol_pressure,
            surprise,
            confidence,
            margin,
            attractor,
            task_valence,
            attractor_valence,
            pc_valence,
            valence,
            target_credit,
            target_gate,
            free_valence,
            evidence.target_logprob,
            evidence.target_margin,
            evidence.target_rank_proxy,
            evidence.top1_is_target,
            evidence.top1_is_artifact,
            evidence.top1_is_generic,
            evidence.artifact_negative_pressure,
            evidence.generic_negative_pressure,
        )

    # Để tối ưu hóa và đảm bảo cập nhật trọng số hoạt động hoàn hảo 100% trong MLX,
    # chúng ta sẽ thực thi Eager Mode cho bước forward/backward. Nhờ cơ chế lazy của MLX,
    # eager mode vẫn cực kỳ nhanh mà không có bất kỳ rủi ro đóng băng đồ thị tính toán tĩnh nào!
    loss_and_grad = nn.value_and_grad(student, train_step_chunk)

    def prepare_pc_settled_training(model, chunk_input, chunk_target, *, attempt: bool) -> dict[str, float]:
        metrics = {
            "attempted": 0.0,
            "used": 0.0,
            "fallback": 0.0,
            "rejected": 0.0,
            "base_ce": 0.0,
            "settled_ce": 0.0,
            "delta_ce": 0.0,
            "target_delta_logprob": 0.0,
            "target_delta_margin": 0.0,
            "target_delta_rank": 0.0,
            "artifact_pressure": 0.0,
            "generic_pressure": 0.0,
            "spike_delta": 0.0,
            "control_strength": 0.0,
            "verified": 0.0,
            "error": 0.0,
            "valid": 0.0,
            "bootstrap_attempted": 0.0,
            "bootstrap_accepted": 0.0,
            "bootstrap_applied": 0.0,
        }
        if not attempt:
            if hasattr(model, "reset_for_training_chunk"):
                model.reset_for_training_chunk(preserve_predictive_slow=True)
            else:
                model.reset_state(reset_predictive_coding=True)
            return metrics

        def _evidence_metrics(logits) -> dict[str, float]:
            ce = cross_entropy_loss(logits, chunk_target)
            repeat_p, artifact_p = output_attractor_pressure(
                logits,
                chunk_target,
                input_ids=chunk_input,
                artifact_token_ids=artifact_token_ids,
                margin=output_reg_margin,
                pressure_denominator=output_reg_pressure_denominator,
            )
            evidence = target_evidence(
                logits,
                chunk_target,
                artifact_token_ids=artifact_token_ids,
                generic_token_ids=generic_token_ids,
                bad_margin_threshold=target_bad_margin_threshold,
                bad_rank_threshold=target_rank_bad_threshold,
            )
            mx.eval(
                ce,
                repeat_p,
                artifact_p,
                evidence.target_logprob,
                evidence.target_margin,
                evidence.target_rank_proxy,
                evidence.artifact_negative_pressure,
                evidence.generic_negative_pressure,
            )
            return {
                "ce": float(ce.item()),
                "artifact_pressure": max(float(artifact_p.item()), float(evidence.artifact_negative_pressure.item())),
                "generic_pressure": float(evidence.generic_negative_pressure.item()),
                "target_logprob": float(evidence.target_logprob.item()),
                "target_margin": float(evidence.target_margin.item()),
                "target_rank": float(evidence.target_rank_proxy.item()),
            }

        metrics["attempted"] = 1.0
        pre_attempt_warmup = model.get_predictive_coding_warmup_steps()
        model.set_predictive_coding_mode("control", warmup_steps=0)
        if hasattr(model, "reset_for_training_chunk"):
            model.reset_for_training_chunk(preserve_predictive_slow=True)
        else:
            model.reset_state(reset_predictive_coding=True)
        pre_chunk_pc_state = model.get_predictive_coding_runtime_state()
        if pc_bootstrap_enabled_for_step[0]:
            model.set_predictive_bootstrap_control(
                enabled=True,
                strength=pc_bootstrap_strength_ref[0],
                error_ceiling=pc_bootstrap_error_ceiling,
            )
        base_logits = model(chunk_input)
        base_metrics = _evidence_metrics(base_logits)
        pc_stats = model.get_predictive_coding_stats()
        base_ratios = model._tracker.get_layer_active_ratios()
        base_spike_max = _max_active_ratio_from_snapshot(base_ratios)
        base_pc_state = model.get_predictive_coding_runtime_state()
        metrics["base_ce"] = base_metrics["ce"]
        metrics["control_strength"] = float(pc_stats.get("control_strength_mean", 0.0))
        metrics["verified"] = float(pc_stats.get("verified_control_fraction", 0.0))
        metrics["error"] = float(pc_stats.get("error_mean", 0.0))
        metrics["valid"] = float(pc_stats.get("valid_prediction_fraction", 0.0))
        can_use = _pc_settled_guard_passes(
            pc_stats,
            min_valid_fraction=pc_settled_min_valid,
            min_control_strength=pc_settled_min_strength,
            min_verified_fraction=pc_settled_min_verified,
            max_error=pc_settled_max_error,
        )
        del base_logits
        bootstrap_attempt = bool(pc_bootstrap_enabled_for_step[0]) and not can_use
        if can_use and not pc_settled_preflight_enabled:
            metrics["used"] = 1.0
            model.reset_state(reset_predictive_coding=False)
        elif can_use or bootstrap_attempt:
            if bootstrap_attempt:
                metrics["bootstrap_attempted"] = 1.0
            model.load_predictive_coding_runtime_state(base_pc_state)
            model.reset_state(reset_predictive_coding=False)
            settled_logits = model(chunk_input)
            settled_metrics = _evidence_metrics(settled_logits)
            settled_ratios = model._tracker.get_layer_active_ratios()
            settled_stats = model.get_predictive_coding_stats()
            del settled_logits
            spike_delta = _max_active_ratio_from_snapshot(settled_ratios) - base_spike_max
            accept, _reason = _pc_causal_preflight_decision(
                base_ce=base_metrics["ce"],
                settled_ce=settled_metrics["ce"],
                base_margin=base_metrics["target_margin"],
                settled_margin=settled_metrics["target_margin"],
                base_rank=base_metrics["target_rank"],
                settled_rank=settled_metrics["target_rank"],
                base_logprob=base_metrics["target_logprob"],
                settled_logprob=settled_metrics["target_logprob"],
                artifact_pressure=settled_metrics["artifact_pressure"],
                generic_pressure=settled_metrics["generic_pressure"],
                spike_delta=spike_delta,
                improve_ce=pc_settled_improve_ce,
                neutral_ce=pc_settled_neutral_ce,
                regression_ce=pc_settled_regression_threshold,
                margin_improve=pc_settled_margin_improve,
                rank_improve=pc_settled_rank_improve,
                logprob_improve=pc_settled_logprob_improve,
                artifact_ceiling=pc_bootstrap_artifact_ceiling if bootstrap_attempt else pc_settled_artifact_ceiling,
                generic_ceiling=pc_bootstrap_generic_ceiling if bootstrap_attempt else pc_settled_generic_ceiling,
                spike_delta_ceiling=pc_settled_spike_delta_ceiling,
            )
            applied_ctrl = float(settled_stats.get("applied_control_mean", 0.0))
            generated_ctrl = float(settled_stats.get("control_gate_mean", 0.0))
            metrics["settled_ce"] = settled_metrics["ce"]
            metrics["delta_ce"] = settled_metrics["ce"] - base_metrics["ce"]
            metrics["target_delta_logprob"] = settled_metrics["target_logprob"] - base_metrics["target_logprob"]
            metrics["target_delta_margin"] = settled_metrics["target_margin"] - base_metrics["target_margin"]
            metrics["target_delta_rank"] = settled_metrics["target_rank"] - base_metrics["target_rank"]
            metrics["artifact_pressure"] = settled_metrics["artifact_pressure"]
            metrics["generic_pressure"] = settled_metrics["generic_pressure"]
            metrics["spike_delta"] = spike_delta
            metrics["bootstrap_applied"] = max(applied_ctrl, generated_ctrl) if bootstrap_attempt else 0.0
            if accept:
                metrics["used"] = 1.0
                if bootstrap_attempt:
                    metrics["bootstrap_accepted"] = 1.0
                model.load_predictive_coding_runtime_state(base_pc_state)
                model.set_predictive_bootstrap_control(enabled=False, strength=0.0)
                model.reset_state(reset_predictive_coding=False)
            else:
                metrics["rejected"] = 1.0
                metrics["fallback"] = 1.0
                model.load_predictive_coding_runtime_state(pre_chunk_pc_state)
                model.set_predictive_bootstrap_control(enabled=False, strength=0.0)
                if hasattr(model, "reset_for_training_chunk"):
                    model.reset_for_training_chunk(preserve_predictive_slow=True)
                else:
                    model.reset_state(reset_predictive_coding=True)
        else:
            metrics["fallback"] = 1.0
            model.load_predictive_coding_runtime_state(pre_chunk_pc_state)
            if hasattr(model, "reset_for_training_chunk"):
                model.reset_for_training_chunk(preserve_predictive_slow=True)
            else:
                model.reset_state(reset_predictive_coding=True)
        gc.collect()
        if hasattr(mx, "clear_cache"):
            mx.clear_cache()
        model.set_predictive_bootstrap_control(enabled=False, strength=0.0)
        model.set_predictive_coding_mode("control", warmup_steps=pre_attempt_warmup)
        return metrics

    chunk_label = "auto(ctx)" if configured_chunk_size == "auto" else configured_chunk_size
    print(f"\nConfig: {config['model']['n_layer']}L, D={config['model']['n_embd']}, "
          f"ctx={ctx_len}, chunk={chunk_label}")
    print(f"Distill: α={alpha}, T={temperature}")
    if output_reg_enabled:
        print(
            "OutputReg: "
            f"artifact_w={output_reg_artifact_weight}, repeat_w={output_reg_repeat_weight}, "
            f"margin={output_reg_margin}, ids={list(artifact_token_ids)}, "
            f"pc_feedback={output_reg_pc_feedback}, outcome_credit={outcome_credit_enabled}"
        )
    if pc_settled_enabled:
        print(
            "PCSettled: "
            f"interval={pc_settled_interval}, guard valid>={pc_settled_min_valid:.2f}, "
            f"ctrl>={pc_settled_min_strength:.2f}, verified>={pc_settled_min_verified:.2f}, "
            f"err<={pc_settled_max_error:.3f}, preflight={pc_settled_preflight_enabled}, "
            f"auto_fallback={pc_settled_auto_fallback}"
        )
        pc_control_strength_cap = float(
            (config["model"].get("predictive_coding", {}) or {}).get(
                "control_strength_multiplier",
                1.0,
            )
        )
        if pc_settled_min_strength > pc_control_strength_cap + 1e-9:
            print(
                "  ⚠️  PCSettled guard may starve PC: "
                f"min_control_strength={pc_settled_min_strength:.3f} exceeds "
                f"control_strength_multiplier={pc_control_strength_cap:.3f}"
            )
    if thought_probe_enabled:
        print(
            "ThoughtProbe: "
            f"passes={thought_probe_passes}, max_chunks={thought_probe_max_chunks}, audit_only=True"
        )
    if pc_bootstrap_enabled:
        print(
            "PCBootstrap: "
            f"warmup={pc_bootstrap_warmup_steps}, interval={pc_bootstrap_interval}, "
            f"strength={pc_bootstrap_control_start:.3f}->{pc_bootstrap_control_end:.3f}/"
            f"{pc_bootstrap_control_warmup}, accept={pc_bootstrap_accept_required}/"
            f"{pc_bootstrap_accept_window}, ema>={pc_bootstrap_accept_ema_floor:.2f}"
        )
    if pc_hidden_sched_enabled:
        print(
            "PCHiddenSchedule: "
            f"gain={pc_hidden_gain:.3f}->{pc_hidden_max_gain:.3f}, "
            f"cap={pc_hidden_cap:.3f}->{pc_hidden_max_cap:.3f}, "
            f"windows +{pc_hidden_increase_after}/-{pc_hidden_reduce_after}"
        )
    if pc_probe_credit_enabled:
        print(
            "PCProbeCredit: "
            f"gain<={pc_probe_credit_gain:.4f}, progress>={pc_probe_min_progress:.4f}, "
            f"applied>={pc_min_applied_control:.1e}, "
            f"pressure<={pc_probe_artifact_ceiling:.2f}/{pc_probe_generic_ceiling:.2f}"
        )
    if pc_hint_enabled:
        print(
            "PCHintSchedule: "
            f"mix={pc_hint_mix:.3f}->{pc_hint_max_mix:.3f}, "
            f"disable_after={pc_hint_disable_after_windows} bad windows"
        )
    if pc_adapter_loss_enabled:
        adapter_stats = student.get_predictive_coding_adapter_stats()
        print(
            "PCAdapterLoss: "
            f"rank={int(adapter_stats.get('rank', 0.0))}, "
            f"weight={pc_adapter_loss_start:.4f}->{pc_adapter_loss_end:.4f}/"
            f"{pc_adapter_loss_warmup} steps, delay={pc_adapter_loss_delay}"
        )
    if pc_warmstart_enabled and pc_warmstart_steps > 0:
        print(
            "PCWarmStart: "
            f"steps={pc_warmstart_steps}, adapter_only={pc_warmstart_adapter_only}"
        )
    print(
        "Optimizer: Adafactor, "
        f"lr={lr}, warmup={warmup}, relative_step=False, "
        f"scale_parameter={train_cfg.get('scale_parameter', False)}, clip={clip_grad_norm}"
    )
    if curriculum_enabled:
        print(f"Train chunks: {_describe_train_chunks(train_chunks_by_ctx)}, steps={max_steps}")
        print("Schedule: bio_curriculum + closed-loop homeostasis")
    else:
        print(f"Train chunks: {_describe_train_chunks(train_chunks_by_ctx)}, steps={max_steps}")
    print(f"Eval sets: {', '.join(f'{name}={len(chunks)}' for name, chunks in eval_sets.items())}")
    print("Memory: BF16 trainable weights + F32 WKV/ALIF/loss hot spots + Gate(1 pass)")
    latest_msg = f"latest every {save_every} steps" if save_latest and save_every else "latest disabled"
    best_msg = "best enabled" if save_best else "best disabled"
    final_msg = "final latest enabled" if save_final_latest else "final latest disabled"
    print(f"Checkpoint: {latest_msg}, {best_msg}, {final_msg} → {ckpt_dir}")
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
    running_output_reg = 0.0
    running_pc_adapter_loss = 0.0
    running_pc_adapter_weighted = 0.0
    running_pc_adapter_weight = 0.0
    running_pc_adapter_learned_error = 0.0
    running_pc_adapter_raw_error = 0.0
    running_pc_adapter_improvement = 0.0
    running_pc_adapter_valid = 0.0
    running_repeat_pressure = 0.0
    running_artifact_pressure = 0.0
    running_symbol_pressure = 0.0
    running_surprise = 0.0
    running_confidence = 0.0
    running_margin = 0.0
    running_attractor = 0.0
    running_task_valence = 0.0
    running_attractor_valence = 0.0
    running_pc_valence = 0.0
    running_pc_positive_gate = 0.0
    running_pc_negative_gate = 0.0
    running_pc_progress_positive = 0.0
    running_pc_kept_progress_positive = 0.0
    running_pc_raw_comp_count = 0.0
    running_pc_raw_comp_pos_sum = 0.0
    running_pc_raw_comp_neg_sum = 0.0
    running_pc_kept_comp_count = 0.0
    running_pc_kept_comp_pos_sum = 0.0
    running_pc_kept_comp_neg_sum = 0.0
    running_pc_pchit_raw = 0.0
    running_pc_pchit_kept = 0.0
    running_pc_probe_accept = 0.0
    running_pc_causal_accept = 0.0
    running_pc_credit_delta_pos = 0.0
    running_pc_credit_delta_neg = 0.0
    running_pc_filter_target_gate = 0.0
    running_pc_filter_not_applied = 0.0
    running_pc_applied_control = 0.0
    running_pc_applied_hidden = 0.0
    running_symbol_valence = 0.0
    running_valence = 0.0
    running_target_credit = 0.0
    running_target_gate = 0.0
    running_free_valence = 0.0
    running_target_logprob = 0.0
    running_target_margin_metric = 0.0
    running_target_rank_proxy = 0.0
    running_top1_is_target = 0.0
    running_top1_is_artifact = 0.0
    running_top1_is_generic = 0.0
    running_artifact_negative_pressure = 0.0
    running_generic_negative_pressure = 0.0
    running_pc_settled_attempted = 0.0
    running_pc_settled_used = 0.0
    running_pc_settled_fallback = 0.0
    running_pc_settled_rejected = 0.0
    running_pc_settled_base_ce = 0.0
    running_pc_settled_delta_ce = 0.0
    running_pc_settled_target_logp_delta = 0.0
    running_pc_settled_target_margin_delta = 0.0
    running_pc_settled_target_rank_delta = 0.0
    running_pc_settled_artifact_pressure = 0.0
    running_pc_settled_generic_pressure = 0.0
    running_pc_settled_spike_delta = 0.0
    running_pc_settled_control_strength = 0.0
    running_pc_settled_verified = 0.0
    running_pc_settled_error = 0.0
    running_pc_settled_valid = 0.0
    running_pc_bootstrap_attempted = 0.0
    running_pc_bootstrap_accepted = 0.0
    running_pc_bootstrap_applied = 0.0
    running_metric_finite = 0.0
    log_interval = max(1, min(10, max_steps // 50))
    train_start_time = time.time()
    fatal_training_error = False
    fatal_training_error_reason = ""

    while step < max_steps and not _STOP_REQUESTED:
        epoch += 1
        t0 = time.time()
        schedule_step = step
        current_ctx = curriculum.ctx_for_step(schedule_step) if curriculum else ctx_len
        chunks_for_ctx = train_chunks_by_ctx[current_ctx]
        chunk = _sample_train_chunk(chunks_for_ctx)
        input_ids = chunk[:-1]
        target_ids = chunk[1:]

        teacher_logits = compute_teacher_logits_for_chunk(
            chunk, teacher_weights, teacher_n_layer, teacher_n_embd, student_vocab,
        )
        gc.collect()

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
        pc_adapter_loss_weight_ref[0] = _pc_adapter_loss_weight_for_step(schedule_step)

        if controller is not None:
            student.set_homeostatic_offsets(controller.att_offsets, controller.ffn_offsets)

        elapsed_steps = max(0, schedule_step - start_step)
        bootstrap_frac = min(1.0, elapsed_steps / float(pc_bootstrap_control_warmup))
        pc_bootstrap_strength_ref[0] = (
            pc_bootstrap_control_start
            + bootstrap_frac * (pc_bootstrap_control_end - pc_bootstrap_control_start)
        )
        bootstrap_due = (
            pc_bootstrap_enabled
            and elapsed_steps >= pc_bootstrap_warmup_steps
            and (
                elapsed_steps % pc_bootstrap_interval == 0
                or pc_bootstrap_starvation >= pc_bootstrap_starvation_steps
            )
        )
        pc_bootstrap_enabled_for_step[0] = bootstrap_due
        pc_settled_attempt = (
            pc_settled_enabled
            and not pc_settled_fallback_active
            and (((schedule_step - start_step) % pc_settled_interval == 0) or bootstrap_due)
        )
        pc_settled_metrics = prepare_pc_settled_training(
            student,
            c_input,
            c_target,
            attempt=pc_settled_attempt,
        )

        (
            loss,
            kl,
            ce,
            firing_reg,
            firing_reg_low,
            firing_reg_high,
            output_reg,
            pc_adapter_loss,
            pc_adapter_weighted,
            repeat_pressure,
            artifact_pressure,
            symbol_pressure,
            surprise,
            confidence,
            margin,
            attractor,
            task_valence,
            attractor_valence,
            pc_valence,
            valence,
            target_credit,
            target_gate,
            free_valence,
            target_logprob,
            target_margin_metric,
            target_rank_proxy,
            top1_is_target,
            top1_is_artifact,
            top1_is_generic,
            artifact_negative_pressure,
            generic_negative_pressure,
        ), grads = loss_and_grad(
            student, c_input, c_target, c_teacher
        )

        tensors_to_eval, keys = student._tracker.commit_current_step()
        mx.eval(
            loss,
            kl,
            ce,
            firing_reg,
            firing_reg_low,
            firing_reg_high,
            output_reg,
            pc_adapter_loss,
            pc_adapter_weighted,
            repeat_pressure,
            artifact_pressure,
            symbol_pressure,
            surprise,
            confidence,
            margin,
            attractor,
            task_valence,
            attractor_valence,
            pc_valence,
            valence,
            target_credit,
            target_gate,
            free_valence,
            target_logprob,
            target_margin_metric,
            target_rank_proxy,
            top1_is_target,
            top1_is_artifact,
            top1_is_generic,
            artifact_negative_pressure,
            generic_negative_pressure,
            *tensors_to_eval,
        )
        student._tracker.append_evaluated_stats(tensors_to_eval, keys)
        loss_value = loss.item()
        kl_value = kl.item()
        ce_value = ce.item()
        firing_reg_value = firing_reg.item()
        firing_reg_low_value = firing_reg_low.item()
        firing_reg_high_value = firing_reg_high.item()
        output_reg_value = output_reg.item()
        pc_adapter_loss_value = pc_adapter_loss.item()
        pc_adapter_weighted_value = pc_adapter_weighted.item()
        critical_values = {
            "loss": loss_value,
            "ce": ce_value,
            "firing_reg": firing_reg_value,
            "output_reg": output_reg_value,
            "pc_adapter_weighted": pc_adapter_weighted_value,
        }
        bad_critical = [
            f"{name}={value}" for name, value in critical_values.items()
            if not _is_finite_float(value)
        ]
        if bad_critical:
            fatal_training_error = True
            fatal_training_error_reason = "nonfinite_loss:" + ",".join(bad_critical)
            print(
                f"  🛑 NaNGuard step={schedule_step + 1}: "
                f"{fatal_training_error_reason}; optimizer update skipped"
            )
            student.eval_and_detach_state()
            del loss, kl, ce, firing_reg, firing_reg_low, firing_reg_high
            del output_reg, pc_adapter_loss, pc_adapter_weighted
            del repeat_pressure, artifact_pressure, symbol_pressure, grads
            del surprise, confidence, margin, attractor, task_valence, attractor_valence, pc_valence, valence
            del target_logprob, target_margin_metric, target_rank_proxy
            del top1_is_target, top1_is_artifact, top1_is_generic
            del artifact_negative_pressure, generic_negative_pressure
            break

        repeat_pressure_value = repeat_pressure.item()
        artifact_pressure_value = artifact_pressure.item()
        symbol_pressure_value = symbol_pressure.item()
        surprise_value = surprise.item()
        confidence_value = confidence.item()
        margin_value = margin.item()
        attractor_value = attractor.item()
        task_valence_value = task_valence.item()
        attractor_valence_value = attractor_valence.item()
        pc_valence_value = pc_valence.item()
        valence_value = valence.item()
        target_credit_value = target_credit.item()
        target_gate_value = target_gate.item()
        free_valence_value = free_valence.item()
        pc_adapter_stats_value = student.get_predictive_coding_adapter_stats()
        target_logprob_value = target_logprob.item()
        target_margin_metric_value = target_margin_metric.item()
        target_rank_proxy_value = target_rank_proxy.item()
        top1_is_target_value = top1_is_target.item()
        top1_is_artifact_value = top1_is_artifact.item()
        top1_is_generic_value = top1_is_generic.item()
        artifact_negative_pressure_value = artifact_negative_pressure.item()
        generic_negative_pressure_value = generic_negative_pressure.item()
        metric_finite = 1.0
        metric_values = {
            "repeat_pressure": repeat_pressure_value,
            "artifact_pressure": artifact_pressure_value,
            "symbol_pressure": symbol_pressure_value,
            "surprise": surprise_value,
            "confidence": confidence_value,
            "margin": margin_value,
            "attractor": attractor_value,
            "task_valence": task_valence_value,
            "attractor_valence": attractor_valence_value,
            "pc_valence": pc_valence_value,
            "valence": valence_value,
            "target_credit": target_credit_value,
            "target_gate": target_gate_value,
            "free_valence": free_valence_value,
            "target_logprob": target_logprob_value,
            "target_margin": target_margin_metric_value,
            "target_rank_proxy": target_rank_proxy_value,
            "top1_is_target": top1_is_target_value,
            "top1_is_artifact": top1_is_artifact_value,
            "top1_is_generic": top1_is_generic_value,
            "artifact_negative_pressure": artifact_negative_pressure_value,
            "generic_negative_pressure": generic_negative_pressure_value,
        }
        for metric_name, metric_value in list(metric_values.items()):
            safe_value, is_finite = _safe_metric_float(metric_value)
            if not is_finite:
                metric_finite = 0.0
                metric_values[metric_name] = safe_value
        repeat_pressure_value = metric_values["repeat_pressure"]
        artifact_pressure_value = metric_values["artifact_pressure"]
        symbol_pressure_value = metric_values["symbol_pressure"]
        surprise_value = metric_values["surprise"]
        confidence_value = metric_values["confidence"]
        margin_value = metric_values["margin"]
        attractor_value = metric_values["attractor"]
        task_valence_value = metric_values["task_valence"]
        attractor_valence_value = metric_values["attractor_valence"]
        pc_valence_value = metric_values["pc_valence"]
        valence_value = metric_values["valence"]
        target_credit_value = metric_values["target_credit"]
        target_gate_value = metric_values["target_gate"]
        free_valence_value = metric_values["free_valence"]
        target_logprob_value = metric_values["target_logprob"]
        target_margin_metric_value = metric_values["target_margin"]
        target_rank_proxy_value = metric_values["target_rank_proxy"]
        top1_is_target_value = metric_values["top1_is_target"]
        top1_is_artifact_value = metric_values["top1_is_artifact"]
        top1_is_generic_value = metric_values["top1_is_generic"]
        artifact_negative_pressure_value = metric_values["artifact_negative_pressure"]
        generic_negative_pressure_value = metric_values["generic_negative_pressure"]
        if output_reg_pc_feedback:
            student.observe_predictive_token_feedback(
                repeat_score=min(1.0, repeat_pressure_value * output_reg_pc_feedback_gain),
                artifact_score=min(1.0, artifact_pressure_value * output_reg_pc_feedback_gain),
            )

        ratios = student._tracker.get_layer_active_ratios()
        decision = None
        if controller is not None and curriculum is not None:
            decision = controller.observe(ratios)
            student.set_homeostatic_offsets(decision.att_offsets, decision.ffn_offsets)
            curriculum.set_lr_multiplier(decision.lr_multiplier)

        if outcome_credit_enabled:
            pc_errors = student.get_predictive_coding_layer_errors()
            pc_progress = student.get_predictive_coding_layer_progress()
            pc_sources = student.get_predictive_coding_layer_sources()
            pc_valid_prediction = student.get_predictive_coding_valid_fraction()
            pc_stats_for_credit = student.get_predictive_coding_stats()
            pc_confidence_value = float(pc_stats_for_credit.get("confidence_mean", 0.0))
            pc_selected_error_value = float(pc_stats_for_credit.get("error_mean", 0.0))
            pc_applied_control_value = float(pc_stats_for_credit.get("applied_control_mean", 0.0))
            pc_applied_hidden_value = float(pc_stats_for_credit.get("applied_hidden_correction_rms_mean", 0.0))
            pc_confidence_value, pc_conf_finite = _safe_metric_float(pc_confidence_value)
            pc_selected_error_value, pc_err_finite = _safe_metric_float(pc_selected_error_value, default=1.0)
            pc_applied_control_value, pc_ctrl_finite = _safe_metric_float(pc_applied_control_value)
            pc_applied_hidden_value, pc_hcorr_finite = _safe_metric_float(pc_applied_hidden_value)
            if not (pc_conf_finite and pc_err_finite and pc_ctrl_finite and pc_hcorr_finite):
                metric_finite = 0.0
            (
                component_valence,
                pc_positive_gate_value,
                pc_negative_gate_value,
                symbol_valence_value,
                pc_progress_positive_value,
            ) = _pc_component_valence(
                pc_errors,
                layer_progress=pc_progress,
                layer_sources=pc_sources,
                good_error=pc_good_error,
                high_error=pc_high_error,
                low_error=pc_low_error,
                gain=pc_error_credit_gain,
                target_gate=target_gate_value,
                confidence=confidence_value,
                attractor=attractor_value,
                margin=margin_value,
                repeat_pressure=repeat_pressure_value,
                artifact_pressure=artifact_pressure_value,
                symbol_pressure=symbol_pressure_value,
                generic_pressure=generic_negative_pressure_value,
                target_logprob=target_logprob_value,
                pc_valid_prediction=pc_valid_prediction,
                pc_confidence=pc_confidence_value,
                pc_selected_error=pc_selected_error_value,
                pc_confidence_floor=pc_credit_confidence_floor,
                pc_progress_error_ceiling=pc_progress_error_ceiling,
                pc_negative_credit_enabled=pc_negative_credit_enabled,
                low_error_positive_enabled=pc_low_error_positive_enabled,
                low_error_positive_gain=pc_low_error_positive_gain,
                low_error_confidence_floor=pc_low_error_confidence_floor,
                token_alignment_enabled=pc_token_alignment_enabled,
                token_alignment_logprob_floor=pc_token_alignment_logprob_floor,
                source_credit_weights=pc_source_credit_weights,
                target_rank_proxy=target_rank_proxy_value,
                target_rank_bad_threshold=target_rank_bad_threshold,
                positive_requires_target_gate=pc_positive_requires_target_gate,
                confidence_positive_floor=pc_confidence_positive_floor,
                attractor_positive_ceiling=pc_attractor_positive_ceiling,
                margin_positive_floor=pc_margin_positive_floor,
                attractor_negative_threshold=pc_attractor_negative_threshold,
                repeat_negative_threshold=pc_repeat_negative_threshold,
                margin_negative_threshold=pc_margin_negative_threshold,
                negative_gain_multiplier=pc_negative_gain_multiplier,
                symbol_negative_gain=symbol_negative_gain,
                progress_credit_enabled=pc_progress_credit_enabled,
                progress_floor=pc_progress_floor,
                progress_strong=pc_progress_strong,
                progress_credit_gain=pc_progress_credit_gain,
                progress_max_error=pc_progress_max_error,
                progress_artifact_pressure_ceiling=pc_progress_artifact_pressure_ceiling,
                progress_generic_pressure_ceiling=pc_progress_generic_pressure_ceiling,
            )
            raw_component_valence = dict(component_valence)
            raw_component_stats = _component_valence_stats(raw_component_valence)
            raw_component_hit = student.get_component_eligibility_count(raw_component_valence)
            allow_positive_credit = (
                target_gate_value > 0.0
                and (decision is None or decision.status == "normal")
            )
            component_valence, pc_filter_reason, pc_kept_progress_positive_value = _gate_pc_component_valence_for_learning(
                component_valence,
                attempted=pc_settled_metrics["attempted"] > 0.0,
                used=pc_settled_metrics["used"] > 0.0,
                progress_positive=pc_progress_positive_value,
                enabled=pc_credit_requires_preflight_accept,
                probe_enabled=pc_probe_credit_enabled and not pc_probe_dormant,
                probe_credit_gain=pc_probe_credit_gain,
                probe_min_progress=pc_probe_min_progress,
                pchit=raw_component_hit,
                target_gate=target_gate_value,
                artifact_pressure=artifact_negative_pressure_value,
                generic_pressure=generic_negative_pressure_value,
                artifact_ceiling=pc_probe_artifact_ceiling,
                generic_ceiling=pc_probe_generic_ceiling,
                applied_control=pc_applied_control_value,
                min_applied_control=pc_min_applied_control,
            )
            if (
                pc_bootstrap_enabled
                and pc_settled_metrics.get("bootstrap_accepted", 0.0) > 0.0
                and component_valence
            ):
                rolling_accepts = sum(pc_bootstrap_accept_history) + 1
                rolling_ok = (
                    rolling_accepts >= pc_bootstrap_accept_required
                    or pc_bootstrap_accept_ema >= pc_bootstrap_accept_ema_floor
                )
                if not rolling_ok:
                    component_valence = {
                        comp_key: comp_val
                        for comp_key, comp_val in component_valence.items()
                        if comp_val < 0.0
                    }
                    pc_filter_reason = "bootstrap_wait"
                    pc_kept_progress_positive_value = 0.0
            if not allow_positive_credit and component_valence:
                component_valence = {
                    comp_key: comp_val
                    for comp_key, comp_val in component_valence.items()
                    if comp_val < 0.0
                }
                pc_filter_reason = "output_positive_gate"
                pc_kept_progress_positive_value = 0.0
            kept_component_stats = _component_valence_stats(component_valence)
            kept_component_hit = student.get_component_eligibility_count(component_valence)
            pc_valence_value = (
                sum(component_valence.values()) / max(1, len(component_valence))
                if component_valence else 0.0
            )
            valence_value = max(
                -1.0,
                min(
                    1.0,
                    outcome_task_weight * task_valence_value
                    + outcome_attractor_component_weight * attractor_valence_value
                    + outcome_pc_weight * pc_valence_value,
                ),
            )
            pc_credit_stats = student.apply_outcome_credit(
                valence_value,
                component_valence=component_valence,
                target_valence=target_credit_value,
                free_valence=free_valence_value,
                artifact_valence=-artifact_negative_pressure_value,
                generic_valence=-generic_negative_pressure_value,
                allow_positive=allow_positive_credit,
            )
        else:
            pc_positive_gate_value = 0.0
            pc_negative_gate_value = 0.0
            symbol_valence_value = 0.0
            pc_progress_positive_value = 0.0
            pc_kept_progress_positive_value = 0.0
            raw_component_stats = _component_valence_stats({})
            kept_component_stats = _component_valence_stats({})
            raw_component_hit = 0
            kept_component_hit = 0
            pc_filter_reason = "outcome_disabled"
            pc_credit_stats = {"component_delta_positive": 0.0, "component_delta_negative": 0.0}
            pc_applied_control_value = 0.0
            pc_applied_hidden_value = 0.0

        if controller is not None and curriculum is not None:
            if decision.skip_update:
                print(f"  ⏭️  Homeostasis skipped weight update: {decision.reason}")
                if save_diagnostic:
                    save_checkpoint(
                        student,
                        optimizer,
                        step,
                        epoch,
                        best_val_loss,
                        ckpt_dir,
                        "diagnostic",
                        checkpoint_policy=checkpoint_policy,
                    )
                del loss, kl, ce, firing_reg, firing_reg_low, firing_reg_high
                del output_reg, pc_adapter_loss, pc_adapter_weighted
                del repeat_pressure, artifact_pressure, symbol_pressure, grads
                del surprise, confidence, margin, attractor, task_valence, attractor_valence, pc_valence, valence
                del target_logprob, target_margin_metric, target_rank_proxy
                del top1_is_target, top1_is_artifact, top1_is_generic
                del artifact_negative_pressure, generic_negative_pressure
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

        warmstart_active = (
            pc_warmstart_enabled
            and pc_warmstart_adapter_only
            and (schedule_step - start_step) < pc_warmstart_steps
        )
        if warmstart_active:
            grads = _mask_grad_tree(grads, keep_prefix="pc_adapter.")

        if clip_grad_norm is not None:
            total_norm = mx.sqrt(
                sum(mx.sum(mx.square(g.astype(mx.float32))) for _, g in nn.utils.tree_flatten(grads))
            )
            mx.eval(total_norm)
            total_norm_value = total_norm.item()
            if not _is_finite_float(total_norm_value):
                fatal_training_error = True
                fatal_training_error_reason = f"nonfinite_grad_norm:{total_norm_value}"
                print(
                    f"  🛑 NaNGuard step={schedule_step + 1}: "
                    f"{fatal_training_error_reason}; optimizer update skipped"
                )
                student.eval_and_detach_state()
                del loss, kl, ce, firing_reg, firing_reg_low, firing_reg_high
                del output_reg, pc_adapter_loss, pc_adapter_weighted
                del repeat_pressure, artifact_pressure, symbol_pressure, grads
                del surprise, confidence, margin, attractor, task_valence, attractor_valence, pc_valence, valence
                del target_credit, target_gate, free_valence
                del target_logprob, target_margin_metric, target_rank_proxy
                del top1_is_target, top1_is_artifact, top1_is_generic
                del artifact_negative_pressure, generic_negative_pressure
                break
            scale = mx.minimum(1.0, clip_grad_norm / (total_norm + 1e-6))
            grads = utils.tree_map(lambda x: x * scale, grads)

        optimizer.update(student, grads)

        mx.eval(student.parameters(), optimizer.state)
        nonfinite_leaf = _first_nonfinite_leaf(
            student.parameters(),
            name_filter=lambda name: name == "head.weight" or name.startswith("pc_adapter."),
        )
        if nonfinite_leaf is not None:
            leaf_name, bad_count = nonfinite_leaf
            fatal_training_error = True
            fatal_training_error_reason = f"nonfinite_param:{leaf_name}:{bad_count}"
            print(
                f"  🛑 NaNGuard step={schedule_step + 1}: "
                f"{fatal_training_error_reason}; checkpoint save disabled"
            )
            student.eval_and_detach_state()
            del loss, kl, ce, firing_reg, firing_reg_low, firing_reg_high
            del output_reg, pc_adapter_loss, pc_adapter_weighted
            del repeat_pressure, artifact_pressure, symbol_pressure, grads
            del surprise, confidence, margin, attractor, task_valence, attractor_valence, pc_valence, valence
            del target_credit, target_gate, free_valence
            del target_logprob, target_margin_metric, target_rank_proxy
            del top1_is_target, top1_is_artifact, top1_is_generic
            del artifact_negative_pressure, generic_negative_pressure
            break

        avg_loss = loss_value
        avg_kl = kl_value
        avg_ce = ce_value
        avg_freg = firing_reg_value
        avg_freg_low = firing_reg_low_value
        avg_freg_high = firing_reg_high_value
        avg_output_reg = output_reg_value
        if pc_settled_metrics["attempted"] > 0.0 and pc_settled_metrics["used"] > 0.0:
            if pc_settled_metrics["settled_ce"] == 0.0:
                pc_settled_metrics["settled_ce"] = avg_ce
                pc_settled_metrics["delta_ce"] = avg_ce - pc_settled_metrics["base_ce"]
            if (
                pc_settled_auto_fallback
                and pc_settled_metrics["delta_ce"] > pc_settled_regression_threshold
            ):
                pc_settled_bad_count += 1
                if pc_settled_bad_count >= pc_settled_patience:
                    pc_settled_fallback_active = True
                    print(
                        "  ⚠️  PC settled fallback: settled CE regressed; "
                        "using base same-chunk training from now on"
                    )
            elif pc_settled_metrics["used"] > 0.0:
                pc_settled_bad_count = 0
        running_loss += avg_loss
        running_kl += avg_kl
        running_ce += avg_ce
        running_freg += avg_freg
        running_freg_low += avg_freg_low
        running_freg_high += avg_freg_high
        running_output_reg += avg_output_reg
        running_pc_adapter_loss += pc_adapter_loss_value
        running_pc_adapter_weighted += pc_adapter_weighted_value
        running_pc_adapter_weight += pc_adapter_loss_weight_ref[0]
        running_pc_adapter_learned_error += float(pc_adapter_stats_value.get("learned_error", 0.0))
        running_pc_adapter_raw_error += float(pc_adapter_stats_value.get("raw_error", 0.0))
        running_pc_adapter_improvement += float(pc_adapter_stats_value.get("improvement", 0.0))
        running_pc_adapter_valid += float(pc_adapter_stats_value.get("valid_fraction", 0.0))
        running_repeat_pressure += repeat_pressure_value
        running_artifact_pressure += artifact_pressure_value
        running_symbol_pressure += symbol_pressure_value
        running_surprise += surprise_value
        running_confidence += confidence_value
        running_margin += margin_value
        running_attractor += attractor_value
        running_task_valence += task_valence_value
        running_attractor_valence += attractor_valence_value
        running_pc_valence += pc_valence_value
        running_pc_positive_gate += pc_positive_gate_value
        running_pc_negative_gate += pc_negative_gate_value
        running_pc_progress_positive += pc_progress_positive_value
        running_pc_kept_progress_positive += pc_kept_progress_positive_value
        running_pc_raw_comp_count += raw_component_stats["count"]
        running_pc_raw_comp_pos_sum += raw_component_stats["positive_sum"]
        running_pc_raw_comp_neg_sum += raw_component_stats["negative_sum"]
        running_pc_kept_comp_count += kept_component_stats["count"]
        running_pc_kept_comp_pos_sum += kept_component_stats["positive_sum"]
        running_pc_kept_comp_neg_sum += kept_component_stats["negative_sum"]
        running_pc_pchit_raw += raw_component_hit
        running_pc_pchit_kept += kept_component_hit
        running_pc_probe_accept += 1.0 if pc_filter_reason == "probe_accept" else 0.0
        running_pc_causal_accept += 1.0 if pc_filter_reason == "causal_accept" else 0.0
        running_pc_credit_delta_pos += float(pc_credit_stats.get("component_delta_positive", 0.0))
        running_pc_credit_delta_neg += float(pc_credit_stats.get("component_delta_negative", 0.0))
        running_pc_filter_target_gate += 1.0 if pc_filter_reason == "target_gate" else 0.0
        running_pc_filter_not_applied += 1.0 if pc_filter_reason == "not_applied" else 0.0
        running_pc_applied_control += pc_applied_control_value
        running_pc_applied_hidden += pc_applied_hidden_value
        running_symbol_valence += symbol_valence_value
        running_valence += valence_value
        running_target_credit += target_credit_value
        running_target_gate += target_gate_value
        running_free_valence += free_valence_value
        running_target_logprob += target_logprob_value
        running_target_margin_metric += target_margin_metric_value
        running_target_rank_proxy += target_rank_proxy_value
        running_top1_is_target += top1_is_target_value
        running_top1_is_artifact += top1_is_artifact_value
        running_top1_is_generic += top1_is_generic_value
        running_artifact_negative_pressure += artifact_negative_pressure_value
        running_generic_negative_pressure += generic_negative_pressure_value
        running_pc_settled_attempted += pc_settled_metrics["attempted"]
        running_pc_settled_used += pc_settled_metrics["used"]
        running_pc_settled_fallback += pc_settled_metrics["fallback"]
        running_pc_settled_rejected += pc_settled_metrics["rejected"]
        running_pc_settled_base_ce += pc_settled_metrics["base_ce"]
        running_pc_settled_delta_ce += pc_settled_metrics["delta_ce"]
        running_pc_settled_target_logp_delta += pc_settled_metrics["target_delta_logprob"]
        running_pc_settled_target_margin_delta += pc_settled_metrics["target_delta_margin"]
        running_pc_settled_target_rank_delta += pc_settled_metrics["target_delta_rank"]
        running_pc_settled_artifact_pressure += pc_settled_metrics["artifact_pressure"]
        running_pc_settled_generic_pressure += pc_settled_metrics["generic_pressure"]
        running_pc_settled_spike_delta += pc_settled_metrics["spike_delta"]
        running_pc_settled_control_strength += pc_settled_metrics["control_strength"]
        running_pc_settled_verified += pc_settled_metrics["verified"]
        running_pc_settled_error += pc_settled_metrics["error"]
        running_pc_settled_valid += pc_settled_metrics["valid"]
        running_pc_bootstrap_attempted += pc_settled_metrics.get("bootstrap_attempted", 0.0)
        running_pc_bootstrap_accepted += pc_settled_metrics.get("bootstrap_accepted", 0.0)
        running_pc_bootstrap_applied += pc_settled_metrics.get("bootstrap_applied", 0.0)
        if pc_bootstrap_enabled:
            if (
                pc_applied_control_value >= pc_min_applied_control
                or pc_settled_metrics.get("bootstrap_applied", 0.0) >= pc_min_applied_control
                or pc_settled_metrics.get("bootstrap_accepted", 0.0) > 0.0
            ):
                pc_bootstrap_starvation = 0
            else:
                pc_bootstrap_starvation += 1
            if pc_settled_metrics.get("bootstrap_attempted", 0.0) > 0.0:
                accepted_flag = 1 if pc_settled_metrics.get("bootstrap_accepted", 0.0) > 0.0 else 0
                pc_bootstrap_accept_history.append(accepted_flag)
                if len(pc_bootstrap_accept_history) > pc_bootstrap_accept_window:
                    pc_bootstrap_accept_history.pop(0)
                pc_bootstrap_accept_ema = (
                    pc_bootstrap_accept_ema_decay * pc_bootstrap_accept_ema
                    + (1.0 - pc_bootstrap_accept_ema_decay) * float(accepted_flag)
                )
        running_metric_finite += metric_finite
        step += 1
        dt = time.time() - t0

        del loss, kl, ce, firing_reg, firing_reg_low, firing_reg_high
        del output_reg, pc_adapter_loss, pc_adapter_weighted
        del repeat_pressure, artifact_pressure, symbol_pressure, grads
        del surprise, confidence, margin, attractor, task_valence, attractor_valence, pc_valence, valence
        del target_credit, target_gate, free_valence
        del target_logprob, target_margin_metric, target_rank_proxy
        del top1_is_target, top1_is_artifact, top1_is_generic
        del artifact_negative_pressure, generic_negative_pressure
        del pc_settled_metrics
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
            roreg = running_output_reg / denom
            rpc_adapter_loss = running_pc_adapter_loss / denom
            rpc_adapter_weighted = running_pc_adapter_weighted / denom
            rpc_adapter_weight = running_pc_adapter_weight / denom
            rpc_adapter_learned_error = running_pc_adapter_learned_error / denom
            rpc_adapter_raw_error = running_pc_adapter_raw_error / denom
            rpc_adapter_improvement = running_pc_adapter_improvement / denom
            rpc_adapter_valid = running_pc_adapter_valid / denom
            rpress = running_repeat_pressure / denom
            apress = running_artifact_pressure / denom
            spress = running_symbol_pressure / denom
            rsurprise = running_surprise / denom
            rconfidence = running_confidence / denom
            rmargin = running_margin / denom
            rattractor = running_attractor / denom
            rtask_valence = running_task_valence / denom
            rattractor_valence = running_attractor_valence / denom
            rpc_valence = running_pc_valence / denom
            rpc_positive_gate = running_pc_positive_gate / denom
            rpc_negative_gate = running_pc_negative_gate / denom
            rpc_progress_positive = running_pc_progress_positive / denom
            rpc_kept_progress_positive = running_pc_kept_progress_positive / denom
            rpc_raw_comp_count = running_pc_raw_comp_count / denom
            rpc_kept_comp_count = running_pc_kept_comp_count / denom
            rpc_raw_comp_pos_sum = running_pc_raw_comp_pos_sum / denom
            rpc_raw_comp_neg_sum = running_pc_raw_comp_neg_sum / denom
            rpc_kept_comp_pos_sum = running_pc_kept_comp_pos_sum / denom
            rpc_kept_comp_neg_sum = running_pc_kept_comp_neg_sum / denom
            rpc_pchit_raw = running_pc_pchit_raw / denom
            rpc_pchit_kept = running_pc_pchit_kept / denom
            rpc_probe_accept = running_pc_probe_accept / denom
            rpc_causal_accept = running_pc_causal_accept / denom
            rpc_credit_delta_pos = running_pc_credit_delta_pos / denom
            rpc_credit_delta_neg = running_pc_credit_delta_neg / denom
            rpc_filter_target_gate = running_pc_filter_target_gate / denom
            rpc_filter_not_applied = running_pc_filter_not_applied / denom
            rpc_applied_control = running_pc_applied_control / denom
            rpc_applied_hidden = running_pc_applied_hidden / denom
            rsymbol_valence = running_symbol_valence / denom
            rvalence = running_valence / denom
            rtarget_credit = running_target_credit / denom
            rtarget_gate = running_target_gate / denom
            rfree_valence = running_free_valence / denom
            rtarget_logprob = running_target_logprob / denom
            rtarget_margin_metric = running_target_margin_metric / denom
            rtarget_rank_proxy = running_target_rank_proxy / denom
            rtop1_is_target = running_top1_is_target / denom
            rtop1_is_artifact = running_top1_is_artifact / denom
            rtop1_is_generic = running_top1_is_generic / denom
            rartifact_negative_pressure = running_artifact_negative_pressure / denom
            rgeneric_negative_pressure = running_generic_negative_pressure / denom
            pc_settle_attempt_denom = max(1.0, running_pc_settled_attempted)
            rpc_settled_used = running_pc_settled_used / pc_settle_attempt_denom
            rpc_settled_fallback = running_pc_settled_fallback / pc_settle_attempt_denom
            rpc_settled_rejected = running_pc_settled_rejected / pc_settle_attempt_denom
            rpc_settled_base_ce = running_pc_settled_base_ce / pc_settle_attempt_denom
            rpc_settled_delta_ce = running_pc_settled_delta_ce / pc_settle_attempt_denom
            rpc_settled_target_logp_delta = running_pc_settled_target_logp_delta / pc_settle_attempt_denom
            rpc_settled_target_margin_delta = running_pc_settled_target_margin_delta / pc_settle_attempt_denom
            rpc_settled_target_rank_delta = running_pc_settled_target_rank_delta / pc_settle_attempt_denom
            rpc_settled_artifact_pressure = running_pc_settled_artifact_pressure / pc_settle_attempt_denom
            rpc_settled_generic_pressure = running_pc_settled_generic_pressure / pc_settle_attempt_denom
            rpc_settled_spike_delta = running_pc_settled_spike_delta / pc_settle_attempt_denom
            rpc_settled_strength = running_pc_settled_control_strength / pc_settle_attempt_denom
            rpc_settled_verified = running_pc_settled_verified / pc_settle_attempt_denom
            rpc_settled_error = running_pc_settled_error / pc_settle_attempt_denom
            rpc_settled_valid = running_pc_settled_valid / pc_settle_attempt_denom
            rpc_bootstrap_attempt = running_pc_bootstrap_attempted / denom
            rpc_bootstrap_accept = (
                running_pc_bootstrap_accepted / max(1.0, running_pc_bootstrap_attempted)
            )
            rpc_bootstrap_applied = (
                running_pc_bootstrap_applied / max(1.0, running_pc_bootstrap_attempted)
            )
            if pc_hidden_sched_enabled and running_pc_settled_attempted > 0.0:
                if rpc_settled_delta_ce <= -0.0005 and rpc_settled_used >= 0.15:
                    pc_hidden_good_windows += 1
                    pc_hidden_bad_windows = 0
                elif rpc_settled_delta_ce > 0.0002 or rpc_settled_spike_delta > pc_settled_spike_delta_ceiling:
                    pc_hidden_bad_windows += 1
                    pc_hidden_good_windows = 0
                else:
                    pc_hidden_good_windows = 0
                    pc_hidden_bad_windows = 0
                if pc_hidden_good_windows >= pc_hidden_increase_after:
                    pc_hidden_gain = min(pc_hidden_max_gain, pc_hidden_gain + pc_hidden_gain_step)
                    pc_hidden_cap = min(pc_hidden_max_cap, pc_hidden_cap + pc_hidden_cap_step)
                    student.set_predictive_hidden_correction(enabled=True, gain=pc_hidden_gain, cap=pc_hidden_cap)
                    pc_hidden_good_windows = 0
                elif pc_hidden_bad_windows >= pc_hidden_reduce_after:
                    pc_hidden_cap = max(pc_hidden_min_cap, pc_hidden_cap * 0.5)
                    enabled = pc_hidden_cap > pc_hidden_min_cap + 1e-12
                    student.set_predictive_hidden_correction(enabled=enabled, gain=pc_hidden_gain, cap=pc_hidden_cap)
                    pc_hidden_bad_windows = 0
            if pc_probe_credit_enabled and running_pc_kept_comp_count <= 0.0 and not pc_probe_dormant:
                pc_probe_bad = (
                    running_pc_credit_delta_pos <= 0.0
                    and running_pc_probe_accept <= 0.0
                )
                if pc_probe_bad:
                    pc_probe_bad_windows += 1
                    if pc_probe_bad_windows >= pc_probe_disable_after_windows:
                        pc_probe_dormant = True
                        print("  ⚠️  PCProbeCredit dormant: no kept/applied component credit in recent windows")
                else:
                    pc_probe_bad_windows = 0
            elif pc_probe_credit_enabled and pc_probe_dormant:
                reenable_probe = (
                    running_pc_raw_comp_count > 0.0
                    and running_pc_pchit_raw > 0.0
                    and running_pc_progress_positive > 0.0
                    and running_pc_applied_control / denom >= pc_min_applied_control
                    and running_target_gate > 0.0
                    and running_artifact_negative_pressure / denom <= pc_probe_artifact_ceiling
                    and running_generic_negative_pressure / denom <= pc_probe_generic_ceiling
                )
                if reenable_probe:
                    pc_probe_dormant = False
                    pc_probe_bad_windows = 0
                    print("  ℹ️  PCProbeCredit re-enabled: causal progress evidence returned")
            pc_stats_for_hint_schedule = student.get_predictive_coding_stats()
            if pc_hint_enabled:
                hint_delta_window = float(pc_stats_for_hint_schedule.get("hint_delta_mean", 0.0))
                if hint_delta_window <= pc_hint_bad_delta_threshold and rpc_settled_delta_ce > 0.0015:
                    pc_hint_bad_windows += 1
                else:
                    pc_hint_bad_windows = 0
                if pc_hint_bad_windows >= pc_hint_disable_after_windows:
                    pc_hint_mix = 0.0
                    student.set_predictive_tcd_mix(0.0)
                    pc_hint_enabled = False
                    print("  ⚠️  PCHint disabled: hint audit/settled CE regressed")
            phase = curriculum.phase_for_step(schedule_step).name if curriculum else "legacy"
            lr_now = curriculum.lr_float(schedule_step) if curriculum else lr
            print(
                f"Step {step:5d}/{max_steps} (Ep {epoch:>3d}) | "
                f"Phase: {phase:<20} | Ctx: {current_ctx:>3d} | "
                f"Lr: {lr_now:.3e} | "
                f"Loss: {rl:.4f} [CE: {rce:.4f} | KL: {rkl:.4f} | "
                f"FReg: {rfreg:.4f}/{rfreg_low:.4f}/{rfreg_high:.4f} | "
                f"OReg: {roreg:.4f} | PCAdapt: {rpc_adapter_loss:.4f}*"
                f"{rpc_adapter_weight:.4f}={rpc_adapter_weighted:.4f} | "
                f"OPress R/A: {rpress:.3f}/{apress:.3f}] | "
                f"{dt:.2f}s/seq | ETA {eta_h:.1f}h"
            )
            if pc_adapter_loss_enabled or student.get_predictive_coding_adapter_stats().get("enabled", 0.0):
                print(
                    f"  🧠 PCAdapt | Loss: {rpc_adapter_loss:.4f} | "
                    f"H/S/I: {pc_adapter_stats_value.get('hidden_loss', 0.0):.3f}/"
                    f"{pc_adapter_stats_value.get('summary_loss', 0.0):.3f}/"
                    f"{pc_adapter_stats_value.get('improvement_loss', 0.0):.3f} | "
                    f"Err learned/raw: {rpc_adapter_learned_error:.3f}/"
                    f"{rpc_adapter_raw_error:.3f} | "
                    f"Improve: {rpc_adapter_improvement:+.3f} | "
                    f"Valid: {rpc_adapter_valid:.2f}"
                )
            print(
                f"  💳 SSE    | Val T/A/P/Σ: "
                f"{rtask_valence:+.3f}/{rattractor_valence:+.3f}/"
                f"{rpc_valence:+.3f}/{rvalence:+.3f} | Margin: {rmargin:+.3f} | "
                f"Conf/Surp: {rconfidence:.3f}/{rsurprise:.3f} | "
                f"Attractor: {rattractor:.3f} | Target+/Free-: "
                f"{rtarget_credit:.3f}/{rfree_valence:+.3f} | Gate: {rtarget_gate:.2f}"
            )
            print(
                f"  💳 PCGate | +/-: {rpc_positive_gate:.2f}/{rpc_negative_gate:.2f} | "
                f"RawProg+/Kept+: {rpc_progress_positive:.4f}/{rpc_kept_progress_positive:.4f} | "
                f"Sym/GenPress: {spress:.3f}/{rgeneric_negative_pressure:.3f}"
            )
            print(
                f"  🧪 PCLearn | RawCnt/KeptCnt: {rpc_raw_comp_count:.1f}/{rpc_kept_comp_count:.1f} | "
                f"Raw +/-: {rpc_raw_comp_pos_sum:.4f}/{rpc_raw_comp_neg_sum:.4f} | "
                f"Kept +/-: {rpc_kept_comp_pos_sum:.4f}/{rpc_kept_comp_neg_sum:.4f} | "
                f"Hit raw/kept: {rpc_pchit_raw:.0f}/{rpc_pchit_kept:.0f} | "
                f"Accept P/C: {rpc_probe_accept:.2f}/{rpc_causal_accept:.2f} | "
                f"PCΔwin +/-: {rpc_credit_delta_pos:.3f}/{rpc_credit_delta_neg:.3f} | "
                f"TargetGateBlock: {rpc_filter_target_gate:.2f} | "
                f"NotAppliedBlock: {rpc_filter_not_applied:.2f} | ProbeDormant: {int(pc_probe_dormant)}"
            )
            if pc_settled_enabled:
                print(
                    f"  🔁 PCSettle | Attempt/Use/Fb: "
                    f"{int(running_pc_settled_attempted)}/{rpc_settled_used:.2f}/"
                    f"{rpc_settled_fallback:.2f} | Reject: {rpc_settled_rejected:.2f} | "
                    f"BaseCE/ΔCE: {rpc_settled_base_ce:.4f}/{rpc_settled_delta_ce:+.4f} | "
                    f"ΔT LogP/M/R: {rpc_settled_target_logp_delta:+.4f}/"
                    f"{rpc_settled_target_margin_delta:+.4f}/{rpc_settled_target_rank_delta:+.4f} | "
                    f"Press A/G: {rpc_settled_artifact_pressure:.3f}/"
                    f"{rpc_settled_generic_pressure:.3f} | SpikeΔ: {rpc_settled_spike_delta:+.3f} | "
                    f"Ctrl/Ver: {rpc_settled_strength:.3f}/{rpc_settled_verified:.2f} | "
                    f"Err/Valid: {rpc_settled_error:.3f}/{rpc_settled_valid:.2f} | "
                    f"HCfg: {pc_hidden_gain:.3f}/{pc_hidden_cap:.3f} | AutoFb: {int(pc_settled_fallback_active)}"
                )
                if pc_bootstrap_enabled:
                    rolling_accepts = sum(pc_bootstrap_accept_history)
                    print(
                        f"  🧪 PCBoot | Attempt/Accept: {rpc_bootstrap_attempt:.2f}/"
                        f"{rpc_bootstrap_accept:.2f} | Applied: {rpc_bootstrap_applied:.4f} | "
                        f"Starve: {pc_bootstrap_starvation} | EMA: {pc_bootstrap_accept_ema:.3f} | "
                        f"Roll: {rolling_accepts}/{len(pc_bootstrap_accept_history)} | "
                        f"Strength: {pc_bootstrap_strength_ref[0]:.3f}"
                    )
            print(
                f"  🎯 Target | LogP/Margin/Rank: "
                f"{rtarget_logprob:+.3f}/{rtarget_margin_metric:+.3f}/"
                f"{rtarget_rank_proxy:.3f} | Top1 T/A/G: "
                f"{rtop1_is_target:.2f}/{rtop1_is_artifact:.2f}/{rtop1_is_generic:.2f} | "
                f"NegPress A/G: {rartifact_negative_pressure:.3f}/{rgeneric_negative_pressure:.3f}"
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
                    f"OffMean A/F: "
                    f"{local_stats['att_offset_mean']:.3f}/{local_stats['ffn_offset_mean']:.3f} | "
                    f"TraceMax A/F: "
                    f"{local_stats['att_trace_max']:.2%}/{local_stats['ffn_trace_max']:.2%}"
                )
                print(
                    f"  🧩 E/I    | InhTrace A/F: "
                    f"{local_stats['att_inhibition_trace_max']:.2%}/"
                    f"{local_stats['ffn_inhibition_trace_max']:.2%} | "
                    f"TraceMean A/F: "
                    f"{local_stats['att_trace_mean']:.2%}/"
                    f"{local_stats['ffn_trace_mean']:.2%} | "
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
            tcd_stats = student.get_tcd_stats()
            if tcd_stats.get("edges", 0.0) > 0.0 or config["model"].get("tcd_map", {}).get("enabled", False):
                print(
                    f"  🗺️  TCD    | Edges: {int(tcd_stats['edges'])} | "
                    f"Events: {int(tcd_stats['active_events'])} | "
                    f"Cand/Cap: {int(tcd_stats.get('candidate_events', 0.0))}/"
                    f"{int(tcd_stats.get('cap_hits', 0.0))} | "
                    f"ProfileMax: {tcd_stats['profile_rate_max']:.2%} | "
                    f"Mem≈{tcd_stats['memory_mb_est']:.1f}/"
                    f"{tcd_stats.get('tcd_store_mb', tcd_stats['memory_mb_est']):.1f}MB | "
                    f"Edge μ/max: {tcd_stats['edge_strength_mean']:.3f}/"
                    f"{tcd_stats['edge_strength_max']:.3f} | "
                    f"Assoc μ/max: {tcd_stats['association_drive_mean']:.3f}/"
                    f"{tcd_stats['association_drive_max']:.3f} | "
                    f"Fatigue/Inhib: {tcd_stats['fatigue_max']:.2%}/"
                    f"{tcd_stats['inhibition_max']:.2%} | "
                    f"Bias/Relief: {tcd_stats['threshold_bias_max']:.3f}/"
                    f"{tcd_stats['threshold_relief_max']:.3f} | "
                    f"Scale: {tcd_stats['residual_scale_min']:.2f}-"
                    f"{tcd_stats['residual_scale_max']:.2f}"
                )
                print(
                    f"  🗺️  Width  | Sel S/C/A/E: "
                    f"{int(tcd_stats.get('selected_specialist', 0.0))}/"
                    f"{int(tcd_stats.get('selected_cold', 0.0))}/"
                    f"{int(tcd_stats.get('selected_assoc', 0.0))}/"
                    f"{int(tcd_stats.get('selected_explore', 0.0))} | "
                    f"ColCover: {tcd_stats.get('column_coverage', 0.0):.2%} | "
                    f"ColUse μ/max: {tcd_stats.get('column_usage_mean', 0.0):.3f}/"
                    f"{tcd_stats.get('column_usage_max', 0.0):.3f} | "
                    f"Bon/Pen S/N/F: {tcd_stats.get('specialist_bonus_max', 0.0):.3f}/"
                    f"{tcd_stats.get('novelty_bonus_max', 0.0):.3f}/"
                    f"{tcd_stats.get('fatigue_penalty_max', 0.0):.3f}"
                )
                print(
                    f"  🗺️  Assem  | Count/Active: "
                    f"{int(tcd_stats.get('assembly_count', 0.0))}/"
                    f"{int(tcd_stats.get('active_assemblies', 0.0))} | "
                    f"Memberships: {int(tcd_stats.get('assembly_memberships', 0.0))} | "
                    f"PerComp: {int(tcd_stats.get('assembly_per_component_min', 0.0))}/"
                    f"{int(tcd_stats.get('assembly_per_component_max', 0.0))} | "
                    f"Drive μ/max: {tcd_stats.get('assembly_drive_mean', 0.0):.3f}/"
                    f"{tcd_stats.get('assembly_drive_max', 0.0):.3f} | "
                    f"OverlapMax: {tcd_stats.get('assembly_overlap_max', 0.0):.3f} | "
                    f"New/Match/Weak/Exp/Prune: "
                    f"{int(tcd_stats.get('assembly_created', 0.0))}/"
                    f"{int(tcd_stats.get('assembly_matched', 0.0))}/"
                    f"{int(tcd_stats.get('assembly_weak_new', 0.0))}/"
                    f"{int(tcd_stats.get('assembly_expired', 0.0))}/"
                    f"{int(tcd_stats.get('assembly_pruned', 0.0))}"
                )
                print(
                    f"  🗺️  Credit | Elig: {int(tcd_stats.get('eligibility_edges', 0.0))} | "
                    f"EMA/Val: {tcd_stats.get('outcome_credit_ema', 0.0):+.3f}/"
                    f"{tcd_stats.get('outcome_valence', 0.0):+.3f} | "
                    f"Comp: {int(tcd_stats.get('component_credit_edges', 0.0))} | "
                    f"+/-: {tcd_stats.get('outcome_credit_positive', 0.0):.3f}/"
                    f"{tcd_stats.get('outcome_credit_negative', 0.0):.3f} | "
                    f"Δ+/-: {tcd_stats.get('outcome_edge_delta_positive', 0.0):.3f}/"
                    f"{tcd_stats.get('outcome_edge_delta_negative', 0.0):.3f} | "
                    f"Target+/Free-: {tcd_stats.get('target_credit_positive', 0.0):.3f}/"
                    f"{tcd_stats.get('free_credit_negative', 0.0):.3f} | "
                    f"Artifact-/Generic-: {tcd_stats.get('artifact_credit_negative', 0.0):.3f}/"
                    f"{tcd_stats.get('generic_credit_negative', 0.0):.3f} | "
                    f"ΔT/ΔF: {tcd_stats.get('target_edge_delta_positive', 0.0):.3f}/"
                    f"{tcd_stats.get('free_edge_delta_negative', 0.0):.3f} | "
                    f"ΔA/ΔG: {tcd_stats.get('artifact_edge_delta_negative', 0.0):.3f}/"
                    f"{tcd_stats.get('generic_edge_delta_negative', 0.0):.3f} | "
                    f"PCΔ+/-: {tcd_stats.get('component_edge_delta_positive', 0.0):.3f}/"
                    f"{tcd_stats.get('component_edge_delta_negative', 0.0):.3f} | "
                    f"Bal/Gate: {tcd_stats.get('sse_credit_balance', 0.0):.2f}/"
                    f"{tcd_stats.get('target_credit_gate', 0.0):.0f} | "
                    f"Hint μ/max: {tcd_stats.get('prediction_hint_mean', 0.0):.3f}/"
                    f"{tcd_stats.get('prediction_hint_max', 0.0):.3f}"
                )
                print(
                    f"  🧪 Audit  | LearnΔ T/F/PC: "
                    f"{tcd_stats.get('target_edge_delta_positive', 0.0):.3f}/"
                    f"{tcd_stats.get('free_edge_delta_negative', 0.0):.3f}/"
                    f"{tcd_stats.get('component_edge_delta_positive', 0.0) - tcd_stats.get('component_edge_delta_negative', 0.0):+.3f} | "
                    f"GuardPress R/A/S: {rpress:.3f}/{apress:.3f}/{spress:.3f} | "
                    f"MetricFinite: {running_metric_finite / denom:.2f}"
                )
            pc_stats = student.get_predictive_coding_stats()
            if pc_stats.get("enabled", False) or config["model"].get("predictive_coding", {}).get("enabled", False):
                active = "on" if pc_stats.get("active_control", False) else "warm"
                if pc_stats.get("mode") in {"off", "observe"}:
                    active = str(pc_stats.get("mode"))
                print(
                    f"  🧭 PC     | Mode: {pc_stats.get('mode', 'off')}/{active} | "
                    f"Err μ/max: {pc_stats.get('error_mean', 0.0):.3f}/"
                    f"{pc_stats.get('error_max', 0.0):.3f} | "
                    f"Bias: {pc_stats.get('bias_min', 0.0):.3f}/"
                    f"{pc_stats.get('bias_max', 0.0):.3f} | "
                    f"BiasMean: {pc_stats.get('bias_mean', 0.0):.3f} | "
                    f"Scale: {pc_stats.get('scale_min', 1.0):.2f}-"
                    f"{pc_stats.get('scale_max', 1.0):.2f} | "
                    f"ScaleMean: {pc_stats.get('scale_mean', 1.0):.2f} | "
                    f"LoopGuard: {pc_stats.get('loop_guard_max', 0.0):.3f} | "
                    f"TokFb: {pc_stats.get('token_feedback_max', 0.0):.3f} | "
                    f"Conf μ/max: {pc_stats.get('confidence_mean', 0.0):.3f}/"
                    f"{pc_stats.get('confidence_max', 0.0):.3f} | "
                    f"CtrlGate μ/max: {pc_stats.get('control_gate_mean', 0.0):.3f}/"
                    f"{pc_stats.get('control_gate_max', 0.0):.3f} | "
                    f"CtrlStr/Ver: {pc_stats.get('control_strength_mean', 0.0):.3f}/"
                    f"{pc_stats.get('verified_control_fraction', 0.0):.2f} | "
                    f"AppliedCtrl/HC: {rpc_applied_control:.4f}/{rpc_applied_hidden:.4f} | "
                    f"GeneratedCtrl: {pc_stats.get('control_gate_mean', 0.0):.3f} | "
                    f"HCorr μ/max: {pc_stats.get('hidden_correction_rms_mean', 0.0):.4f}/"
                    f"{pc_stats.get('hidden_correction_rms_max', 0.0):.4f} | "
                    f"Src: {pc_stats.get('selected_source', 'n/a')} | "
                    f"SrcFrac T/D/M/LD/LM/H: {pc_stats.get('source_temporal_fraction', 0.0):.2f}/"
                    f"{pc_stats.get('source_causal_topdown_fraction', pc_stats.get('source_topdown_fraction', 0.0)):.2f}/"
                    f"{pc_stats.get('source_mixed_causal_fraction', pc_stats.get('source_mixed_fraction', 0.0)):.2f}/"
                    f"{pc_stats.get('source_learned_causal_topdown_fraction', 0.0):.2f}/"
                    f"{pc_stats.get('source_mixed_learned_causal_fraction', 0.0):.2f}/"
                    f"{pc_stats.get('source_hint_fraction', 0.0):.2f} | "
                    f"Err T/D/M/L/Raw/H: {pc_stats.get('temporal_error_mean', 0.0):.3f}/"
                    f"{pc_stats.get('causal_topdown_error_mean', pc_stats.get('topdown_error_mean', 0.0)):.3f}/"
                    f"{pc_stats.get('mixed_causal_error_mean', pc_stats.get('mixed_error_mean', 0.0)):.3f}/"
                    f"{pc_stats.get('learned_topdown_error_mean', 0.0):.3f}/"
                    f"{pc_stats.get('raw_causal_topdown_error_mean', 0.0):.3f}/"
                    f"{pc_stats.get('hint_error_mean', 0.0):.3f} | "
                    f"SameTD/LeakΔ: {pc_stats.get('samepass_topdown_error_mean', 0.0):.3f}/"
                    f"{pc_stats.get('samepass_leak_delta_mean', 0.0):+.3f} | "
                    f"HintΔ/IndΔ/Mix: {pc_stats.get('hint_delta_mean', 0.0):+.3f}/"
                    f"{pc_stats.get('hint_independent_delta_mean', 0.0):+.3f}/"
                    f"{pc_stats.get('tcd_prediction_mix', 0.0):.3f} | "
                    f"Prog μ/max: {pc_stats.get('relative_progress_mean', 0.0):.3f}/"
                    f"{pc_stats.get('relative_progress_max', 0.0):.3f} | "
                    f"ΔErr μ/max: {pc_stats.get('error_delta_mean', 0.0):+.3f}/"
                    f"{pc_stats.get('error_delta_max', 0.0):+.3f} | "
                    f"Valid/Cold: {pc_stats.get('valid_prediction_fraction', 0.0):.2f}/"
                    f"{pc_stats.get('cold_start_count', 0.0):.1f} | "
                    f"TmpSrc: {pc_stats.get('temporal_source', 'n/a')} | "
                    f"Samples: {int(pc_stats.get('sequence_samples', 1))}"
                )

            student._tracker.reset_metrics()
            running_loss = 0.0
            running_kl = 0.0
            running_ce = 0.0
            running_freg = 0.0
            running_freg_low = 0.0
            running_freg_high = 0.0
            running_output_reg = 0.0
            running_pc_adapter_loss = 0.0
            running_pc_adapter_weighted = 0.0
            running_pc_adapter_weight = 0.0
            running_pc_adapter_learned_error = 0.0
            running_pc_adapter_raw_error = 0.0
            running_pc_adapter_improvement = 0.0
            running_pc_adapter_valid = 0.0
            running_repeat_pressure = 0.0
            running_artifact_pressure = 0.0
            running_symbol_pressure = 0.0
            running_surprise = 0.0
            running_confidence = 0.0
            running_margin = 0.0
            running_attractor = 0.0
            running_task_valence = 0.0
            running_attractor_valence = 0.0
            running_pc_valence = 0.0
            running_pc_positive_gate = 0.0
            running_pc_negative_gate = 0.0
            running_pc_progress_positive = 0.0
            running_pc_kept_progress_positive = 0.0
            running_pc_raw_comp_count = 0.0
            running_pc_raw_comp_pos_sum = 0.0
            running_pc_raw_comp_neg_sum = 0.0
            running_pc_kept_comp_count = 0.0
            running_pc_kept_comp_pos_sum = 0.0
            running_pc_kept_comp_neg_sum = 0.0
            running_pc_pchit_raw = 0.0
            running_pc_pchit_kept = 0.0
            running_pc_probe_accept = 0.0
            running_pc_causal_accept = 0.0
            running_pc_credit_delta_pos = 0.0
            running_pc_credit_delta_neg = 0.0
            running_pc_filter_target_gate = 0.0
            running_pc_filter_not_applied = 0.0
            running_pc_applied_control = 0.0
            running_pc_applied_hidden = 0.0
            running_symbol_valence = 0.0
            running_valence = 0.0
            running_target_credit = 0.0
            running_target_gate = 0.0
            running_free_valence = 0.0
            running_target_logprob = 0.0
            running_target_margin_metric = 0.0
            running_target_rank_proxy = 0.0
            running_top1_is_target = 0.0
            running_top1_is_artifact = 0.0
            running_top1_is_generic = 0.0
            running_artifact_negative_pressure = 0.0
            running_generic_negative_pressure = 0.0
            running_pc_settled_attempted = 0.0
            running_pc_settled_used = 0.0
            running_pc_settled_fallback = 0.0
            running_pc_settled_rejected = 0.0
            running_pc_settled_base_ce = 0.0
            running_pc_settled_delta_ce = 0.0
            running_pc_settled_target_logp_delta = 0.0
            running_pc_settled_target_margin_delta = 0.0
            running_pc_settled_target_rank_delta = 0.0
            running_pc_settled_artifact_pressure = 0.0
            running_pc_settled_generic_pressure = 0.0
            running_pc_settled_spike_delta = 0.0
            running_pc_settled_control_strength = 0.0
            running_pc_settled_verified = 0.0
            running_pc_settled_error = 0.0
            running_pc_settled_valid = 0.0
            running_pc_bootstrap_attempted = 0.0
            running_pc_bootstrap_accepted = 0.0
            running_pc_bootstrap_applied = 0.0
            running_metric_finite = 0.0

        if save_latest and save_every and step % save_every == 0:
            save_checkpoint(
                student,
                optimizer,
                step,
                epoch,
                best_val_loss,
                ckpt_dir,
                "latest",
                checkpoint_policy=checkpoint_policy,
            )
            print(f"  💾 Checkpoint saved: step={step}")

        should_eval = (
            ((step - start_step) % eval_every == 0 and step > start_step)
            or step in force_eval_steps
        )
        if should_eval:
            eval_losses = {}
            pc_enabled = bool(config["model"].get("predictive_coding", {}).get("enabled", False))
            eval_reset_cfg = train_cfg.get("reset_predictive_coding_for_eval", None)
            eval_reset_pc = (not pc_enabled) if eval_reset_cfg is None else bool(eval_reset_cfg)
            for eval_name, eval_chunks in eval_sets.items():
                val_loss = evaluate(
                    student,
                    eval_chunks[:200],
                    reset_predictive_coding=eval_reset_pc,
                )
                eval_losses[eval_name] = val_loss
                ppl = math.exp(min(val_loss, 20.0))
                print(f"  → Val[{eval_name}] loss={val_loss:.4f}, PPL={ppl:.1f}")

            val_loss = next(iter(eval_losses.values()))
            if pc_enabled and pc_ablation_enabled and eval_sets:
                primary_name, primary_chunks = next(iter(eval_sets.items()))
                ablation_chunks = primary_chunks[:pc_ablation_max_chunks]
                observe_loss = evaluate_with_pc_mode(
                    student,
                    ablation_chunks,
                    mode="observe",
                    reset_predictive_coding=pc_ablation_reset_pc,
                )
                control_loss = evaluate_with_pc_mode(
                    student,
                    ablation_chunks,
                    mode="control",
                    reset_predictive_coding=pc_ablation_reset_pc,
                )
                pc_delta = control_loss - observe_loss
                if pc_delta <= -pc_ablation_improvement_threshold:
                    pc_ablation_better_count += 1
                if pc_delta > pc_ablation_regression_threshold:
                    pc_ablation_worse_count += 1
                print(
                    f"  → PC Ablation[{primary_name}] observe={observe_loss:.4f}, "
                    f"control={control_loss:.4f}, ΔCE={pc_delta:+.4f} | "
                    f"Better/Worse/Fallback: {pc_ablation_better_count}/"
                    f"{pc_ablation_worse_count}/{int(pc_fallback_active)}"
                )
                if pc_ablation_auto_observe and pc_delta > pc_ablation_regression_threshold:
                    pc_ablation_bad_count += 1
                    if pc_ablation_bad_count >= pc_ablation_patience:
                        student.set_predictive_coding_mode("observe")
                        pc_fallback_active = True
                        print(
                            "  ⚠️  PC fallback: control regressed eval; "
                            "switching training runtime to observe mode"
                        )
                else:
                    pc_ablation_bad_count = 0
            if pc_enabled and pc_settling_enabled and eval_sets:
                primary_name, primary_chunks = next(iter(eval_sets.items()))
                base_ce, settled_ce, settling_strength = evaluate_pc_settling_probe(
                    student,
                    primary_chunks[:pc_settling_max_chunks],
                )
                settling_delta = settled_ce - base_ce
                print(
                    f"  → PC Settling[{primary_name}] base={base_ce:.4f}, "
                    f"settled={settled_ce:.4f}, ΔCE={settling_delta:+.4f}, "
                    f"CtrlStr={settling_strength:.3f}"
                )
            if pc_enabled and thought_probe_enabled and eval_sets:
                primary_name, primary_chunks = next(iter(eval_sets.items()))
                thought = evaluate_thought_probe(
                    student,
                    primary_chunks[:thought_probe_max_chunks],
                    settle_passes=thought_probe_passes,
                    artifact_token_ids=artifact_token_ids,
                    generic_token_ids=generic_token_ids,
                    target_bad_margin_threshold=target_bad_margin_threshold,
                    target_rank_bad_threshold=target_rank_bad_threshold,
                )
                ce_parts = "/".join(f"{x:.4f}" for x in thought["ce"])
                logp_parts = "/".join(f"{x:+.3f}" for x in thought["target_logprob"])
                margin_parts = "/".join(f"{x:+.3f}" for x in thought["target_margin"])
                spike_parts = "/".join(f"{x:.2%}" for x in thought["spike_max"])
                applied_parts = "/".join(f"{x:.4f}" for x in thought["applied_control"])
                generated_parts = "/".join(f"{x:.3f}" for x in thought["generated_control"])
                learned_err_parts = "/".join(f"{x:.3f}" for x in thought["learned_error"])
                raw_err_parts = "/".join(f"{x:.3f}" for x in thought["raw_error"])
                print(
                    f"  → ThoughtProbe[{primary_name}] CE={ce_parts}, "
                    f"Δ1={thought['delta_first']:+.4f}, Δlast={thought['delta_last']:+.4f}, "
                    f"TLogP={logp_parts}, TMargin={margin_parts}, "
                    f"SpikeMax={spike_parts}, CtrlStr={thought['control_strength']:.3f}, "
                    f"AppliedCtrl={applied_parts}, GeneratedCtrl={generated_parts}, "
                    f"LearnedErr={learned_err_parts}, RawErr={raw_err_parts}"
                )

            if save_best and val_loss < best_val_loss:
                best_val_loss = val_loss
                save_checkpoint(
                    student,
                    optimizer,
                    step,
                    epoch,
                    best_val_loss,
                    ckpt_dir,
                    "best",
                    checkpoint_policy=checkpoint_policy,
                )
                print(f"  🏆 New best! Saved best checkpoint.")

    # ─── Final save ───
    final_tag = "interrupted" if _STOP_REQUESTED else "final"
    if fatal_training_error:
        save_final_latest = False
    if save_final_latest:
        save_checkpoint(
            student,
            optimizer,
            step,
            epoch,
            best_val_loss,
            ckpt_dir,
            "latest",
            checkpoint_policy=checkpoint_policy,
        )
    status_text = "🛑 STOPPED_BY_NAN_GUARD" if fatal_training_error else ("⏸️  PAUSED" if _STOP_REQUESTED else "✅ DONE")
    print(f"\n{status_text} at step {step}/{max_steps}")
    if save_final_latest:
        print(f"💾 Checkpoint saved: {ckpt_dir}/latest.npz")
    elif fatal_training_error:
        print(f"💾 Checkpoint NOT saved due to {fatal_training_error_reason}")
    else:
        print(f"💾 Final latest save disabled by checkpoint_policy")
    print(f"🏆 Best val loss: {best_val_loss:.4f}")
    print(f"\n{'▶️  Resume: re-run same command to continue.' if _STOP_REQUESTED else ''}")
    print("=" * 60)


def evaluate(
    model: ASTLModel,
    val_chunks: list[mx.array],
    *,
    reset_predictive_coding: bool = True,
) -> float:
    """Evaluate — no gradients needed, highly optimized Sequence-Mode."""
    total_loss = 0.0
    count = 0
    pc_state = None
    if not reset_predictive_coding:
        pc_state = model.get_predictive_coding_runtime_state()

    try:
        for chunk in val_chunks:
            input_ids = chunk[:-1]
            target_ids = chunk[1:]

            model.reset_state(reset_predictive_coding=reset_predictive_coding)
            logits = model(input_ids)
            loss = cross_entropy_loss(logits, target_ids)
            mx.eval(loss)

            total_loss += loss.item()
            count += 1

            # Detach states and clear memory cache to maintain 18.4GB peak RAM
            model.reset_state(reset_predictive_coding=reset_predictive_coding)
            del logits, loss
            gc.collect()
            if hasattr(mx, "clear_cache"):
                mx.clear_cache()
    finally:
        if pc_state is not None:
            model.load_predictive_coding_runtime_state(pc_state)

    return total_loss / max(count, 1)


def evaluate_with_pc_mode(
    model: ASTLModel,
    val_chunks: list[mx.array],
    *,
    mode: str,
    reset_predictive_coding: bool = True,
) -> float:
    """Evaluate under a temporary PC mode and restore runtime state afterward."""
    runtime_state = model.get_runtime_state(include_predictive_coding=True)
    try:
        model.set_predictive_coding_mode(mode)
        return evaluate(
            model,
            val_chunks,
            reset_predictive_coding=reset_predictive_coding,
        )
    finally:
        model.load_runtime_state(runtime_state, include_predictive_coding=True)


def evaluate_pc_settling_probe(
    model: ASTLModel,
    val_chunks: list[mx.array],
) -> tuple[float, float, float]:
    """Measure one audit-only PC settling pass without changing weights."""
    total_base = 0.0
    total_settled = 0.0
    total_strength = 0.0
    count = 0
    runtime_state = model.get_runtime_state(include_predictive_coding=True)
    warmup_steps = model.get_predictive_coding_warmup_steps()
    try:
        model.set_predictive_coding_mode("control", warmup_steps=0)
        for chunk in val_chunks:
            input_ids = chunk[:-1]
            target_ids = chunk[1:]

            model.reset_state(reset_predictive_coding=True)
            non_pc_initial = model.get_runtime_state(include_predictive_coding=False)
            model._tracker.reset_metrics()
            base_logits = model(input_ids)
            base_loss = cross_entropy_loss(base_logits, target_ids)
            mx.eval(base_loss)
            pc_stats = model.get_predictive_coding_stats()
            total_strength += float(pc_stats.get("control_strength_mean", 0.0))

            model.load_runtime_state(non_pc_initial, include_predictive_coding=False)
            model._tracker.reset_metrics()
            settled_logits = model(input_ids)
            settled_loss = cross_entropy_loss(settled_logits, target_ids)
            mx.eval(settled_loss)

            total_base += base_loss.item()
            total_settled += settled_loss.item()
            count += 1

            del base_logits, settled_logits, base_loss, settled_loss
            model.reset_state(reset_predictive_coding=True)
            gc.collect()
            if hasattr(mx, "clear_cache"):
                mx.clear_cache()
    finally:
        model.set_predictive_coding_mode(
            str(runtime_state.get("predictive_coding", {}).get("mode", "control")),
            warmup_steps=warmup_steps,
        )
        model.load_runtime_state(runtime_state, include_predictive_coding=True)

    denom = max(count, 1)
    return total_base / denom, total_settled / denom, total_strength / denom


def evaluate_thought_probe(
    model: ASTLModel,
    val_chunks: list[mx.array],
    *,
    settle_passes: int = 2,
    artifact_token_ids: tuple[int, ...] = (),
    generic_token_ids: tuple[int, ...] = (),
    target_bad_margin_threshold: float = -3.0,
    target_rank_bad_threshold: float = 0.20,
) -> dict[str, list[float] | float]:
    """Audit base -> settled PC passes without optimizer updates or recurrent-time drift."""
    settle_passes = max(1, int(settle_passes))
    total_passes = settle_passes + 1
    ce_totals = [0.0 for _ in range(total_passes)]
    logp_totals = [0.0 for _ in range(total_passes)]
    margin_totals = [0.0 for _ in range(total_passes)]
    rank_totals = [0.0 for _ in range(total_passes)]
    spike_totals = [0.0 for _ in range(total_passes)]
    applied_control_totals = [0.0 for _ in range(total_passes)]
    generated_control_totals = [0.0 for _ in range(total_passes)]
    applied_hidden_totals = [0.0 for _ in range(total_passes)]
    generated_hidden_totals = [0.0 for _ in range(total_passes)]
    learned_error_totals = [0.0 for _ in range(total_passes)]
    raw_error_totals = [0.0 for _ in range(total_passes)]
    strength_total = 0.0
    count = 0
    runtime_state = model.get_runtime_state(include_predictive_coding=True)
    warmup_steps = model.get_predictive_coding_warmup_steps()
    try:
        model.set_predictive_coding_mode("control", warmup_steps=0)
        for chunk in val_chunks:
            input_ids = chunk[:-1]
            target_ids = chunk[1:]

            model.reset_state(reset_predictive_coding=True)
            non_pc_initial = model.get_runtime_state(include_predictive_coding=False)
            for pass_idx in range(total_passes):
                if pass_idx > 0:
                    model.load_runtime_state(non_pc_initial, include_predictive_coding=False)
                model._tracker.reset_metrics()
                logits = model(input_ids)
                ce = cross_entropy_loss(logits, target_ids)
                evidence = target_evidence(
                    logits,
                    target_ids,
                    artifact_token_ids=artifact_token_ids,
                    generic_token_ids=generic_token_ids,
                    bad_margin_threshold=target_bad_margin_threshold,
                    bad_rank_threshold=target_rank_bad_threshold,
                )
                ratios = model._tracker.get_layer_active_ratios()
                stats = model.get_predictive_coding_stats()
                adapter_stats = model.get_predictive_coding_adapter_stats()
                mx.eval(
                    ce,
                    evidence.target_logprob,
                    evidence.target_margin,
                    evidence.target_rank_proxy,
                )
                ce_totals[pass_idx] += float(ce.item())
                logp_totals[pass_idx] += float(evidence.target_logprob.item())
                margin_totals[pass_idx] += float(evidence.target_margin.item())
                rank_totals[pass_idx] += float(evidence.target_rank_proxy.item())
                spike_totals[pass_idx] += _max_active_ratio_from_snapshot(ratios)
                applied_control_totals[pass_idx] += float(stats.get("applied_control_mean", 0.0))
                generated_control_totals[pass_idx] += float(stats.get("control_gate_mean", 0.0))
                applied_hidden_totals[pass_idx] += float(stats.get("applied_hidden_correction_rms_mean", 0.0))
                generated_hidden_totals[pass_idx] += float(stats.get("hidden_correction_rms_mean", 0.0))
                learned_error_totals[pass_idx] += float(adapter_stats.get("learned_error", 0.0))
                raw_error_totals[pass_idx] += float(adapter_stats.get("raw_error", 0.0))
                if pass_idx == 0:
                    strength_total += float(stats.get("control_strength_mean", 0.0))
                del logits, ce
            count += 1
            model.reset_state(reset_predictive_coding=True)
            gc.collect()
            if hasattr(mx, "clear_cache"):
                mx.clear_cache()
    finally:
        model.set_predictive_coding_mode(
            str(runtime_state.get("predictive_coding", {}).get("mode", "control")),
            warmup_steps=warmup_steps,
        )
        model.load_runtime_state(runtime_state, include_predictive_coding=True)

    denom = max(count, 1)
    ce_values = [x / denom for x in ce_totals]
    return {
        "ce": ce_values,
        "target_logprob": [x / denom for x in logp_totals],
        "target_margin": [x / denom for x in margin_totals],
        "target_rank": [x / denom for x in rank_totals],
        "spike_max": [x / denom for x in spike_totals],
        "applied_control": [x / denom for x in applied_control_totals],
        "generated_control": [x / denom for x in generated_control_totals],
        "applied_hidden": [x / denom for x in applied_hidden_totals],
        "generated_hidden": [x / denom for x in generated_hidden_totals],
        "learned_error": [x / denom for x in learned_error_totals],
        "raw_error": [x / denom for x in raw_error_totals],
        "delta_first": ce_values[1] - ce_values[0] if len(ce_values) > 1 else 0.0,
        "delta_last": ce_values[-1] - ce_values[0] if len(ce_values) > 1 else 0.0,
        "control_strength": strength_total / denom,
    }


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 3 or sys.argv[1] != "--config":
        print("Usage: python -m spike_llm.train.distill --config <path>")
        sys.exit(1)
    train(sys.argv[2])
