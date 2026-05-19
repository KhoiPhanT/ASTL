#!/usr/bin/env python3
"""Generate text với SpikeGPT RWKV_RNN trên CPU / MPS (Mac)."""

from __future__ import annotations

import argparse
import gc
import os
import sys
import time
import types
from pathlib import Path

import torch
import yaml

from _sandbox_paths import CONFIGS_DIR, LOGS_DIR, SANDBOX_ROOT, SPIKEGPT_ROOT, ensure_spikegpt_on_path
from mps_support import apply_model_run_device_patch, resolve_run_device


def load_config(path: Path) -> dict:
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_args(cfg: dict) -> types.SimpleNamespace:
    run_device = resolve_run_device(cfg.get("run_device", "cpu"))
    if run_device == "mps" and cfg.get("float_mode", "fp32") != "fp32":
        raise ValueError("MPS: dùng float_mode fp32 (theo khuyến nghị RWKV ChatRWKV #65)")

    weights = (SANDBOX_ROOT / cfg["weights_path"]).resolve()
    if not weights.exists():
        raise FileNotFoundError(f"Thiếu weights: {weights} — chạy download_weights.py")

    model_stem = str(weights.with_suffix(""))

    return types.SimpleNamespace(
        RUN_DEVICE=run_device,
        FLOAT_MODE=cfg.get("float_mode", "fp32"),
        MODEL_NAME=model_stem,
        n_layer=int(cfg["n_layer"]),
        n_embd=int(cfg["n_embd"]),
        ctx_len=int(cfg["ctx_len"]),
        vocab_size=int(cfg["vocab_size"]),
        head_qk=0,
        pre_ffn=0,
        grad_cp=0,
        my_pos_emb=0,
    )


def run_generation(cfg: dict, log_path: Path | None = None) -> str:
    os.environ["RWKV_JIT_ON"] = "1"
    os.environ["RWKV_RUN_DEVICE"] = cfg.get("run_device", "cpu")

    if not torch.cuda.is_available():
        torch.cuda.empty_cache = lambda: None  # noqa: E731

    ensure_spikegpt_on_path()
    import src.model_run as model_run

    apply_model_run_device_patch(model_run)
    model_run.RWKV_RESCALE_LAYER = int(cfg.get("rwkv_rescale_layer", 6))

    args = build_args(cfg)
    gen = cfg["generation"]
    tok_cfg = cfg["tokenizer"]

    print(f"\nLoading model ({args.n_layer} layers) from {args.MODEL_NAME}.pth ...")
    from src.model_run import RWKV_RNN

    model = RWKV_RNN(args)

    orig_cwd = os.getcwd()
    os.chdir(SPIKEGPT_ROOT)
    try:
        from src.utils import TOKENIZER

        tokenizer = TOKENIZER(tok_cfg["files"], UNKNOWN_CHAR=None)
    finally:
        os.chdir(orig_cwd)

    context = gen["context"]
    ctx = tokenizer.tokenizer.encode(context)
    src_len = len(ctx)
    src_ctx = ctx.copy()
    ctx_len = args.ctx_len
    length_per_trial = int(gen.get("length_per_trial", 40))
    temperature = float(gen.get("temperature", 1.0))
    top_p = float(gen.get("top_p", 0.7))
    top_p_newline = float(gen.get("top_p_newline", 0.9))

    lines: list[str] = []
    lines.append(
        f"config: {cfg.get('name', '?')} | n_layer={args.n_layer} | device={args.RUN_DEVICE}"
    )
    lines.append(f"prompt ({src_len} tokens): {context!r}")
    lines.append("--- output ---")

    print(f"Prompt tokens: {src_len} | generating {length_per_trial} tokens ...")
    t0 = time.perf_counter()

    init_state = None
    mem1 = None
    mem2 = None
    init_out = None

    for i in range(src_len):
        x = ctx[: i + 1]
        if i == src_len - 1:
            init_out, init_state, mem1, mem2 = model.forward(x, init_state, mem1, mem2)
        else:
            init_state, mem1, mem2 = model.forward(x, init_state, mem1, mem2, preprocess_only=True)

    preprocess_s = time.perf_counter() - t0
    out_last = src_len
    out = init_out.clone()
    state = init_state.clone()
    generated: list[int] = []

    for i in range(src_len, src_len + length_per_trial):
        x = ctx[: i + 1][-ctx_len:]
        if i == src_len:
            pass
        else:
            out, state, mem1, mem2 = model.forward(x, state, mem1, mem2)

        out[0] = -1e9  # suppress <|endoftext|> id 0 region hack from run.py
        ttt = int(
            tokenizer.sample_logits(
                out,
                x,
                ctx_len,
                temperature=temperature,
                top_p_usual=top_p,
                top_p_newline=top_p_newline,
            )
        )
        ctx.append(ttt)
        generated.append(ttt)

    total_s = time.perf_counter() - t0
    gen_s = total_s - preprocess_s

    text_out = context + tokenizer.tokenizer.decode(generated)
    lines.append(text_out)
    lines.append("---")
    lines.append(f"preprocess: {preprocess_s:.2f}s | generation: {gen_s:.2f}s | total: {total_s:.2f}s")

    result = "\n".join(lines)
    print(result)

    if log_path:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(result + "\n", encoding="utf-8")

    gc.collect()
    return text_out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="baseline_18l.yaml")
    parser.add_argument("--log", default=None, help="Tên file log trong logs/")
    parser.add_argument(
        "--tokens",
        type=int,
        default=None,
        help="Ghi đè generation.length_per_trial (vd. 150)",
    )
    parser.add_argument(
        "--device",
        choices=("cpu", "mps", "cuda"),
        default=None,
        help="Ghi đè run_device trong config (mps = Apple GPU)",
    )
    args = parser.parse_args()

    config_name = args.config.removeprefix("configs/")
    cfg_path = CONFIGS_DIR / config_name
    if not cfg_path.is_file():
        raise SystemExit(f"Không tìm thấy config: {cfg_path}")
    cfg = load_config(cfg_path)
    if args.tokens is not None:
        cfg.setdefault("generation", {})["length_per_trial"] = args.tokens
    if args.device is not None:
        cfg["run_device"] = args.device
    print(f"Config: {cfg_path}")
    log_name = args.log or f"{cfg.get('name', 'run')}.txt"
    log_path = LOGS_DIR / log_name

    try:
        run_generation(cfg, log_path=log_path)
    except Exception as e:
        print(f"✗ Lỗi: {e}", file=sys.stderr)
        raise

    print(f"\n✓ Log: {log_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
