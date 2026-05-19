#!/usr/bin/env python3
"""So sánh SpikeGPT RWKV_RNN PyTorch vs MLX (per-block hidden + logits)."""

from __future__ import annotations

import json
import os
import sys
import types
from pathlib import Path

import mlx.core as mx
import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
SANDBOX_ROOT = ROOT.parent
SPIKEGPT_ROOT = SANDBOX_ROOT / "SpikeGPT"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(SPIKEGPT_ROOT))

from spikegpt_mlx._paths import CONFIGS_DIR, LOGS_DIR, WEIGHTS_DIR  # noqa: E402
from spikegpt_mlx.model_rnn import SpikeGPT_RNN_MLX, SpikeGPTConfig  # noqa: E402


def load_cfg() -> dict:
    with (CONFIGS_DIR / "spikegpt_216m.yaml").open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def encode_prompt(prompt: str) -> list[int]:
    os.chdir(SPIKEGPT_ROOT)
    from src.utils import TOKENIZER

    tok = TOKENIZER(["20B_tokenizer.json", "20B_tokenizer.json"], UNKNOWN_CHAR=None)
    return tok.tokenizer.encode(prompt)


def torch_forward_with_hiddens(
    model,
    token_ids: list[int],
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Preprocess context rồi forward token cuối; thu hidden sau mỗi block."""
    state = None
    mem1 = None
    mem2 = None

    for step in range(len(token_ids)):
        ctx = token_ids[: step + 1]
        if step < len(token_ids) - 1:
            state, mem1, mem2 = model.forward(ctx, state, mem1, mem2, preprocess_only=True)

    ctx = token_ids
    w = model.w
    args = model.args
    tid = ctx[-1]
    x_t = w.emb.weight[tid]

    if state is None:
        state = torch.zeros(args.n_layer * 5, args.n_embd)
        mem1, mem2 = [], []
        for i in range(args.n_layer):
            from src.spikingjelly.clock_driven import neuron

            state[5 * i + 4] -= 1e30
            mem1.append(neuron.LIFNode())
            mem2.append(neuron.LIFNode())

    hiddens: list[np.ndarray] = []
    for i in range(args.n_layer):
        if i == 0:
            x_t = model.LN(x_t, w.blocks[i].ln0)
        ww = w.blocks[i].att
        att = model.SA(
            model.LN(x_t, w.blocks[i].ln1),
            state,
            i,
            ww.time_mix_k,
            ww.time_mix_v,
            ww.time_mix_r,
            ww.time_first,
            ww.time_decay,
            ww.key.weight,
            ww.value.weight,
            ww.receptance.weight,
            ww.output.weight,
            mem1,
        )
        x_t = x_t + att
        ww = w.blocks[i].ffn
        ffn = model.FF(
            model.LN(x_t, w.blocks[i].ln2),
            state,
            i,
            ww.time_mix_k,
            ww.time_mix_r,
            ww.key.weight,
            ww.value.weight,
            ww.receptance.weight,
            mem2,
        )
        x_t = x_t + ffn
        if (i + 1) % model_run_RWKV_RESCALE_LAYER() == 0:
            x_t = x_t / 2
        hiddens.append(x_t.detach().float().cpu().numpy())

    x_t = model.LN(x_t, w.ln_out)
    logits = (w.head.weight @ x_t).float().cpu().numpy()
    return logits, hiddens


def model_run_RWKV_RESCALE_LAYER() -> int:
    import src.model_run as model_run

    return model_run.RWKV_RESCALE_LAYER


def build_torch_model(cfg: dict, weights_path: Path):
    os.environ["RWKV_JIT_ON"] = "1"
    import src.model_run as model_run

    args = types.SimpleNamespace(
        RUN_DEVICE="cpu",
        FLOAT_MODE=cfg.get("float_mode", "fp32"),
        MODEL_NAME=str(weights_path.with_suffix("")),
        n_layer=int(cfg["n_layer"]),
        n_embd=int(cfg["n_embd"]),
        ctx_len=int(cfg["ctx_len"]),
        vocab_size=int(cfg["vocab_size"]),
        head_qk=0,
        pre_ffn=0,
        grad_cp=0,
        my_pos_emb=0,
    )
    if not torch.cuda.is_available():
        torch.cuda.empty_cache = lambda: None  # noqa: E731
    model_run.RWKV_RESCALE_LAYER = int(cfg.get("rwkv_rescale_layer", 6))
    return model_run.RWKV_RNN(args)


def compare_arrays(
    name: str,
    ref: np.ndarray,
    got: np.ndarray,
    atol: float,
    rtol: float,
) -> dict:
    diff = np.abs(ref.astype(np.float64) - got.astype(np.float64))
    max_diff = float(np.max(diff))
    ok = bool(np.allclose(ref, got, atol=atol, rtol=rtol))
    return {
        "name": name,
        "ok": ok,
        "max_abs_diff": max_diff,
        "shape_ref": list(ref.shape),
        "shape_got": list(got.shape),
    }


def main() -> int:
    cfg = load_cfg()
    eq = cfg.get("equivalence", {})
    atol = float(eq.get("atol", 1e-5))
    rtol = float(eq.get("rtol", 1e-5))
    prompt = eq.get("prompt", "")

    weights_pth = (SANDBOX_ROOT / cfg["weights_pth"]).resolve()
    weights_st = (SANDBOX_ROOT / cfg["weights_safetensors"]).resolve()

    if not weights_st.exists():
        print(f"Chưa có {weights_st} — chạy scripts/convert_weights.py trước")
        return 1

    token_ids = encode_prompt(prompt)
    print(f"Prompt tokens: {len(token_ids)}")

    torch_model = build_torch_model(cfg, weights_pth)
    logits_pt, hiddens_pt = torch_forward_with_hiddens(torch_model, token_ids)

    mlx_cfg = SpikeGPTConfig(
        n_layer=int(cfg["n_layer"]),
        n_embd=int(cfg["n_embd"]),
        ctx_len=int(cfg["ctx_len"]),
        vocab_size=int(cfg["vocab_size"]),
        rwkv_rescale_layer=int(cfg.get("rwkv_rescale_layer", 6)),
        float_mode=str(cfg.get("float_mode", "fp32")),
    )
    mlx_model = SpikeGPT_RNN_MLX.from_weights_file(weights_st, mlx_cfg, apply_refine=True)
    mlx_out = mlx_model.forward_context(token_ids, collect_hiddens=True)
    logits_mx = np.array(mlx_out.logits)
    hiddens_mx = [np.array(h) for h in mlx_out.hiddens]

    report: dict = {
        "prompt_tokens": len(token_ids),
        "atol": atol,
        "rtol": rtol,
        "layers": [],
        "logits": None,
        "passed": True,
    }

    if len(hiddens_pt) != len(hiddens_mx):
        report["passed"] = False
        report["error"] = f"hidden count mismatch {len(hiddens_pt)} vs {len(hiddens_mx)}"
    else:
        for i, (hp, hm) in enumerate(zip(hiddens_pt, hiddens_mx)):
            row = compare_arrays(f"block_{i}", hp, hm, atol, rtol)
            report["layers"].append(row)
            if not row["ok"]:
                report["passed"] = False

    row_logits = compare_arrays("logits", logits_pt, logits_mx, atol, rtol)
    report["logits"] = row_logits
    if not row_logits["ok"]:
        report["passed"] = False

    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    report_path = LOGS_DIR / "equiv_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(json.dumps(report, indent=2))
    print(f"\n{'✓ PASS' if report['passed'] else '✗ FAIL'} → {report_path}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
