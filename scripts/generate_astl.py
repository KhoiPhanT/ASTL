#!/usr/bin/env python3
"""Generate text from an ASTL checkpoint and print spike/TCD diagnostics."""

from __future__ import annotations

import argparse
import copy
import gzip
import json
import os
import pickle
from pathlib import Path

import mlx.core as mx
import numpy as np
from transformers import AutoTokenizer

from spike_llm.train.distill import create_student, load_config


DEFAULT_PROMPTS = [
    "The history of artificial intelligence",
    "In the early days of science",
    "The city was known for",
    "A neural network can learn",
    "The river flows through",
]


class GuardStats:
    def __init__(
        self,
        repeat_score: float = 0.0,
        artifact_score: float = 0.0,
        penalty_mean: float = 0.0,
        penalty_max: float = 0.0,
        entropy: float = 0.0,
        margin: float = 0.0,
    ) -> None:
        self.repeat_score = repeat_score
        self.artifact_score = artifact_score
        self.penalty_mean = penalty_mean
        self.penalty_max = penalty_max
        self.entropy = entropy
        self.margin = margin


class OutputAttractorGuard:
    """Inference-time action-selection filter for repeated artifacts."""

    def __init__(
        self,
        tokenizer,
        *,
        enabled: bool = True,
        min_tokens_before_guard: int = 8,
        recent_window: int = 48,
        ngram_size: int = 3,
        repeated_ngram_penalty: float = 1.40,
        repeated_token_penalty: float = 0.25,
        artifact_token_penalty: float = 1.80,
        artifact_sequence_penalty: float = 2.20,
        max_total_penalty: float = 3.00,
    ) -> None:
        self.enabled = enabled
        self.min_tokens_before_guard = min_tokens_before_guard
        self.recent_window = recent_window
        self.ngram_size = ngram_size
        self.repeated_ngram_penalty = repeated_ngram_penalty
        self.repeated_token_penalty = repeated_token_penalty
        self.artifact_token_penalty = artifact_token_penalty
        self.artifact_sequence_penalty = artifact_sequence_penalty
        self.max_total_penalty = max_total_penalty
        vocab_size = getattr(tokenizer, "vocab_size", len(tokenizer))
        self._token_text = [
            tokenizer.decode([i], clean_up_tokenization_spaces=False)
            for i in range(vocab_size)
        ]
        self.artifact_ids = np.array([
            i for i, text in enumerate(self._token_text)
            if text.strip() == "=" or "@" in text
        ], dtype=np.int64)
        self._last_stats = GuardStats()

    @classmethod
    def from_config(cls, tokenizer, cfg: dict | None, *, force_enabled: bool | None = None):
        cfg = cfg or {}
        enabled = bool(cfg.get("enabled", True)) if force_enabled is None else force_enabled
        return cls(
            tokenizer,
            enabled=enabled,
            min_tokens_before_guard=int(cfg.get("min_tokens_before_guard", 8)),
            recent_window=int(cfg.get("recent_window", 48)),
            ngram_size=int(cfg.get("ngram_size", 3)),
            repeated_ngram_penalty=float(cfg.get("repeated_ngram_penalty", 1.40)),
            repeated_token_penalty=float(cfg.get("repeated_token_penalty", 0.25)),
            artifact_token_penalty=float(cfg.get("artifact_token_penalty", 1.80)),
            artifact_sequence_penalty=float(cfg.get("artifact_sequence_penalty", 2.20)),
            max_total_penalty=float(cfg.get("max_total_penalty", 3.00)),
        )

    def apply(self, logits_np: np.ndarray, generated: list[int]) -> tuple[np.ndarray, GuardStats]:
        if not self.enabled or len(generated) < self.min_tokens_before_guard:
            stats = self._distribution_stats(logits_np, np.zeros_like(logits_np))
            self._last_stats = stats
            return logits_np, stats

        penalties = np.zeros_like(logits_np, dtype=np.float64)
        recent = generated[-self.recent_window:]
        counts = {}
        for token_id in recent:
            counts[token_id] = counts.get(token_id, 0) + 1
        for token_id, count in counts.items():
            if 0 <= token_id < penalties.size and count > 1:
                penalties[token_id] += self.repeated_token_penalty * min(4, count - 1)

        n = self.ngram_size
        if n > 1 and len(generated) >= n:
            last_prefix = tuple(generated[-(n - 1):])
            start = max(0, len(generated) - self.recent_window)
            for pos in range(start, len(generated) - n + 1):
                if tuple(generated[pos:pos + n - 1]) == last_prefix:
                    next_id = generated[pos + n - 1]
                    if 0 <= next_id < penalties.size:
                        penalties[next_id] += self.repeated_ngram_penalty

        valid_artifacts = self.artifact_ids[self.artifact_ids < penalties.size]
        if valid_artifacts.size:
            penalties[valid_artifacts] += self.artifact_token_penalty
        recent_text = "".join(self._token_text[t] for t in recent if 0 <= t < len(self._token_text))
        if "@-@" in recent_text or "= = =" in recent_text or "====" in recent_text:
            if valid_artifacts.size:
                penalties[valid_artifacts] += self.artifact_sequence_penalty

        penalties = np.minimum(penalties, self.max_total_penalty)
        guarded = logits_np.astype(np.float64, copy=True) - penalties
        stats = self._distribution_stats(guarded, penalties)
        stats.repeat_score = min(1.0, float(np.max(penalties) / max(self.max_total_penalty, 1e-6)))
        stats.artifact_score = (
            min(1.0, float(np.max(penalties[valid_artifacts])) / max(self.max_total_penalty, 1e-6))
            if valid_artifacts.size else 0.0
        )
        self._last_stats = stats
        return guarded, stats

    @staticmethod
    def _distribution_stats(logits_np: np.ndarray, penalties: np.ndarray) -> GuardStats:
        finite = np.isfinite(logits_np)
        entropy = 0.0
        margin = 0.0
        if np.any(finite):
            vals = logits_np[finite]
            stable = vals - np.max(vals)
            probs = np.exp(stable)
            probs = probs / max(np.sum(probs), 1e-12)
            entropy = float(-np.sum(probs * np.log(probs + 1e-12)))
            if vals.size >= 2:
                top2 = np.partition(vals, -2)[-2:]
                margin = float(top2[-1] - top2[-2])
        return GuardStats(
            penalty_mean=float(np.mean(penalties)) if penalties.size else 0.0,
            penalty_max=float(np.max(penalties)) if penalties.size else 0.0,
            entropy=entropy,
            margin=margin,
        )


def _as_float(value, default: float = 0.0) -> float:
    try:
        if hasattr(value, "item"):
            return float(value.item())
        return float(value)
    except Exception:
        return default


def _load_checkpoint_weights(model, checkpoint_dir: str, tag: str) -> None:
    weights_path = os.path.join(checkpoint_dir, f"{tag}.npz")
    if not os.path.exists(weights_path):
        raise FileNotFoundError(f"Checkpoint weights not found: {weights_path}")

    loaded = mx.load(weights_path)
    target_dtype = model.head.weight.dtype
    loaded_weights = [(key, mx.array(value.astype(target_dtype))) for key, value in loaded.items()]
    mx.eval(*[value for _, value in loaded_weights])
    model.load_weights(loaded_weights)
    model.set_dtype(target_dtype)
    mx.eval(model.parameters())


def _load_tcd_state(model, checkpoint_dir: str, tag: str) -> bool:
    tcd_path = os.path.join(checkpoint_dir, f"{tag}_tcd.pkl.gz")
    if not os.path.exists(tcd_path):
        print(f"⚠️  TCD state missing: {tcd_path}")
        return False

    with gzip.open(tcd_path, "rb") as f:
        state = pickle.load(f)
    restored = model.load_tcd_state(state)
    if restored:
        stats = model.get_tcd_stats()
        print(
            "TCD restored: "
            f"edges={int(stats.get('edges', 0))}, "
            f"assemblies={int(stats.get('assembly_count', 0))}"
        )
    else:
        print("⚠️  TCD state incompatible; generation will rebuild/continue without it")
    return restored


def disable_tcd_in_config(config: dict) -> dict:
    """Return a runtime config with the TCD graph fully disabled."""
    runtime_config = copy.deepcopy(config)
    model_cfg = runtime_config.setdefault("model", {})
    tcd_cfg = dict(model_cfg.get("tcd_map", {}) or {})
    tcd_cfg["enabled"] = False
    model_cfg["tcd_map"] = tcd_cfg
    return runtime_config


def _top_k_top_p_filter(logits: np.ndarray, top_k: int = 0, top_p: float = 1.0) -> np.ndarray:
    filtered = logits.astype(np.float64, copy=True)

    if top_k > 0 and top_k < filtered.size:
        cutoff = np.partition(filtered, -top_k)[-top_k]
        filtered[filtered < cutoff] = -np.inf

    if top_p < 1.0:
        order = np.argsort(filtered)[::-1]
        sorted_logits = filtered[order]
        finite = np.isfinite(sorted_logits)
        if np.any(finite):
            stable = sorted_logits[finite] - np.max(sorted_logits[finite])
            probs = np.exp(stable)
            probs = probs / np.sum(probs)
            cumulative = np.cumsum(probs)
            remove_finite = cumulative > top_p
            if remove_finite.size:
                remove_finite[0] = False
            remove_sorted = np.ones_like(sorted_logits, dtype=bool)
            remove_sorted[np.where(finite)[0]] = remove_finite
            filtered[order[remove_sorted]] = -np.inf

    return filtered


def sample_token(
    logits,
    *,
    temperature: float,
    top_k: int,
    top_p: float,
    greedy: bool,
    rng: np.random.Generator,
) -> int:
    token, _ = sample_token_with_stats(
        logits,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        greedy=greedy,
        rng=rng,
    )
    return token


def sample_token_with_stats(
    logits,
    *,
    temperature: float,
    top_k: int,
    top_p: float,
    greedy: bool,
    rng: np.random.Generator,
    generated: list[int] | None = None,
    guard: OutputAttractorGuard | None = None,
) -> tuple[int, GuardStats]:
    logits_np = np.asarray(logits.astype(mx.float32))
    if guard is not None and generated is not None:
        logits_np, guard_stats = guard.apply(logits_np, generated)
    else:
        guard_stats = GuardStats()
    if greedy or temperature <= 0:
        return int(np.argmax(logits_np)), guard_stats

    scaled = logits_np / max(temperature, 1e-6)
    filtered = _top_k_top_p_filter(scaled, top_k=top_k, top_p=top_p)
    finite = np.isfinite(filtered)
    if not np.any(finite):
        return int(np.argmax(logits_np)), guard_stats

    stable = filtered[finite] - np.max(filtered[finite])
    probs = np.exp(stable)
    probs = probs / np.sum(probs)
    choices = np.flatnonzero(finite)
    return int(rng.choice(choices, p=probs)), guard_stats


def summarize_model_stats(model) -> str:
    tracker = model._tracker
    global_rate = tracker.get_active_ratio()
    avg_global_rate = tracker.get_avg_sparsity()
    avg_global_rate = 1.0 - avg_global_rate
    local = model.get_local_inhibition_stats()
    tcd = model.get_tcd_stats()
    pc = model.get_predictive_coding_stats()
    tcd_graph = getattr(getattr(model, "_tracker", None), "tcd_graph", None)
    tcd_enabled = bool(getattr(tcd_graph, "enabled", False))
    tcd_status = "disabled" if not tcd_enabled else (
        f"edges={int(tcd.get('edges', 0))} "
        f"assemblies={int(tcd.get('assembly_count', 0))} "
        f"scale={_as_float(tcd.get('residual_scale_min'), 1.0):.2f}-"
        f"{_as_float(tcd.get('residual_scale_max'), 1.0):.2f}"
    )
    return (
        f"Spikes active={global_rate * 100:.2f}% "
        f"avg_active={avg_global_rate * 100:.2f}% | "
        f"Local trace A/F={local['att_trace_max'] * 100:.2f}%/"
        f"{local['ffn_trace_max'] * 100:.2f}% | "
        f"TCD {tcd_status} | "
        f"PC {pc.get('mode', 'off')} err={_as_float(pc.get('error_mean'), 0.0):.3f}/"
        f"{_as_float(pc.get('error_max'), 0.0):.3f} "
        f"scale={_as_float(pc.get('scale_min'), 1.0):.2f}-"
        f"{_as_float(pc.get('scale_max'), 1.0):.2f} "
        f"prog={_as_float(pc.get('relative_progress_mean'), 0.0):.3f}/"
        f"{_as_float(pc.get('relative_progress_max'), 0.0):.3f} "
        f"loop={_as_float(pc.get('loop_guard_max'), 0.0):.3f} "
        f"tokfb={_as_float(pc.get('token_feedback_max'), 0.0):.3f}"
    )


def _pc_error_stats(model) -> tuple[float, float]:
    pc = model.get_predictive_coding_stats()
    return (
        _as_float(pc.get("error_mean"), 0.0),
        _as_float(pc.get("error_max"), 0.0),
    )


def _pc_settle_token(model, token_id: int, steps: int) -> tuple[float, float, int]:
    """Run speculative PC-only settle passes without advancing recurrent state."""
    if steps <= 0:
        return 0.0, 0.0, 0
    before_mean, _ = _pc_error_stats(model)
    token = mx.array(token_id, dtype=mx.int32)
    completed = 0
    for _ in range(steps):
        snapshot = model.get_runtime_state(include_predictive_coding=False)
        logits = model.forward_token(token)
        mx.eval(logits)
        model.load_runtime_state(snapshot, include_predictive_coding=False)
        model.eval_and_detach_state()
        completed += 1
    after_mean, _ = _pc_error_stats(model)
    return before_mean, after_mean, completed


def generate_one(
    model,
    tokenizer,
    prompt: str,
    *,
    max_new_tokens: int,
    temperature: float,
    top_k: int,
    top_p: float,
    greedy: bool,
    rng: np.random.Generator,
    guard: OutputAttractorGuard | None = None,
    debug_logits: bool = False,
    online_credit: bool = False,
    online_credit_gain: float = 0.05,
    update_tcd: bool = True,
    pc_infer_steps: int = 0,
) -> tuple[str, str]:
    ids = tokenizer.encode(prompt)
    if not ids:
        raise ValueError("Prompt tokenized to an empty sequence")

    model.reset_state()
    logits = None
    settle_before = 0.0
    settle_after = 0.0
    settle_count = 0
    for token_id in ids:
        logits = model.forward_token(mx.array(token_id, dtype=mx.int32))
        mx.eval(logits)
        b, a, n = _pc_settle_token(model, token_id, pc_infer_steps)
        if n:
            settle_before += b
            settle_after += a
            settle_count += n
        if update_tcd:
            _commit_tcd_step(model)
        model.eval_and_detach_state()

    generated = list(ids)
    assert logits is not None
    eos_id = tokenizer.eos_token_id
    last_guard_stats = GuardStats()
    for step_idx in range(max_new_tokens):
        next_id, guard_stats = sample_token_with_stats(
            logits,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            greedy=greedy,
            rng=rng,
            generated=generated,
            guard=guard,
        )
        last_guard_stats = guard_stats
        if debug_logits and step_idx < 3:
            logits_np = np.asarray(logits.astype(mx.float32))
            top = np.argsort(logits_np)[-5:][::-1]
            decoded = [
                (int(i), tokenizer.decode([int(i)], clean_up_tokenization_spaces=False), float(logits_np[i]))
                for i in top
            ]
            print(f"  debug step {step_idx}: top5={decoded}")
        generated.append(next_id)
        model.observe_predictive_token_feedback(
            repeat_score=guard_stats.repeat_score,
            artifact_score=guard_stats.artifact_score,
            entropy=guard_stats.entropy,
            margin=guard_stats.margin,
        )
        if online_credit:
            guard_pressure = max(float(guard_stats.repeat_score), float(guard_stats.artifact_score))
            if guard_pressure > 0.0:
                model.apply_outcome_credit(-min(1.0, online_credit_gain * guard_pressure))
        if eos_id is not None and next_id == eos_id:
            break
        logits = model.forward_token(mx.array(next_id, dtype=mx.int32))
        mx.eval(logits)
        b, a, n = _pc_settle_token(model, next_id, pc_infer_steps)
        if n:
            settle_before += b
            settle_after += a
            settle_count += n
        if update_tcd:
            _commit_tcd_step(model)
        model.eval_and_detach_state()

    settle_summary = ""
    if settle_count > 0:
        settle_summary = (
            f" | PC settle steps={pc_infer_steps} "
            f"err μ {settle_before / settle_count:.3f}->"
            f"{settle_after / settle_count:.3f}"
        )
    guard_summary = ""
    if guard is not None and guard.enabled:
        guard_summary = (
            f" | Guard repeat/artifact={last_guard_stats.repeat_score:.2f}/"
            f"{last_guard_stats.artifact_score:.2f} penalty={last_guard_stats.penalty_mean:.3f}/"
            f"{last_guard_stats.penalty_max:.3f} entropy={last_guard_stats.entropy:.2f} "
            f"margin={last_guard_stats.margin:.2f}"
        )
    return tokenizer.decode(generated), summarize_model_stats(model) + settle_summary + guard_summary


def _commit_tcd_step(model) -> None:
    tensors, keys = model._tracker.commit_current_step()
    if not tensors:
        return
    mx.eval(*tensors)
    model._tracker.append_evaluated_stats(tensors, keys)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/train/distill_bio_wikitext103_tcd_fresh.yaml")
    parser.add_argument("--checkpoint-dir", default=None)
    parser.add_argument("--tag", default="best")
    parser.add_argument("--prompt", action="append", default=[])
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--greedy", action="store_true")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--no-tcd", action="store_true")
    parser.add_argument(
        "--no-tcd-update",
        action="store_true",
        help="Use restored TCD controls/hints without mutating the CPU graph during generation.",
    )
    parser.add_argument("--pc-mode", choices=["off", "observe", "control"], default=None)
    parser.add_argument("--pc-warmup-steps", type=int, default=None)
    parser.add_argument("--pc-infer-steps", type=int, default=0)
    parser.add_argument("--output-guard", action="store_true")
    parser.add_argument("--no-output-guard", action="store_true")
    parser.add_argument("--guard-window", type=int, default=None)
    parser.add_argument("--online-credit", action="store_true")
    parser.add_argument("--online-credit-gain", type=float, default=0.05)
    parser.add_argument("--debug-logits", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    if args.no_tcd:
        config = disable_tcd_in_config(config)
    checkpoint_dir = args.checkpoint_dir or config["train"]["checkpoint_dir"]
    prompts = args.prompt or DEFAULT_PROMPTS

    print("=" * 60)
    print("ASTL Generation Smoke Test")
    print("=" * 60)
    print(f"Config: {args.config}")
    print(f"Checkpoint: {checkpoint_dir}/{args.tag}.npz")
    print(
        "Decoding: "
        f"max_new={args.max_new_tokens}, temp={args.temperature}, "
        f"top_k={args.top_k}, top_p={args.top_p}, greedy={args.greedy}"
    )

    tokenizer_name = config.get("data", {}).get("tokenizer", "gpt2")
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    model = create_student(config)
    pc_mode = args.pc_mode or config.get("model", {}).get("predictive_coding", {}).get("mode", "off")
    pc_warmup = args.pc_warmup_steps
    if pc_mode == "control" and pc_warmup is None:
        pc_warmup = 0
    model.set_predictive_coding_mode(pc_mode, warmup_steps=pc_warmup)
    _load_checkpoint_weights(model, checkpoint_dir, args.tag)
    guard_cfg = config.get("model", {}).get("output_guard", {})
    force_guard = True if args.output_guard else False if args.no_output_guard else None
    if force_guard is None and pc_mode == "off":
        force_guard = False
    if args.guard_window is not None:
        guard_cfg = dict(guard_cfg)
        guard_cfg["recent_window"] = args.guard_window
    guard = OutputAttractorGuard.from_config(tokenizer, guard_cfg, force_enabled=force_guard)

    meta_path = Path(checkpoint_dir) / f"{args.tag}_meta.json"
    if meta_path.exists():
        with meta_path.open() as f:
            print(f"Meta: {json.load(f)}")

    if not args.no_tcd:
        _load_tcd_state(model, checkpoint_dir, args.tag)
    else:
        print("TCD disabled by --no-tcd: no sidecar load, no graph update, no TCD hints")

    rng = np.random.default_rng(args.seed)
    effective_update_tcd = False if args.no_tcd else not args.no_tcd_update
    for idx, prompt in enumerate(prompts, start=1):
        print("\n" + "-" * 60)
        print(f"Prompt {idx}: {prompt!r}")
        text, stats = generate_one(
            model,
            tokenizer,
            prompt,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            greedy=args.greedy,
            rng=rng,
            guard=guard,
            debug_logits=args.debug_logits,
            online_credit=bool(args.online_credit or config.get("generation_online_credit", False)),
            online_credit_gain=args.online_credit_gain,
            update_tcd=effective_update_tcd,
            pc_infer_steps=max(0, args.pc_infer_steps),
        )
        print(text)
        print(f"\nDiagnostics: {stats}")


if __name__ == "__main__":
    main()
