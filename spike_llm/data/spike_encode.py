from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from tqdm import tqdm
from transformers import AutoTokenizer, GPT2Model

from spike_llm.data.schema import ENCODED_SCHEMA_VERSION
from spike_llm.paths import ENCODED, ROOT, TOKENIZED


@dataclass
class _EncodedDoc:
    spikes: np.ndarray
    token_ids: np.ndarray
    activations: np.ndarray
    doc_id: str
    source: str
    split: str
    label: int
    timesteps: int


def _load_config(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def _device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _extract_label(row: dict[str, Any]) -> int:
    meta = row.get("meta") or {}
    if "label" in meta and meta["label"] is not None:
        return int(meta["label"])
    if "label" in row and row["label"] is not None:
        return int(row["label"])
    return -1


def _batch_activations(model: GPT2Model, token_ids_batch: list[list[int]], device: torch.device) -> list[np.ndarray]:
    max_len = max(len(ids) for ids in token_ids_batch)
    padded = [[0] * (max_len - len(ids)) + ids for ids in token_ids_batch]
    tensor = torch.tensor(padded, dtype=torch.long, device=device)
    with torch.no_grad():
        emb = model.wte(tensor).cpu().numpy()
    results: list[np.ndarray] = []
    for i, ids in enumerate(token_ids_batch):
        seq_emb = emb[i, -len(ids) :]
        norms = np.linalg.norm(seq_emb, axis=-1)
        if norms.max() > norms.min():
            norms = (norms - norms.min()) / (norms.max() - norms.min())
        else:
            norms = np.full(len(ids), 0.5, dtype=np.float32)
        results.append(norms.astype(np.float32))
    return results


def rate_encode(activations: np.ndarray, timesteps: int, rng: np.random.Generator) -> np.ndarray:
    """Rate coding offline (Plan 1B). Plan 2+ có thể dùng snntorch.spikegen.rate thay thế khi encode lại."""
    length = len(activations)
    spikes = np.zeros((timesteps, length), dtype=np.uint8)
    for j, rate in enumerate(activations):
        rate = float(np.clip(rate, 0.0, 1.0))
        n_spikes = min(max(int(round(rate * timesteps)), 0), timesteps)
        if n_spikes == 0:
            continue
        times = rng.choice(timesteps, size=n_spikes, replace=False)
        spikes[times, j] = 1
    return spikes


def _rows_to_encoded(
    rows: list[dict[str, Any]],
    *,
    model: GPT2Model | None,
    device: torch.device,
    vocab_size: int,
    timesteps: int,
    use_embeddings: bool,
    rng: np.random.Generator,
) -> list[_EncodedDoc]:
    if use_embeddings and model is not None:
        acts_list = _batch_activations(model, [r["token_ids"] for r in rows], device)
    else:
        acts_list = [
            (np.array(r["token_ids"], dtype=np.float32) + 1.0) / float(vocab_size + 1) for r in rows
        ]

    docs: list[_EncodedDoc] = []
    for row, acts in zip(rows, acts_list):
        spikes = rate_encode(acts, timesteps, rng)
        docs.append(
            _EncodedDoc(
                spikes=spikes,
                token_ids=np.array(row["token_ids"], dtype=np.int32),
                activations=acts,
                doc_id=str(row.get("id", "")),
                source=str(row.get("source", "")),
                split=str(row.get("split") or ""),
                label=_extract_label(row),
                timesteps=timesteps,
            )
        )
    return docs


def _pack_shard(docs: list[_EncodedDoc], encoding: str) -> dict[str, Any]:
    n = len(docs)
    t = docs[0].timesteps
    l_max = max(d.spikes.shape[1] for d in docs)
    spikes = np.zeros((n, t, l_max), dtype=np.uint8)
    token_ids = np.zeros((n, l_max), dtype=np.int32)
    activations = np.zeros((n, l_max), dtype=np.float32)
    seq_lengths = np.zeros(n, dtype=np.int32)
    labels = np.full(n, -1, dtype=np.int32)
    doc_ids = np.empty(n, dtype=object)

    for i, d in enumerate(docs):
        seq_len = d.spikes.shape[1]
        spikes[i, :, :seq_len] = d.spikes
        token_ids[i, :seq_len] = d.token_ids
        activations[i, :seq_len] = d.activations
        seq_lengths[i] = seq_len
        labels[i] = d.label
        doc_ids[i] = d.doc_id

    return {
        "schema_version": ENCODED_SCHEMA_VERSION,
        "spikes": spikes,
        "token_ids": token_ids,
        "activations": activations,
        "seq_lengths": seq_lengths,
        "labels": labels,
        "doc_ids": doc_ids,
        "timesteps": t,
        "encoding": encoding,
    }


def _write_shard(shard_dir: Path, shard_idx: int, docs: list[_EncodedDoc], encoding: str) -> None:
    shard_dir.mkdir(parents=True, exist_ok=True)
    path = shard_dir / f"shard_{shard_idx:04d}.npz"
    np.savez_compressed(path, **_pack_shard(docs, encoding))


def _clean_legacy_docs(out_dir: Path) -> None:
    for p in out_dir.glob("doc_*.npz"):
        p.unlink()


def encode_file_sharded(
    tokenized_path: Path,
    out_dir: Path,
    *,
    model: GPT2Model | None,
    device: torch.device,
    vocab_size: int,
    timesteps: int,
    use_embeddings: bool,
    rng: np.random.Generator,
    batch_size: int,
    shard_size: int,
    encoding: str,
) -> dict[str, Any]:
    shard_dir = out_dir / "shards"
    if shard_dir.exists():
        shutil.rmtree(shard_dir)
    shard_dir.mkdir(parents=True)
    _clean_legacy_docs(out_dir)

    shard_buf: list[_EncodedDoc] = []
    shard_idx = 0
    total = 0
    batch_rows: list[dict[str, Any]] = []

    def flush_shard() -> None:
        nonlocal shard_idx, shard_buf
        if not shard_buf:
            return
        _write_shard(shard_dir, shard_idx, shard_buf, encoding)
        shard_idx += 1
        shard_buf = []

    with tokenized_path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            batch_rows.append(json.loads(line))
            if len(batch_rows) < batch_size:
                continue
            shard_buf.extend(
                _rows_to_encoded(
                    batch_rows,
                    model=model,
                    device=device,
                    vocab_size=vocab_size,
                    timesteps=timesteps,
                    use_embeddings=use_embeddings,
                    rng=rng,
                )
            )
            total += len(batch_rows)
            batch_rows = []
            while len(shard_buf) >= shard_size:
                chunk = shard_buf[:shard_size]
                shard_buf = shard_buf[shard_size:]
                _write_shard(shard_dir, shard_idx, chunk, encoding)
                shard_idx += 1

    if batch_rows:
        shard_buf.extend(
            _rows_to_encoded(
                batch_rows,
                model=model,
                device=device,
                vocab_size=vocab_size,
                timesteps=timesteps,
                use_embeddings=use_embeddings,
                rng=rng,
            )
        )
        total += len(batch_rows)

    while len(shard_buf) >= shard_size:
        chunk = shard_buf[:shard_size]
        shard_buf = shard_buf[shard_size:]
        _write_shard(shard_dir, shard_idx, chunk, encoding)
        shard_idx += 1

    if shard_buf:
        _write_shard(shard_dir, shard_idx, shard_buf, encoding)
        shard_idx += 1

    index = {
        "schema_version": ENCODED_SCHEMA_VERSION,
        "format": "shard",
        "shard_size": shard_size,
        "num_docs": total,
        "num_shards": shard_idx,
        "timesteps": timesteps,
        "encoding": encoding,
    }
    (out_dir / "index.json").write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")
    return index


def run_encode(config_path: Path) -> list[dict[str, Any]]:
    cfg = _load_config(config_path)
    method = cfg.get("method", "rate")
    if method != "rate":
        raise ValueError(f"Chỉ hỗ trợ method=rate, nhận: {method!r}")

    timesteps = int(cfg.get("timesteps", 32))
    batch_size = int(cfg.get("batch_size", 64))
    shard_size = int(cfg.get("shard_size", 1000))
    tokenizer_name = cfg.get("tokenizer", "gpt2")
    use_embeddings = bool(cfg.get("use_embeddings", True))
    seed = int(cfg.get("seed", 42))

    rng = np.random.default_rng(seed)
    device = _device()
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)

    model: GPT2Model | None = None
    if use_embeddings:
        model = GPT2Model.from_pretrained(tokenizer_name)
        model.eval()
        model.to(device)

    tokenized_files = sorted(p for p in TOKENIZED.glob("**/*.jsonl") if p.name != "manifest.json")
    if not tokenized_files:
        raise FileNotFoundError("Chưa có data/tokenized — chạy: spike-llm data tokenize")

    results: list[dict[str, Any]] = []
    for tok_path in tqdm(tokenized_files, desc="encode"):
        rel = tok_path.relative_to(TOKENIZED)
        out_dir = ENCODED / rel.parent / rel.stem
        index = encode_file_sharded(
            tok_path,
            out_dir,
            model=model,
            device=device,
            vocab_size=tokenizer.vocab_size,
            timesteps=timesteps,
            use_embeddings=use_embeddings,
            rng=rng,
            batch_size=batch_size,
            shard_size=shard_size,
            encoding=method,
        )
        results.append(
            {
                "tokenized": str(tok_path.relative_to(ROOT)),
                "out_dir": str(out_dir.relative_to(ROOT)),
                "docs": index["num_docs"],
                "shards": index["num_shards"],
            }
        )
        tqdm.write(f"  {rel} → {index['num_docs']:,} docs, {index['num_shards']} shards (T={timesteps})")

    manifest = {
        "schema_version": ENCODED_SCHEMA_VERSION,
        "config": str(config_path.relative_to(ROOT)),
        "method": method,
        "timesteps": timesteps,
        "shard_size": shard_size,
        "files": results,
    }
    (ENCODED / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"\n✓ Encoded spikes → {ENCODED} (format v{ENCODED_SCHEMA_VERSION}, sharded)")
    return results
