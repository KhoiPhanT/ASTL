from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml
from tqdm import tqdm
from transformers import AutoTokenizer

from spike_llm.data.schema import SCHEMA_VERSION
from spike_llm.paths import ROOT, TOKENIZED


def _load_config(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def _raw_to_tokenized_row(raw: dict[str, Any], token_ids: list[int], tokenizer_name: str) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "id": raw.get("id") or raw.get("meta", {}).get("idx"),
        "source": raw.get("source", "unknown"),
        "split": raw.get("split"),
        "tokenizer": tokenizer_name,
        "token_ids": token_ids,
        "meta": raw.get("meta", {}),
    }


def _iter_raw_rows(path: Path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def tokenize_file(
    raw_path: Path,
    out_path: Path,
    tokenizer: AutoTokenizer,
    tokenizer_name: str,
    max_length: int,
    truncation: bool,
) -> int:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with out_path.open("w", encoding="utf-8") as out:
        for raw in _iter_raw_rows(raw_path):
            text = raw.get("text", "")
            if not str(text).strip():
                continue
            enc = tokenizer(
                str(text),
                truncation=truncation,
                max_length=max_length,
                add_special_tokens=True,
            )
            source = raw.get("source") or "unknown"
            split = raw.get("split")
            row = {
                "schema_version": SCHEMA_VERSION,
                "id": raw.get("id"),
                "source": source,
                "split": split,
                "tokenizer": tokenizer_name,
                "token_ids": enc["input_ids"],
                "meta": raw.get("meta", {}),
            }
            out.write(json.dumps(row, ensure_ascii=False))
            out.write("\n")
            n += 1
    return n


def run_tokenize(config_path: Path) -> list[dict[str, Any]]:
    cfg = _load_config(config_path)
    tokenizer_name = cfg.get("tokenizer", "gpt2")
    max_length = int(cfg.get("max_length", 128))
    truncation = bool(cfg.get("truncation", True))
    raw_glob = cfg.get("raw_glob", "data/raw/**/*.jsonl")

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    raw_files = sorted(ROOT.glob(raw_glob))
    if not raw_files:
        raise FileNotFoundError(f"Không có file raw khớp: {ROOT / raw_glob}")

    results: list[dict[str, Any]] = []
    for raw_path in tqdm(raw_files, desc="tokenize"):
        rel = raw_path.relative_to(ROOT / "data" / "raw")
        out_path = TOKENIZED / rel
        count = tokenize_file(raw_path, out_path, tokenizer, tokenizer_name, max_length, truncation)
        results.append({"raw": str(raw_path.relative_to(ROOT)), "out": str(out_path.relative_to(ROOT)), "lines": count})
        tqdm.write(f"  {rel} → {count:,} dòng")

    manifest = TOKENIZED / "manifest.json"
    manifest.write_text(
        json.dumps({"schema_version": SCHEMA_VERSION, "config": str(config_path.relative_to(ROOT)), "files": results}, indent=2)
        + "\n",
        encoding="utf-8",
    )
    print(f"\n✓ Tokenized → {TOKENIZED} ({len(results)} files)")
    return results
