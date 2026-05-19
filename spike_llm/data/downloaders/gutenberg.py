from __future__ import annotations

import json
from pathlib import Path

from datasets import load_dataset

from spike_llm.data.downloaders.base import SourceResult
from spike_llm.data.io import write_jsonl
from spike_llm.data.schema import RawDocument, make_id


def fetch(cfg: dict, raw_dir: Path) -> SourceResult:
    books = int(cfg["books"])
    dataset_id = cfg.get("dataset", "sedthh/gutenberg_english")
    stream = load_dataset(dataset_id, split="train", streaming=True)

    docs: list[RawDocument] = []
    for i, row in enumerate(stream):
        if i >= books:
            break
        text = str(row.get("TEXT", "")).strip()
        if not text:
            continue
        meta_raw = row.get("METADATA") or "{}"
        try:
            meta = json.loads(meta_raw) if isinstance(meta_raw, str) else meta_raw
        except json.JSONDecodeError:
            meta = {}
        title = meta.get("title") if isinstance(meta, dict) else None
        docs.append(
            RawDocument(
                id=make_id(dataset_id, "train", i),
                source=dataset_id,
                text=text,
                split="train",
                meta={"title": title, "hf_metadata": meta if isinstance(meta, dict) else {}},
            )
        )

    rel = cfg.get("out_file", "gutenberg/sample_{books}_en.jsonl").format(books=books)
    out_path = raw_dir / rel
    count = write_jsonl(out_path, docs)
    return SourceResult(source_id=cfg["id"], dataset=dataset_id, paths=[str(out_path)], counts={"books": count})
