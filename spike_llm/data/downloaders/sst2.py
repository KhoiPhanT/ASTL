from __future__ import annotations

from pathlib import Path

from datasets import load_dataset

from spike_llm.data.downloaders.base import SourceResult
from spike_llm.data.io import write_jsonl
from spike_llm.data.schema import RawDocument, make_id


def fetch(cfg: dict, raw_dir: Path) -> SourceResult:
    dataset_id = cfg["dataset"]
    text_field = cfg.get("text_field", "sentence")
    out_dir = raw_dir / cfg.get("out_dir", "sst2")
    ds = load_dataset(dataset_id)

    paths: list[str] = []
    counts: dict[str, int] = {}

    for split_name, split in ds.items():
        docs = []
        for i, row in enumerate(split):
            text = str(row.get(text_field, "")).strip()
            if not text:
                continue
            label = row.get("label")
            docs.append(
                RawDocument(
                    id=make_id(dataset_id, split_name, i),
                    source=dataset_id,
                    text=text,
                    split=split_name,
                    meta={"label": label} if label is not None else {},
                )
            )
        out_path = out_dir / f"{split_name}.jsonl"
        counts[split_name] = write_jsonl(out_path, docs)
        paths.append(str(out_path))

    return SourceResult(source_id=cfg["id"], dataset=dataset_id, paths=paths, counts=counts)
