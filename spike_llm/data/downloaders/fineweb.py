from __future__ import annotations

from pathlib import Path

from datasets import load_dataset

from spike_llm.data.downloaders.base import SourceResult
from spike_llm.data.io import write_jsonl
from spike_llm.data.schema import RawDocument, make_id


def fetch(cfg: dict, raw_dir: Path) -> SourceResult:
    rows_limit = int(cfg["rows"])
    dataset_id = cfg.get("dataset", "HuggingFaceFW/fineweb-edu")
    subset = cfg.get("subset", "sample-10BT")

    stream = load_dataset(dataset_id, name=subset, split="train", streaming=True)
    docs: list[RawDocument] = []
    for i, row in enumerate(stream):
        if i >= rows_limit:
            break
        text = str(row.get("text", "")).strip()
        if not text:
            continue
        docs.append(
            RawDocument(
                id=row.get("id") or make_id(dataset_id, subset, i),
                source=f"{dataset_id}/{subset}",
                text=text,
                split="train",
                meta={},
            )
        )

    rel = cfg.get("out_file", "fineweb_edu/sample_{rows}.jsonl").format(rows=rows_limit)
    out_path = raw_dir / rel
    count = write_jsonl(out_path, docs)
    return SourceResult(source_id=cfg["id"], dataset=f"{dataset_id} ({subset})", paths=[str(out_path)], counts={"rows": count})
