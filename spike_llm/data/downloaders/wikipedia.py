from __future__ import annotations

from pathlib import Path

from datasets import load_dataset

from spike_llm.data.downloaders.base import SourceResult
from spike_llm.data.io import write_jsonl
from spike_llm.data.schema import RawDocument, make_id


def fetch(cfg: dict, raw_dir: Path) -> SourceResult:
    articles = int(cfg["articles"])
    lang = cfg.get("lang", "en")
    config = cfg.get("config") or f"20231101.{lang}"
    dataset_id = cfg.get("dataset", "wikimedia/wikipedia")

    stream = load_dataset(dataset_id, config, split="train", streaming=True)
    docs: list[RawDocument] = []
    for i, row in enumerate(stream):
        if i >= articles:
            break
        text = str(row.get("text", "")).strip()
        if not text:
            continue
        docs.append(
            RawDocument(
                id=make_id(dataset_id, "train", i),
                source=f"{dataset_id}/{config}",
                text=text,
                split="train",
                meta={"title": row.get("title"), "lang": lang},
            )
        )

    rel = cfg.get("out_file", "wikipedia/sample_{articles}_{lang}.jsonl").format(articles=articles, lang=lang)
    out_path = raw_dir / rel
    count = write_jsonl(out_path, docs)
    return SourceResult(
        source_id=cfg["id"],
        dataset=f"{dataset_id} ({config})",
        paths=[str(out_path)],
        counts={"articles": count},
    )
