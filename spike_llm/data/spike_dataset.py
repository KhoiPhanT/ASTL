from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from spike_llm.paths import ENCODED


class SpikeDataset:
    """Đọc encoded sharded (v1.1) hoặc legacy doc_XXXXXX.npz.

    __getitem__ trả dict: spikes (T,L), token_ids (L,), label (int hoặc None), doc_id, seq_len.
    """

    def __init__(self, encoded_dir: str | Path, *, split: str | None = None):
        self.root = Path(encoded_dir)
        self.split = split
        self._entries: list[tuple[Path, int]] = []
        self._load_index()

    def _load_index(self) -> None:
        index_path = self.root / "index.json"
        shard_dir = self.root / "shards"
        if index_path.exists() and shard_dir.is_dir():
            for shard_path in sorted(shard_dir.glob("shard_*.npz")):
                data = np.load(shard_path, allow_pickle=True)
                n = int(data["spikes"].shape[0])
                for local_idx in range(n):
                    self._entries.append((shard_path, local_idx))
            return

        for doc_path in sorted(self.root.glob("doc_*.npz")):
            self._entries.append((doc_path, -1))

        if not self._entries:
            raise FileNotFoundError(f"Không tìm thấy dữ liệu encoded trong {self.root}")

    def __len__(self) -> int:
        return len(self._entries)

    def __getitem__(self, idx: int) -> dict:
        path, local_idx = self._entries[idx]
        if local_idx >= 0:
            return self._load_from_shard(path, local_idx)
        return self._load_legacy_doc(path)

    @staticmethod
    def _load_from_shard(shard_path: Path, local_idx: int) -> dict:
        data = np.load(shard_path, allow_pickle=True)
        seq_len = int(data["seq_lengths"][local_idx])
        spikes = data["spikes"][local_idx, :, :seq_len].astype(np.uint8)
        token_ids = data["token_ids"][local_idx, :seq_len].astype(np.int32)
        label_val = int(data["labels"][local_idx])
        label = label_val if label_val >= 0 else None
        return {
            "spikes": spikes,
            "token_ids": token_ids,
            "label": label,
            "doc_id": str(data["doc_ids"][local_idx]),
            "seq_len": seq_len,
        }

    @staticmethod
    def _load_legacy_doc(path: Path) -> dict:
        data = np.load(path, allow_pickle=True)
        spikes = data["spikes"].astype(np.uint8)
        token_ids = data["token_ids"].astype(np.int32)
        label = int(data["label"]) if "label" in data else None
        if label is not None and label < 0:
            label = None
        return {
            "spikes": spikes,
            "token_ids": token_ids,
            "label": label,
            "doc_id": str(data.get("doc_id", path.stem)),
            "seq_len": spikes.shape[1],
        }


def load_dataset_index(encoded_root: str | Path) -> list[dict]:
    """Liệt kê các dataset con có index.json."""
    root = Path(encoded_root)
    out = []
    for index_path in sorted(root.rglob("index.json")):
        info = json.loads(index_path.read_text(encoding="utf-8"))
        info["path"] = str(index_path.parent)
        out.append(info)
    return out
