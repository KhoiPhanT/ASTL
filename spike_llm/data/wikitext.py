"""
WikiText-2 data loader — tokenize cho next-token prediction.

Tải WikiText-2 từ HuggingFace datasets, tokenize bằng GPT-2 tokenizer,
chia thành chunks cố định cho RNN training.

Ref: plan.md Phase A — A5
"""

from __future__ import annotations

import mlx.core as mx


def _chunks_from_text_iter(
    texts,
    *,
    max_length: int,
    tokenizer_name: str,
    max_chunks: int | None = None,
) -> list[mx.array]:
    """Tokenize streaming text rows into fixed-length chunks without keeping all text in RAM."""
    from transformers import AutoTokenizer

    print(f"Tokenizing with {tokenizer_name}...")
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)

    chunks: list[mx.array] = []
    buffer: list[int] = []
    token_count = 0

    for text in texts:
        if not text or not str(text).strip():
            continue
        ids = tokenizer.encode(str(text))
        if not ids:
            continue
        buffer.extend(ids)
        token_count += len(ids)

        while len(buffer) >= max_length:
            chunk_ids = buffer[:max_length]
            del buffer[:max_length]
            chunks.append(mx.array(chunk_ids, dtype=mx.int32))
            if max_chunks is not None and len(chunks) >= max_chunks:
                print(f"Total tokens scanned: {token_count:,}")
                print(f"Created {len(chunks):,} chunks of length {max_length}")
                return chunks

    print(f"Total tokens scanned: {token_count:,}")
    print(f"Created {len(chunks):,} chunks of length {max_length}")
    return chunks


def load_wikitext2(
    split: str = "train",
    max_length: int = 128,
    tokenizer_name: str = "gpt2",
) -> list[mx.array]:
    """
    Tải và tokenize WikiText-2.

    Parameters
    ----------
    split : str
        "train", "validation", or "test".
    max_length : int
        Độ dài mỗi chunk (tokens).
    tokenizer_name : str
        Tokenizer name (HuggingFace).

    Returns
    -------
    list[mx.array]
        Danh sách chunks, mỗi chunk shape (max_length,) dtype int32.
    """
    from datasets import load_dataset
    from transformers import AutoTokenizer

    print(f"Loading WikiText-2 ({split})...")
    dataset = load_dataset("wikitext", "wikitext-2-raw-v1", split=split)

    print(f"Tokenizing with {tokenizer_name}...")
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)

    # Concatenate all text
    all_text = "\n".join([t for t in dataset["text"] if t.strip()])
    all_ids = tokenizer.encode(all_text)
    print(f"Total tokens: {len(all_ids):,}")

    # Chunk into fixed-length sequences
    chunks = []
    for i in range(0, len(all_ids) - max_length, max_length):
        chunk = mx.array(all_ids[i : i + max_length], dtype=mx.int32)
        chunks.append(chunk)

    print(f"Created {len(chunks):,} chunks of length {max_length}")
    return chunks


def load_hf_text_chunks(
    dataset_name: str,
    dataset_config: str | None = None,
    split: str = "train",
    max_length: int = 128,
    tokenizer_name: str = "gpt2",
    text_field: str = "text",
    max_chunks: int | None = None,
    streaming: bool = False,
) -> list[mx.array]:
    """
    Load any HuggingFace text dataset into fixed next-token chunks.

    This loader is intentionally bounded by ``max_chunks`` for larger corpora
    such as WikiText-103, so training can sample a useful slice without
    materializing the whole corpus three times for 64/128/256 curricula.
    """
    from datasets import load_dataset

    label = dataset_name if dataset_config is None else f"{dataset_name}/{dataset_config}"
    print(f"Loading HF text dataset {label} ({split})...")
    if dataset_config is None:
        dataset = load_dataset(dataset_name, split=split, streaming=streaming)
    else:
        dataset = load_dataset(dataset_name, dataset_config, split=split, streaming=streaming)

    def iter_texts():
        for row in dataset:
            yield row.get(text_field, "")

    return _chunks_from_text_iter(
        iter_texts(),
        max_length=max_length,
        tokenizer_name=tokenizer_name,
        max_chunks=max_chunks,
    )


def make_batches(
    chunks: list[mx.array],
    batch_size: int = 2,
    shuffle: bool = True,
) -> list[mx.array]:
    """
    Gom chunks thành batches.

    Parameters
    ----------
    chunks : list[mx.array]
        Từ load_wikitext2().
    batch_size : int
    shuffle : bool

    Returns
    -------
    list[mx.array]
        Danh sách batches, mỗi batch shape (batch_size, max_length).
    """
    if shuffle:
        import random
        chunks = chunks.copy()
        random.shuffle(chunks)

    batches = []
    for i in range(0, len(chunks) - batch_size + 1, batch_size):
        batch = mx.stack(chunks[i : i + batch_size])
        batches.append(batch)

    print(f"Created {len(batches):,} batches of size {batch_size}")
    return batches
