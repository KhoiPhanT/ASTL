# Data pipeline

Pipeline dữ liệu theo **3 stage** (khớp `docs/plan.md` §2), mỗi stage một thư mục:

```
configs/data/*.yaml  →  [fetch]  →  data/raw/
              [migrate-raw]  →  schema v1
                         [tokenize] →  data/tokenized/
                         [encode]   →  data/encoded/   (sharded npz v1.1)
```

## Nguyên tắc

1. **Config-driven** — mọi lần tải corpus ghi trong `configs/data/`.
2. **Schema cố định** — raw v1, encoded v1.1 (sharded).
3. **Manifest** — `data/*/manifest.json` theo dõi từng lần chạy.
4. **Git không chứa dữ liệu lớn** — chỉ config + code.

## Schema raw (v1)

```json
{
  "schema_version": "1",
  "id": "a1b2c3d4e5f6...",
  "source": "stanfordnlp/sst2",
  "split": "train",
  "text": "...",
  "meta": { "label": 1 }
}
```

| Field | Bắt buộc | Mô tả |
|-------|----------|--------|
| `schema_version` | Có | `"1"` |
| `id` | Có | ID ổn định |
| `source` | Có | Dataset HF / URI logic |
| `text` | Có | Nội dung |
| `split` | Khuyến nghị | train / validation / test |
| `meta` | Không | label, title, … |

```bash
spike-llm data migrate-raw    # chuẩn hóa file raw cũ
spike-llm data verify --stage raw
```

## Tokenize

```bash
spike-llm data tokenize --config configs/tokenize/poc.yaml
```

Output: `data/tokenized/**/*.jsonl` với `token_ids`, `source`, `split`, `meta`.

## Encode — rate coding v1.1 (sharded)

Activation = L2 norm embedding GPT-2; spikes `(timesteps, seq_len)`; gom **shard** (mặc định 1000 docs/shard).

```bash
spike-llm data encode --config configs/encode/poc.yaml
# hoặc end-to-end:
spike-llm data prepare --migrate-raw
```

### Cấu trúc thư mục encoded

```
data/encoded/sst2/train/
  index.json          # num_docs, num_shards, schema_version
  shards/
    shard_0000.npz
    shard_0001.npz
    ...
```

### Keys trong `shard_XXXX.npz` (v1.1)

| Key | Shape | Mô tả |
|-----|-------|--------|
| `schema_version` | scalar | `"1.1"` |
| `spikes` | `(N, T, L_max)` | uint8 |
| `token_ids` | `(N, L_max)` | int32 |
| `activations` | `(N, L_max)` | float32 |
| `seq_lengths` | `(N,)` | độ dài thực mỗi doc |
| `labels` | `(N,)` | int32; `-1` = không có nhãn |
| `doc_ids` | `(N,)` | object str |
| `timesteps`, `encoding` | metadata | |

Legacy `doc_XXXXXX.npz` (per-file) vẫn đọc được qua `SpikeDataset` nhưng encode mới **không** tạo legacy.

## SpikeDataset (loader)

```python
from spike_llm.data.spike_dataset import SpikeDataset

ds = SpikeDataset("data/encoded/sst2/train")
sample = ds[0]  # dict: spikes, token_ids, label, doc_id, seq_len
```

## Verify

```bash
spike-llm data verify --stage all
# hoặc: raw | tokenized | encoded
```

## Profiles

| File | Mục đích |
|------|----------|
| `configs/data/poc.yaml` | SST-2 + Wikipedia + Gutenberg |
| `configs/data/edu.yaml` | FineWeb-Edu sample |
| `configs/encode/poc.yaml` | `shard_size: 1000`, `timesteps: 32` |
