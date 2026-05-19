# Báo cáo: SpikeGPT upstream vs thay đổi sandbox

Tài liệu cho nghiên cứu **scale** (depth, width, context, hardware).  
Repo gốc: [ridgerchu/SpikeGPT](https://github.com/ridgerchu/SpikeGPT) · Checkpoint: [SpikeGPT-OpenWebText-216M](https://huggingface.co/ridger/SpikeGPT-OpenWebText-216M).

---

## 1. Chúng ta đã thay đổi gì trong codebase của họ?

### 1.1 Kết luận ngắn

| Vùng | Có sửa file upstream? |
|------|------------------------|
| `sandbox/SpikeGPT/` (clone git) | **Không** — `git status` sạch, chỉ `__pycache__` |
| Checkpoint `.pth` | **Có** — tạo file mới `SpikeGPT-216M-L6-pruned.pth` (không ghi đè 216M gốc) |
| Glue sandbox | **Có** — toàn bộ trong `sandbox/scripts/`, `configs/`, `docs/` |

**Không fork**, **không patch file** trong `SpikeGPT/src/*.py`. Mọi hành vi Mac/MPS/load chạy qua **monkeypatch lúc runtime** (`mps_support.py`) khi gọi `smoke_generate.py`.

### 1.2 Thành phần sandbox (của dự án ASTL)

```
sandbox/
  scripts/
    download_weights.py      # HF → weights/SpikeGPT-216M.pth
    smoke_generate.py        # bọc RWKV_RNN + tokenizer (không dùng run.py trực tiếp)
    prune_checkpoint.py      # weight surgery 18→6 layer
    inspect_architecture.py  # đếm params / keys
    mps_support.py           # monkeypatch __init__ + forward của RWKV_RNN
    benchmark_devices.py     # so CPU vs MPS
    _sandbox_paths.py
  configs/                   # YAML: n_layer, run_device, generation.*
  weights/                   # .pth (gitignore)
  docs/                      # mapping ASTL, MPS, báo cáo này
  SpikeGPT/                  # clone nguyên bản (gitignore)
```

### 1.3 Hành vi runtime (không đổi file họ)

| Patch / glue | Tác dụng |
|--------------|----------|
| `mps_support.apply_model_run_device_patch` | Thay `RWKV_RNN.__init__` / `forward`: load CPU → `blocks.*`/`head` lên `mps`; `emb.weight` giữ CPU |
| `smoke_generate` | `torch.cuda.empty_cache = noop` nếu không có CUDA; `RWKV_JIT_ON=1`; đọc YAML |
| `prune_checkpoint` | Copy tensor `blocks.{src}.*` → `blocks.{dst}.*`; giữ `emb`, `ln_out`, `head` |

### 1.4 Prune 6 lớp (thay đổi **weights**, không đổi code)

```
src_layers = [0, 3, 6, 9, 12, 15]  →  dst 0..5
```

- ~215.4M params (18L) → ~123.3M params (6L)  
- `RWKV_RESCALE_LAYER = 6`: với 6 block, rescale `x /= 2` **một lần** ở block 5 (index 4→5 tức layer thứ 6)

---

## 2. Cấu trúc mã nguồn SpikeGPT (ban đầu)

### 2.1 Hai đường thực thi tách biệt

```mermaid
flowchart LR
  subgraph train_path [Train - cần NVIDIA CUDA]
    train_py[train.py]
    model_py[src/model.py GPT]
    wkv[cuda/wkv_*.cu RUN_CUDA]
    sj_train[MultiStepLIF backend cupy]
    train_py --> model_py --> wkv
    model_py --> sj_train
  end

  subgraph infer_path [Infer - Mac / CPU / MPS]
    run_py[run.py hoặc smoke_generate]
    model_run[src/model_run.py RWKV_RNN]
    lif_infer[LIFNode từng bước]
    run_py --> model_run --> lif_infer
  end

  ckpt[SpikeGPT-216M.pth flat dict]
  model_py -. lưu .-> ckpt
  ckpt -. load .-> model_run
```

| | **Train** (`model.py` + `train.py`) | **Infer** (`model_run.py` + `run.py`) |
|--|-------------------------------------|----------------------------------------|
| Kiến trúc lớp | `GPT` + `nn.Module` blocks | `RWKV_RNN` — weights dạng `types.SimpleNamespace` |
| Attention | `RWKV_TimeMix` + **`RUN_CUDA` WKV** | `SA()` — RWKV recurrence **thuần PyTorch** |
| Spiking | `MultiStepLIFNode`, `backend='cupy'` | `LIFNode()` mặc định, từng token |
| Batch | Cả chuỗi `(B, T, C)` | **1 token** / bước (RNN) |
| Mac | Không (build CUDA extension) | Có (CPU/MPS qua sandbox) |

**Scale / train mới:** bắt buộc đi nhánh `model.py` + GPU.  
**Thử checkpoint / demo / prune:** nhánh `model_run.py`.

### 2.2 Cây thư mục quan trọng (upstream)

```
SpikeGPT/
  train.py              # hyperparam: n_layer, n_embd, ctx_len, batch...
  run.py                # infer demo: MODEL_NAME, context, LENGTH_PER_TRIAL
  src/
    model.py            # GPT, Block, RWKV_TimeMix/ChannelMix, CUDA WKV
    model_run.py          # RWKV_RNN infer-only (port RWKV run mode)
    trainer.py            # vòng train
    utils.py              # Dataset, TOKENIZER (transformers PreTrainedTokenizerFast)
    binidx.py             # MMapIndexedDataset cho corpus lớn
    spikingjelly/         # vendored (clock_driven neuron, surrogate ATan...)
  cuda/
    wkv_op.cpp, wkv_cuda.cu
  NLU/                  # fine-tune SST-2, MR, ...
  20B_tokenizer.json    # Pile / GPT-NeoX tokenizer
```

### 2.3 Một block (`Block` trong `model.py`)

Thứ tự forward (training, full sequence):

1. `ln0` (chỉ layer 0)  
2. `ln1` → `RWKV_TimeMix` (linear attention O(T) qua CUDA WKV) → **`MultiStepLIF`** → residual  
3. `ln2` → `RWKV_ChannelMix` (FFN kiểu RWKV) → **`MultiStepLIF`** → residual  
4. `Dropout(0.03)`

Toàn model:

```
Embedding → ATan (surrogate) → blocks[0..n_layer-1] → ln_out → Linear head → vocab
```

**Điểm “spike”:** LIF sau **cả** nhánh attention và FFN, không thay matmul bằng spike trực tiếp.

### 2.4 `RWKV_RNN` (infer) — state và rescale

- **State:** `5 * n_layer` vector, mỗi vector dài `n_embd`  
  - Mỗi layer: FFN mix `0`, att mix `1`, att aa `2`, att bb `3`, att pp `4`  
- **Load checkpoint:** flat `dict` key dạng `blocks.7.att.key.weight` → gắn vào `w.blocks[7].att...`  
- **`RWKV_RESCALE_LAYER = 6`:** khi load, chia `att.output.weight` và `ffn.value.weight` cho `2^(block_id // 6)`; khi forward, sau mỗi block thứ 6 nhân cộng dồn thì `x /= 2`  
- **216M pretrained:** `n_layer=18`, `n_embd=768`, `ctx_len=1024`, `vocab_size=50277`

### 2.5 Checkpoint — schema tensor (216M)

| Nhóm key | Số tensor (18L) | Ghi chú |
|----------|-----------------|--------|
| `emb.*` | 1 | |
| `blocks.{i}.*` | 326 / 18 ≈ 18 block | mỗi block: ln0/1/2, att (time_*, 4 Linear), ffn (time_*, 3 Linear) |
| `ln_out.*` | 2 | |
| `head.weight` | 1 | tied-style output |

Mỗi block ~12 tensor có shape chủ yếu `(768, 768)` hoặc `(768,)`.

### 2.6 Hyperparameter scale (train.py mặc định vs 216M public)

| Tham số | `train.py` mặc định | `run.py` / 216M HF |
|---------|---------------------|---------------------|
| `n_layer` | 24 | **18** |
| `n_embd` | 768 | 768 |
| `ctx_len` | 1024 | 1024 |
| `model_type` | `RWKV` | — |

Train script và release model **không trùng depth** — khi train scale mới phải tự chọn `n_layer` rồi export `.pth` tương thích `model_run`.

---

## 3. Các chiều scale và ràng buộc

### 3.1 Depth (`n_layer`)

| Cách | Ưu | Nhược |
|------|-----|-------|
| Train từ đầu với `n_layer` mới | Đúng kiến trúc, rescale đúng | Cần CUDA, corpus, thời gian |
| **Prune / subsample layer** (sandbox) | Nhanh, không GPU train | Chất lượng giảm; `RWKV_RESCALE_LAYER` phải xem lại |
| Early / late 6L ablation | So sánh phần sâu vs nông | Cùng hạn chế prune |

**Gợi ý ASTL PoC 6 lớp:** dùng prune để đo latency pipeline; kiến trúc ASTL train riêng 6 block với rescale thiết kế lại.

### 3.2 Width (`n_embd`)

- Tăng `n_embd` → tất cả Linear scale O(n²) trong TimeMix/ChannelMix.  
- Checkpoint cũ **không** reshape được — phải train lại.  
- 216M ≈ 18 × 768² scale.

### 3.3 Context (`ctx_len`)

- Train: `T_MAX` trong `model.py` (mặc định 1024) — tăng ctx phải sửa CUDA kernel và VRAM.  
- Infer: `model_run` giữ state RNN — có thể stream >1024 **nếu** implement carry state (upstream demo vẫn cắt `ctx[-ctx_len:]`).

### 3.4 Spiking backend

- Train: `MultiStepLIFNode(..., backend='cupy')` — **NVIDIA**.  
- Infer Mac: `LIFNode()` PyTorch — không dùng cupy trong `model_run`.  
- Scale spike chính thống trên Mac: xem hướng **snnTorch / mlx-snn** (repo chính ASTL), không copy nguyên cupy path.

### 3.5 Hardware

| Mục tiêu | Đường |
|----------|--------|
| Pretrain / fine-tune | Linux + CUDA, `train.py`, binidx, Accelerate multi-GPU |
| Mac demo | `model_run` + sandbox glue |
| Apple GPU | MPS patch sandbox (không chính thức); fp32; emb trên CPU |

---

## 4. So sánh với hướng scale ASTL (`docs/idea.md`)

| SpikeGPT | ASTL (mục tiêu) |
|----------|-----------------|
| RWKV TimeMix dense state | ISAL / TCD-Graph thưa |
| LIF sau block, surrogate gradient | Giai đoạn 1 surrogate; sau SSE không gradient |
| 216M pretrain OpenWebText | Corpus PoC riêng (SST-2, wiki, …) |
| Scale depth bằng prune | Scale depth bằng **thiết kế block + train** |

**Có thể học:** spike sau sub-layer; infer stateful từng bước; linear-cost theo T thay O(T²).  
**Không copy:** checkpoint SpikeGPT làm ASTL; CUDA WKV trên Mac; NLU folder là fine-tune task nhỏ (khác generative scale).

---

## 5. Lệnh tra cứu nhanh khi nghiên cứu

```bash
cd sandbox && source .venv/bin/activate
python scripts/inspect_architecture.py
# Đọc infer loop gốc:
#   SpikeGPT/run.py
#   SpikeGPT/src/model_run.py
# Đọc train + spike block:
#   SpikeGPT/src/model.py  (class Block, GPT)
```

---

## 6. MLX baseline 1:1 (`sandbox/spikegpt_mlx/`)

| Thành phần | Trạng thái |
|------------|------------|
| `convert_weights.py` → `.safetensors` (key giữ nguyên) | Done |
| `SpikeGPT_RNN_MLX` (infer, `model_run`) | Done |
| `test_equivalence.py` (18 layer + logits) | **PASS** atol 1e-5 |
| Train `model.py` + CUDA WKV trên MLX | Chưa |

Upstream `SpikeGPT/` **không bị sửa**; refine weights khi load giống `RWKV_RNN.__init__`.

## 7. Tài liệu liên quan trong repo

- [`spikegpt_astl_mapping.md`](spikegpt_astl_mapping.md) — mapping khái niệm  
- [`mps_experiment.md`](mps_experiment.md) — thử Apple GPU  
- [`../spikegpt_mlx/README.md`](../spikegpt_mlx/README.md) — MLX baseline  
- [`../README.md`](../README.md) — lệnh vận hành sandbox  
- [`../../docs/plans/phase-sb1-spikegpt-sandbox.md`](../../docs/plans/phase-sb1-spikegpt-sandbox.md) — Plan SB1  

*Báo cáo cập nhật sau MLX baseline 1:1; upstream SpikeGPT giữ nguyên commit clone.*
