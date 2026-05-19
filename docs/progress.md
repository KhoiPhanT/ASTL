# Tiến độ dự án ASTL / Spiking LLM

> **Quy ước:** Mỗi khi hoàn thành một mục việc, cập nhật file này (ngày, việc đã làm, artifact, lệnh chạy). Macro: [`plan.md`](plan.md) · Mini-plan: [`plans/`](plans/README.md)

---

## Trạng thái tổng quan

| Bước (`plan.md`) | Trạng thái |
|------------------|------------|
| **Bước 1** — Thu thập & tiền xử lý dữ liệu | ✅ Plan **1A** + **1B** done (PoC; scale → 1C) |
| Bước 2 — Kiến trúc & Pre-train | ⬜ Chưa bắt đầu |
| Bước 3 — Sparse memory & indexing | ⬜ Chưa bắt đầu |
| Bước 4 — Control dynamics (ALIF, gate) | ⬜ Chưa bắt đầu |
| Bước 5 — Online learning (PC, SSE) | ⬜ Chưa bắt đầu |
| Bước 6 — Kiểm thử & profiling | ⬜ Chưa bắt đầu |

---

## 2026-05-17 — Khởi tạo repo & tài liệu

- [x] Viết [`idea.md`](idea.md) — thiết kế ASTL (ISAL, SSE, hybrid pipeline).
- [x] Viết [`plan.md`](plan.md) — 6 bước macro triển khai.
- [x] Tạo cấu trúc thư mục `data/raw`, `data/tokenized`, `data/encoded`, `data/processed`.

---

## 2026-05-17 — Bước 1.1: Thu thập corpus (PoC)

**Mục tiêu:** Corpus nhỏ phục vụ PoC (plan §5.2 — SST-2 + mẫu văn bản).

- [x] Script / package tải dữ liệu từ Hugging Face.
- [x] Profile `poc` — tải xong các nguồn sau vào `data/raw/`:

| Nguồn | Đường dẫn | Số dòng |
|--------|-----------|---------|
| SST-2 | `data/raw/sst2/{train,validation,test}.jsonl` | 67 349 / 872 / 1 821 |
| Wikipedia (EN) | `data/raw/wikipedia/sample_100_en.jsonl` | 100 |
| Project Gutenberg | `data/raw/gutenberg/sample_20_en.jsonl` | 20 |

- [x] Manifest: `data/raw/manifest.json`.
- [x] Config: `configs/data/poc.yaml`, `edu.yaml`, `scale.yaml`.

**Lệnh:**

```bash
spike-llm data fetch --config configs/data/poc.yaml
```

**Ghi chú:** Dữ liệu raw ban đầu dùng format `{text, meta}`; lần fetch sau chuẩn hóa schema v1 (xem pipeline doc).

---

## 2026-05-17 — Khung dự án bài bản (tooling)

- [x] Package Python `spike_llm/` + `pyproject.toml` (entry point `spike-llm`).
- [x] Config-driven pipeline, schema `RawDocument` v1.
- [x] CLI: `data fetch | tokenize | encode | prepare | verify`.
- [x] [`docs/data_pipeline.md`](data_pipeline.md), `Makefile`, `README.md`, `.env.example`.
- [x] Downloaders tách module: `spike_llm/data/downloaders/{sst2,wikipedia,gutenberg,fineweb}.py`.

---

## 2026-05-17 — Bước 1.2: Tokenizer

- [x] Tokenize toàn bộ raw PoC → `data/tokenized/` (GPT-2, `max_length=128`).
- [x] Config: `configs/tokenize/poc.yaml`.
- [x] Manifest: `data/tokenized/manifest.json` — **70 162** dòng, 5 file.

**Lệnh:**

```bash
spike-llm data tokenize --config configs/tokenize/poc.yaml
```

**Format output:** JSONL với `token_ids`, `source`, `split`, `meta`, `schema_version: "1"`.

---

## 2026-05-17 — Bước 1.3: Mã hóa spike (rate coding)

- [x] Rate coding: activation = chuẩn hóa L2 norm embedding GPT-2 theo token → ma trận `spikes` `(T=32, seq_len)`.
- [x] Encode toàn bộ tokenized PoC → `data/encoded/` (~274 MB, **70 162** file `.npz`).
- [x] Config: `configs/encode/poc.yaml` (`method: rate`, `timesteps: 32`, `batch_size: 64`).
- [x] Manifest: `data/encoded/manifest.json`.
- [x] Xóa thư mục trùng `data/encoded(spike)/` — chỉ giữ `data/encoded/`.

**Lệnh:**

```bash
spike-llm data prepare   # tokenize + encode
# hoặc
make data-prepare
```

**Format output:** `data/encoded/<nguồn>/doc_XXXXXX.npz` — keys: `spikes`, `token_ids`, `activations`, `doc_id`, `source`, `split`, `timesteps`, `encoding`.

---

## 2026-05-17 — Lộ trình phân giai đoạn (tài liệu)

- [x] Tạo [`plans/README.md`](plans/README.md) — index mini-plan + trạng thái.
- [x] [Plan 1A](plans/phase-01a-poc-data.md) — formalize PoC data (retroactive) → `done`.
- [x] [Plan 1B](plans/phase-01b-hardening.md) — chuẩn hóa pipeline → `done`.
- [x] [Plan 2A](plans/phase-02a-mlx-primitives.md), [Plan 2B](plans/phase-02b-sst2-mlx.md) — `draft` (chờ 1B + 2A).

---

## 2026-05-17 — Plan 1B: Chuẩn hóa data pipeline

- [x] `spike-llm data migrate-raw` — 70 162 dòng raw schema v1 (`id`, `source`, `split`).
- [x] Encode v1.1 sharded (`shard_size=1000`): 73 shards, 70 162 docs, ~0 legacy `doc_*.npz`.
- [x] `labels` trong shard cho SST-2 train/validation.
- [x] `SpikeDataset` — `spike_llm/data/spike_dataset.py`.
- [x] `spike-llm data verify --stage all` pass.
- [x] CLI: `migrate-raw`, `verify --stage {raw,tokenized,encoded,all}`.

**Lệnh:**

```bash
spike-llm data prepare --migrate-raw
spike-llm data verify --stage all
```

---

## 2026-05-17 — Quy ước library-first

- [x] [`conventions.md`](conventions.md) — ưu tiên `datasets`, `transformers`, **snnTorch**, PyTorch; MLX hoãn Plan 3C.
- [x] Cập nhật Plan 2A/2B: không tự viết LIF/surrogate; dùng snnTorch.

---

## 2026-05-17 — Sandbox SpikeGPT (Plan SB1)

**Mục tiêu:** Thử nghiệm SpikeGPT trên Mac (CPU), prune 18→6 lớp không train lại, mapping sang ASTL.

- [x] Scaffold `sandbox/` — README, `.gitignore`, venv riêng, `requirements-spikegpt.txt` (+ `transformers`).
- [x] Clone `sandbox/SpikeGPT/` (ridgerchu/SpikeGPT, gitignore).
- [x] Tải `sandbox/weights/SpikeGPT-216M.pth` (~215.4M params, 18 blocks).
- [x] Smoke L18: `scripts/smoke_generate.py --config baseline_18l.yaml` — ~0.56s / 40 token (CPU).
- [x] Prune L6-uniform: map `[0,3,6,9,12,15]` → `SpikeGPT-216M-L6-pruned.pth` (~123.3M params).
- [x] Smoke L6: cùng prompt, ~0.31s / 40 token; chất lượng suy giảm (lặp / ngữ pháp yếu) — kỳ vọng zero-shot prune.
- [x] `scripts/inspect_architecture.py`, [`sandbox/docs/spikegpt_astl_mapping.md`](../sandbox/docs/spikegpt_astl_mapping.md).
- [x] Plan SB1: [`plans/phase-sb1-spikegpt-sandbox.md`](plans/phase-sb1-spikegpt-sandbox.md).

**Patch Mac:** `RUN_DEVICE=cpu`, monkeypatch `torch.cuda.empty_cache` khi không có CUDA.

**Logs mẫu:** `sandbox/logs/baseline_18l.txt`, `sandbox/logs/pruned_6l_uniform.txt`.

**Lệnh:**

```bash
cd sandbox && source .venv/bin/activate
python scripts/download_weights.py
python scripts/smoke_generate.py --config baseline_18l.yaml
python scripts/prune_checkpoint.py
python scripts/smoke_generate.py --config pruned_6l.yaml
```

**Thử MPS (Apple GPU, thử nghiệm):** patch `scripts/mps_support.py` (theo RWKV ChatRWKV #65, `mps fp32`). Benchmark: MPS chạy được nhưng generate **chậm hơn ~10%** so với CPU trên máy test; khuyến nghị giữ CPU cho pipeline. Chi tiết: [`sandbox/docs/mps_experiment.md`](../sandbox/docs/mps_experiment.md).

---

## 2026-05-17 — SpikeGPT MLX baseline 1:1

**Mục tiêu:** Port infer `RWKV_RNN` sang MLX, convert weights giữ nguyên key, equiv PyTorch.

- [x] `spikegpt_mlx/scripts/convert_weights.py` → `SpikeGPT-216M.safetensors` (330 keys, manifest).
- [x] MLX model: `lif.py`, `rwkv_rnn_ops.py`, `model_rnn.py` (L18-D768).
- [x] `tests/test_equivalence.py` — **PASS** (18 block hiddens + logits, max diff &lt; 1e-4).
- [x] README: [`sandbox/spikegpt_mlx/README.md`](../sandbox/spikegpt_mlx/README.md).

**Chưa làm:** train `model.py` + CUDA WKV trên MLX (phase sau).

```bash
cd sandbox && source .venv/bin/activate
pip install -r spikegpt_mlx/requirements-mlx.txt
python spikegpt_mlx/scripts/convert_weights.py --verify
python spikegpt_mlx/tests/test_equivalence.py
```

---

## 2026-05-17 — Phase A Bước A1: Backbone ASTL (ALIF + E/I + ASTLBlock)

**Mục tiêu:** Viết Super-Block ASTL trên MLX native — RWKV ops + ALIF adaptive neuron + E/I mask.

- [x] `spike_llm/nn/alif.py` — ALIF neuron (ngưỡng thích ứng, τ_ρ=20, β=0.3).
- [x] `spike_llm/nn/ei_mask.py` — E/I mask 80:20 sinh học.
- [x] `spike_llm/nn/astl_block.py` — 1 Super-Block: LN→TimeMix+ALIF→E/I→LN→ChannelMix+ALIF→E/I.
- [x] `tests/test_a1_backbone.py` — **12/12 tests PASSED**.

**Kết quả ALIF fatigue test:** Neuron bắn 2/20 steps rồi mệt dừng hẳn → adaptation hoạt động đúng.

**Cấu hình chốt:** D=9216, 6L, FFN 4×, ~7.5B params. MLX 0.31.2, Adafactor native.

---

## 2026-05-17 — Phase A Bước A2: ISAL GAB + DSL (100% MLX native)

**Mục tiêu:** Hệ thống theo dõi neuron hoạt động — tuyệt đối không dùng NumPy.

- [x] `spike_llm/isal/gab.py` — Global Activation Bitset (uint8 + bitwise, popcount LUT).
- [x] `spike_llm/isal/dsl.py` — Dynamic Spike List (sort-based nonzero extraction).
- [x] `spike_llm/isal/tracker.py` — ISALTracker hooks vào ASTLBlock, tính sparsity, lưu history.
- [x] `tests/test_a2_isal.py` — **16/16 tests PASSED**.
- [x] Ràng buộc NumPy: kiểm tra source code — **0 import numpy** trong ISAL module.

**Kết quả:** GAB tại D=9216×6L×2comp = 110,592 neurons → 13,824 bytes (~13.5KB). Tracker sparsity = 0.50 (test, chưa train).

**Lưu ý MLX:** `mx.where()` cần 3 args, không hỗ trợ `argwhere` hay boolean indexing. Giải quyết bằng sort-based `_nonzero_indices()`.

---

## 2026-05-17 — Phase A Bước A3: Gather-Scatter + Dense Fallback

**Mục tiêu:** Biến sparse activation thành dense matmul cho GPU/AMX. Dense fallback khi sparsity < 90%.

- [x] `spike_llm/nn/sparse_ops.py` — `sparse_matmul_input`, `sparse_matmul_output`, `sparse_forward` + fallback.
- [x] `tests/test_a3_sparse_ops.py` — **9/9 tests PASSED**, max diff = **0.00e+00**.
- [x] Dense fallback: `DENSE_FALLBACK_THRESHOLD = 0.90` — kích hoạt đúng.

**Benchmark D=512, K=10 (sparsity=98%):** Dense 0.135ms, Sparse 0.148ms. Sparse chậm hơn 10% ở D nhỏ (kỳ vọng). Sẽ nhanh hơn ở D=9216.

---

## 2026-05-17 — Phase A Bước A4: Thalamic Gate (Convergence)

**Mục tiêu:** Bộ điều khiển vòng lặp hồi quy thích ứng. max_passes = 4 khóa cứng.

- [x] `spike_llm/nn/thalamic_gate.py` — `should_continue()`, metrics, placeholders Phase C.
- [x] `tests/test_a4_thalamic_gate.py` — **9/9 tests PASSED**.
- [x] max_passes clamp: set > 4 → tự động clamp về 4.
- [x] Placeholders: `is_garbage()` return False, `should_learn()` return True.

**ALIF + Gate interaction:** Test dùng 4/4 passes (input cố định, không full model). Trong distillation thực tế sẽ hội tụ nhanh hơn nhờ ALIF adaptation.

**Regression test A1-A4:** ALL PASSED ✅

---

## 2026-05-17 — Phase A Bước A5: Knowledge Distillation Infrastructure

**Mục tiêu:** ASTLModel (nn.Module) + data loader + distillation loss + training loop + config.

- [x] `spike_llm/nn/astl_model.py` — Full model: 6 blocks + Gate + ISAL + nn.Module.
- [x] `spike_llm/train/losses.py` — Distillation loss (α·KL + (1-α)·CE) + CE.
- [x] `spike_llm/data/wikitext.py` — WikiText-2 loader + tokenizer.
- [x] `spike_llm/train/distill.py` — Full training loop: teacher→student, Adafactor, eval.
- [x] `configs/train/distill_poc.yaml` — Config chốt: D=9216, 6L, Adafactor.
- [x] `tests/test_a5_model.py` — **7/7 tests PASSED** (forward, gate, tracker, grad, adafactor).
- [x] `tests/test_a5_training.py` — **6/6 tests PASSED** (loss, gradient, training step, config).

**Kết quả chính:**
- Model tại D=32: loss giảm từ 4.53 → 4.41 qua 2 Adafactor steps ✅
- Gradient flow qua 42 parameters, tất cả non-zero ✅
- Thalamic Gate: avg 2.0 passes/token (dừng sớm hiệu quả) ✅
- Full training step (model+loss+grad+optimizer): hoạt động end-to-end ✅

---

## 🎯 Phase A — HOÀN THÀNH

| Bước | Module | Tests | Trạng thái |
|------|--------|-------|-----------|
| A1 | Backbone (ALIF + E/I + ASTLBlock) | 12/12 | ✅ |
| A2 | ISAL GAB + DSL (MLX native) | 16/16 | ✅ |
| A3 | Gather-Scatter + Dense Fallback | 9/9 | ✅ |
| A4 | Thalamic Gate (convergence) | 9/9 | ✅ |
| A5 | Model + Distillation + Training | 13/13 | ✅ |
| **Tổng** | | **59/59** | **✅ 0 failures** |

### Bước tiếp: Chạy Distillation thực tế (D=6144, 3.6B)

> **Thay đổi D:** 9216 → 6144 vì MLX optimizer không support float16
> (tất cả optimizer tạo NaN với float16 params). Float32 bắt buộc.
> D=9216 (7.5B) cần 60GB RAM → OOM trên 48GB.

**Benchmark D=6144 (đã verify 1 step, 0 NaN):**

| Chunk | Time | Tok/s | Est 2K steps |
|-------|------|-------|-------------|
| 8 | 7.5s | 1.1 | 112h |
| 16 | 11.0s | 1.5 | 81h |
| **32** | **19.9s** | **1.6** | **~44h** |

```bash
cd /Users/phanthienkhoi/Documents/personal/spike_llm
source .venv/bin/activate
mkdir -p logs
nohup python -m spike_llm.train.distill --config configs/train/distill_poc.yaml > logs/distill_d6144.log 2>&1 &
# Monitor: tail -f logs/distill_d6144.log
```


---

## Cây lệnh nhanh

```bash
# Setup
source .venv/bin/activate

# Tests
python -m tests.test_a1_backbone
python -m tests.test_a2_isal
python -m tests.test_a3_sparse_ops
python -m tests.test_a4_thalamic_gate
python -m tests.test_a5_model
python -m tests.test_a5_training

# Distillation
python -m spike_llm.train.distill --config configs/train/distill_poc.yaml
```

