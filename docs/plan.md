> **Phiên bản:** 3.0 — Cập nhật 2026-05-17
> **Thiết kế gốc:** [`idea.md`](idea.md)
> **Mini-plans:** [`plans/`](plans/README.md)

---

## Thông số Kiến trúc Đã chốt

| Thông số | Giá trị | Lý do |
|----------|---------|-------|
| **Kích thước ẩn (D)** | 6144 | Giữ 6L shallow & wide, fit 48GB float32 (MLX optimizer yêu cầu float32) |
| **Số lớp (Layers)** | 6 | Mô phỏng 6 lớp vỏ não |
| **FFN expansion** | 4× (standard) | Giữ nguyên kho chứa tri thức ngữ nghĩa |
| **Tổng tham số** | ~3.6B | 13 × D² × 6L + embeddings |
| **Phần cứng mục tiêu** | Mac M4 Pro 48GB | Unified Memory, zero-copy |
| **Optimizer** | Adafactor | States ~O(rows+cols), factored → ~7MB |
| **Framework** | MLX (native Apple Silicon) | float32 bắt buộc (MLX optimizer NaN với float16) |
| **Teacher model** | SpikeGPT-216M (18L, D=768) | Đã port MLX, equiv test PASS |
| **Dataset huấn luyện** | WikiText-2 (next-token prediction) | Giữ khả năng sinh chữ tự hồi quy |
| **TBPTT chunk** | 8 tokens | Truncated BPTT giảm computation graph |

> **Lưu ý:** D=9216 (7.5B) ban đầu bị loại vì weights(30GB) + grads(30GB) = 60GB > 48GB.
> MLX không hỗ trợ mixed-precision training (float16 weights + float32 optimizer).
> Scale lên D=9216 khi có GPU lớn hơn hoặc MLX hỗ trợ AMP.

### Ngân sách Bộ nhớ (Mac 48GB)

```
Weights float32:       ~14.3 GB
Gradients float32:     ~14.3 GB  (tạm thời, freed sau mx.eval)
Adafactor States:      ~ 0.007 GB (factored row+col)
Teacher (frozen):      ~ 0.9 GB
ISAL overhead:         ~ 0.5 GB
─────────────────────────────────
TỔNG PEAK:             ~30 GB / 48 GB  ← THỪA 18GB headroom
```

---

## Bảng 9 Thành phần Kiến trúc

| # | Khía cạnh | Giải pháp kỹ thuật | Phase |
|---|-----------|-------------------|-------|
| ① | **Phần xác (Backbone)** | 6 Super-Blocks RWKV + ALIF + E/I 80:20, D=6144 | **A** |
| ② | **Nói chuyện chéo** | Cross-Layer Communication qua State Map pointers (zero-compute) | B |
| ③ | **Lõi quản lý RAM (ISAL)** | GAB (bitset) + DSL (spike list) — **100% MLX native**, không NumPy | **A** |
| ④ | **Cổ chai phần cứng** | Gather-Scatter (CPU gom → GPU AMX dense → CPU rải) + dense fallback khi sparsity < 90% | **A** |
| ⑤ | **Tính sáng tạo** | Predictive Coding: Top-down + Bottom-up dual streams | B |
| ⑥ | **Lọc nhiễu / Rác** | Thalamic Gate convergence **(A)** + noise filter + STDP lock **(C)** | **A**/C |
| ⑦ | **Tránh loạn thần** | Snapshot & Rollback khi phát hiện bão xung | C |
| ⑧ | **Nhớ ngữ cảnh dài** | Virtual Hippocampus Buffer — replay xung vào Layer 1 | C |
| ⑨ | **Khởi động dự án** | Knowledge Distillation từ SpikeGPT → ASTL trên WikiText-2 | **A** |

---

## Phase A — Nền Móng (Xương sống chạy được)

> **Mục tiêu:** Forward pass ASTL hoàn chỉnh → sinh chữ coherent qua distillation
> **Mini-plan:** [`plans/phase-A-foundation.md`](plans/phase-A-foundation.md)

### A1: Backbone — ASTLBlock + ALIF + E/I Mask

Viết Super-Block trên MLX: RWKV time-mix + channel-mix + ALIF neuron (ngưỡng thích ứng) + E/I balance 80:20.

- `spike_llm/nn/alif.py` — Adaptive LIF, τ_ρ và β_adapt đủ gắt để hội tụ trong ≤4 passes
- `spike_llm/nn/ei_mask.py` — Excitatory/Inhibitory mask
- `spike_llm/nn/astl_block.py` — 1 Super-Block
- `spike_llm/nn/astl_model.py` — Stack 6 blocks + embed + output head + Thalamic Gate

### A2: ISAL — GAB + DSL (100% MLX Native)

Bản đồ theo dõi neuron — **tuyệt đối không dùng NumPy** để tránh memory sync bottleneck.

- `spike_llm/isal/gab.py` — Global Activation Bitset bằng `mx.array` uint8 + bitwise ops
- `spike_llm/isal/dsl.py` — Dynamic Spike List bằng `mx.where()`
- `spike_llm/isal/tracker.py` — ISALTracker hooks vào forward pass

### A3: Gather-Scatter Pipeline + Dense Fallback

Biến sparse activation thành dense matmul cho GPU/AMX. **Cờ `dense_fallback_threshold = 0.90`**: nếu sparsity < 90% → bypass sparse, chạy dense truyền thống.

- `spike_llm/nn/sparse_ops.py` — gather_rows, scatter_output, sparse_matmul + fallback logic

### A4: Thalamic Gate — Convergence Check

Bộ điều khiển vòng lặp hồi quy thích ứng. **max_passes = 4 (khóa cứng)**. ALIF phải ép điện thế sụt sau mỗi pass để hỗ trợ hội tụ.

- `spike_llm/nn/thalamic_gate.py` — should_continue(), placeholder is_garbage() + should_learn()

### A5: Knowledge Distillation trên WikiText-2

Chuyển tri thức SpikeGPT → ASTL qua next-token prediction. **Adafactor optimizer**, batch_size=1-2, gradient accumulation.

- `spike_llm/data/wikitext.py` — Tải + tokenize WikiText-2
- `spike_llm/train/distill.py` — Training loop
- `spike_llm/train/losses.py` — α·KL(soft) + (1-α)·CE(hard)
- `configs/train/distill_poc.yaml` — Hyperparams chốt

### Tiêu chí đóng Phase A

| Metric | Ngưỡng | Mục tiêu |
|--------|--------|----------|
| Forward pass | Không crash 100 tokens | Stable |
| WikiText-2 perplexity | < 200 | < 80 |
| Avg passes/token | < 3.0 | 1.5–2.0 |
| Sparsity (ISAL) | > 95% | 98–99% |
| RAM peak | < 35 GB | < 32 GB |
| Gather-Scatter equiv | max diff < 1e-5 | < 1e-6 |

---

## Phase B — Biểu diễn (Thông minh hơn)

> **Phụ thuộc:** Phase A pass
> **Mini-plan:** `plans/phase-B-expression.md` (chưa viết)

### B1: Cross-Layer Communication

State Map — bảng con trỏ (pointer table) trên Unified Memory cho phép layers đọc chéo state. CPU/GPU truy cập chéo bằng pointer dereference, không matmul.

### B2: Predictive Coding

Top-down prediction stream + Bottom-up evidence → prediction error tại mỗi layer. Cơ chế "hòa âm sáng tạo": khi top-down conflict bottom-up → novel representation.

---

## Phase C — Bảo vệ (An toàn hơn)

> **Phụ thuộc:** Phase A pass (một số cần Phase B)
> **Mini-plan:** `plans/phase-C-protection.md` (chưa viết)

### C1: Thalamic Gate Full — Noise Filter + STDP Lock

Phát hiện input rác (entropy quá cao / activation bất thường) → block bottom-up + khóa luật học STDP/SSE cho timestep đó.

### C2: Snapshot & Rollback

Phát hiện bão xung (`|DSL| > Θmax` liên tục K timesteps) → serialize state → dump debug log → rollback to healthy checkpoint.

### C3: Virtual Hippocampus Buffer

Ring buffer lưu K spike patterns có SSE credit cao → replay vào Layer 1 mỗi N timesteps → memory consolidation (giống giấc ngủ).

### C4: TCD-Graph (ISAL Tầng 3)

Đồ thị kề thưa co-activation có dịch chuyển thời gian. Top-K connections + LRU eviction. Giữ < 8GB ở scale 7B.

---

## Phase D — Tối ưu Phần cứng

> **Phụ thuộc:** Phase A-C ổn định
> **Mini-plan:** chưa viết

### D1: Metal Shading Language Kernels

Custom Metal kernels cho sparse matmul nếu MLX primitive không đủ nhanh ở D=9216.

### D2: Profiling & Tuning

Xcode Instruments: GPU utilization, memory leak, cache miss rate. Tinh chỉnh hyperparams.

### D3: Catastrophic Forgetting Test

Nạp kiến thức xung đột → kiểm tra SSE có bảo toàn tri thức cũ.

---

## Lộ trình Huấn luyện 2 Giai đoạn (từ idea.md §5)

```
[ GIAI ĐOẠN 1: PRE-TRAINING — Phase A+B ]
WikiText-2 ──→ MLX + Surrogate Gradients + Adafactor
             ──→ Xây dựng khung xa lộ ngữ nghĩa 7.5B (Hố hút Attractor)
                                         │
                                         ▼ Ngắt Gradient hoàn toàn
[ GIAI ĐOẠN 2: ONLINE INFERENCE & ADAPTATION — Phase C+D ]
Dữ liệu mới ──→ CPU/GPU Unified Memory
             ──→ ISAL (GAB+DSL+TCD) + SSE (Hebbian) + Hippocampus
             ──→ Học online liên tục, O(1) RAM, không quên thảm họa
```