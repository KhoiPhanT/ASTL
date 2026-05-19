# Phase A — Nền Móng (Foundation)

> [!WARNING]
> **BẢN KẾ HOẠCH GỐC — CÓ THAY ĐỔI:**
> - D=9216 → **D=6144** (MLX optimizer NaN với float16, phải dùng float32, 7.5B → 3.6B)
> - float16 → **float32** (bắt buộc)
> - batch_size=2 + grad_accum=4 → **batch_size=1 + TBPTT chunk=32**
> - Xem `configs/train/distill_poc.yaml` cho config thực tế.

| Thuộc tính | Giá trị |
|------------|---------|
| **Trạng thái** | `active` |
| **Bước macro** | [`plan.md`](../plan.md) — Phase A |
| **Phụ thuộc** | Sandbox SpikeGPT MLX port `done` |
| **Stack** | MLX native (không PyTorch, không NumPy trong hot path) |
| **Phần cứng** | Mac M4 Pro 48GB |
| **Thời gian ước tính** | 5–7 ngày |

---

## Mục tiêu

Forward pass ASTL-6L-D9216 (~7.5B params) hoàn chỉnh → sinh chữ coherent qua Knowledge Distillation từ SpikeGPT-216M trên WikiText-2.

## Cấu hình Chốt

```yaml
architecture:
  n_layer: 6
  n_embd: 9216          # D — chiều ngang vĩ đại
  ffn_ratio: 4           # D_ffn = 4 × D = 36864
  ctx_len: 128           # PoC ngắn, tăng sau
  vocab_size: 50277      # GPT-2 tokenizer

neurons:
  type: ALIF
  tau: 2.0               # membrane time constant
  tau_rho: 20.0           # adaptation cooling — gắt để hội tụ nhanh
  beta_adapt: 0.3         # threshold increase per spike — gắt
  v_threshold_base: 1.0
  v_reset: 0.0
  ei_ratio: 0.8           # 80% excitatory, 20% inhibitory

gate:
  type: thalamic
  threshold: 0.05         # convergence epsilon
  max_passes: 4           # KHÓA CỨNG — không lặp vô hạn

isal:
  backend: mlx_native     # KHÔNG NumPy
  dense_fallback_threshold: 0.90  # bypass sparse nếu sparsity < 90%

training:
  optimizer: adafactor     # States ~O(rows+cols), tiết kiệm ~50GB vs Adam
  precision: float16
  batch_size: 2
  gradient_accumulation_steps: 4  # effective batch = 8
  max_steps: 5000
  lr: 3e-4
  warmup_steps: 500
  eval_every: 500

distillation:
  teacher: SpikeGPT-216M-18L (MLX port, frozen fp16)
  alpha: 0.7              # weight KL vs CE
  temperature: 4.0
  projection: Linear(768 → 9216)  # match D teacher → student

dataset:
  name: wikitext-2-raw-v1
  task: next-token prediction  # TUYỆT ĐỐI KHÔNG classification
  max_length: 128
  tokenizer: gpt2
```

---

## Bước A1: Backbone — ASTLBlock (Ngày 1–2)

### Mục đích

Viết 1 Super-Block ASTL trên MLX: RWKV time-mix + channel-mix + ALIF neuron + E/I mask. Stack 6 blocks thành model đầy đủ.

### Khác biệt so với SpikeGPT

| Thành phần | SpikeGPT (sandbox) | ASTL (mới) |
|------------|--------------------|----|
| Neuron | LIF cố định (tau=2, V_th=1) | **ALIF** — ngưỡng thích ứng, mệt mỏi khi bắn liên tục |
| E/I balance | Không có | **80:20** — inhibitory neurons có sign âm |
| Depth | 18 layers | **6 layers** + Thalamic Gate recurrent |
| D | 768 | **9216** |
| Framework | MLX (mirror PyTorch) | **MLX native** (no torch dependency) |

### Files tạo mới

```
spike_llm/nn/
├── __init__.py
├── alif.py              # ALIF neuron — mở rộng từ LIFNodeMLX
├── ei_mask.py           # E/I mask generator
├── astl_block.py        # 1 Super-Block: LN → TimeMix+ALIF → LN → ChannelMix+ALIF
└── astl_model.py        # Stack N blocks + embed + proj + output head
```

### Thiết kế chính

**ALIF** (`alif.py`):
- Kế thừa logic charge/fire/reset từ `LIFNodeMLX` (sandbox)
- Thêm biến `rho` (ngưỡng tăng thêm): `rho' = rho * (1 - 1/tau_rho) + beta_adapt * spike`
- Threshold động: `V_th(t) = V_th_base + rho`
- `tau_rho=20, beta_adapt=0.3` → ép sụt nhanh sau mỗi pass để Thalamic Gate hội tụ

**E/I Mask** (`ei_mask.py`):
- Tensor cố định `[+1, +1, ..., -1, -1]` (80% excitatory, 20% inhibitory)
- Áp dụng bằng element-wise multiply sau ALIF output

**ASTLBlock** (`astl_block.py`):
- Cấu trúc: `LN → TimeMix(RWKV SA) → ALIF_att → EI → residual → LN → ChannelMix(RWKV FF) → ALIF_ffn → EI → residual`
- Nhận ISALTracker hook để ghi spike output
- Nhận sparse_ops fallback flag

**ASTLModel** (`astl_model.py`):
- `embed(token_id)` → Linear projection 768→9216 (reuse SpikeGPT embedding + proj)
- 6 × ASTLBlock (weight KHÔNG shared — mỗi block có weights riêng)
- Thalamic Gate wrapper quanh forward loop
- Output head: LN → matmul → 50277 logits

### Tiêu chí đóng A1

- [ ] `ASTLBlock.forward(x, state)` chạy, output shape `(9216,)`
- [ ] ALIF: threshold tăng khi bắn liên tục, sụt khi nghỉ
- [ ] E/I mask: 80/20, inhibitory sign âm
- [ ] `ASTLModel.forward_token()` chạy end-to-end qua 6 blocks + Gate
- [ ] Unit test: `tests/test_alif.py`, `tests/test_astl_block.py`

---

## Bước A2: ISAL — GAB + DSL, 100% MLX Native (Ngày 2–3)

### Mục đích

Hệ thống theo dõi neuron nào đang "sống" mỗi timestep. **Tuyệt đối không dùng NumPy** — tránh memory sync bottleneck trên Unified Memory.

### Files tạo mới

```
spike_llm/isal/
├── __init__.py
├── gab.py               # Global Activation Bitset — mx.array uint8
├── dsl.py               # Dynamic Spike List — mx.where()
└── tracker.py           # ISALTracker orchestrate + hooks
```

### Thiết kế chính

**GAB** (`gab.py`):
- `mx.array` dtype `uint8`, mỗi byte chứa 8 neurons
- Cập nhật bằng bitwise OR: `gab |= (spike_bits << offset)`
- Đếm active bằng lookup table popcount trên MLX
- Clear bằng `mx.zeros_like()`

**DSL** (`dsl.py`):
- Trích xuất active IDs bằng `mx.where(spike_vector > 0)` trực tiếp từ spike output
- Không cần unpack bitset → lấy thẳng từ ALIF output vector (đã là 0/1)
- Output: `mx.array` int32 chứa indices

**ISALTracker** (`tracker.py`):
- Hook vào mỗi `ASTLBlock.forward()` sau ALIF
- Tính sparsity: `1 - active_count / total_neurons`
- Lưu DSL history (list of mx.array) để Phase C dùng cho TCD-Graph
- Expose: `get_sparsity()`, `get_active_ids()`, `get_active_count()`

### Tiêu chí đóng A2

- [ ] GAB + DSL hoàn toàn MLX, không import numpy
- [ ] Sparsity measurement chính xác (kiểm tra bằng tay)
- [ ] Tracker hook vào forward pass không gây lỗi
- [ ] Unit test: `tests/test_isal.py`

---

## Bước A3: Gather-Scatter + Dense Fallback (Ngày 3–4)

### Mục đích

Biến sparse activation thành dense matmul cho GPU/AMX. **Dense fallback** khi mạng chưa đủ thưa.

### File tạo mới

```
spike_llm/nn/
└── sparse_ops.py        # gather, scatter, sparse_matmul, fallback
```

### Thiết kế chính

```python
DENSE_FALLBACK_THRESHOLD = 0.90  # sparsity < 90% → chạy dense

def sparse_forward(weight, x, active_ids, sparsity, dim="input"):
    # Quyết định chế độ
    if sparsity < DENSE_FALLBACK_THRESHOLD:
        return mx.matmul(weight, x)  # dense fallback — an toàn
    
    # Sparse path
    if dim == "input":
        W_sub = weight[:, active_ids]    # gather columns
        x_sub = x[active_ids]
        return mx.matmul(W_sub, x_sub)   # dense trên sub-matrix
    elif dim == "output":
        W_sub = weight[active_ids]       # gather rows
        y_sub = mx.matmul(W_sub, x)
        y = mx.zeros(weight.shape[0])
        # scatter kết quả
        ...
```

### Lưu ý quan trọng

> Ở đầu distillation, ALIF chưa học được sparsity → hầu hết neurons active → sparsity ≈ 50%.
> Dense fallback sẽ **tự động kick in**, đảm bảo tốc độ train không bị phạt bởi indexing overhead.
> Khi ALIF dần học sparsity (qua loss giảm) → sparsity tăng dần → sparse path tự kích hoạt.

### Tiêu chí đóng A3

- [ ] `sparse_forward()` cho kết quả giống `mx.matmul(W, x)` (max diff < 1e-5)
- [ ] Dense fallback kích hoạt đúng khi sparsity < 90%
- [ ] Sparse path kích hoạt đúng khi sparsity ≥ 90%
- [ ] Benchmark log: dense vs sparse latency
- [ ] Unit test: `tests/test_sparse_ops.py`

---

## Bước A4: Thalamic Gate — Convergence (Ngày 4)

### Mục đích

Bộ điều khiển vòng lặp hồi quy thích ứng. Phase A chỉ implement convergence check. **max_passes = 4 khóa cứng.**

### File tạo mới

```
spike_llm/nn/
└── thalamic_gate.py
```

### Thiết kế chính

```python
class ThalamicGate:
    threshold: float = 0.05
    max_passes: int = 4  # KHÓA CỨNG
    
    def should_continue(self, x_current, x_previous, pass_count):
        if pass_count >= self.max_passes:
            return False
        epsilon = norm(x_current - x_previous) / (norm(x_current) + 1e-8)
        return epsilon > self.threshold
    
    # Placeholders cho Phase C
    def is_garbage(self, x) -> bool:
        return False  # TODO Phase C: entropy check
    
    def should_learn(self) -> bool:
        return True   # TODO Phase C: STDP lock khi rác
```

### Tương tác với ALIF

ALIF `tau_rho=20, beta_adapt=0.3` đủ gắt để:
- Pass 1: neurons bắn mạnh → threshold tăng nhanh
- Pass 2: nhiều neurons bị "mệt", bắn ít hơn → output bắt đầu ổn định
- Pass 3–4: epsilon giảm dưới threshold → Gate dừng

Kết quả: tokens dễ dừng pass 1–2, tokens khó dùng hết 3–4 passes.

### Tiêu chí đóng A4

- [ ] Gate dừng sớm cho tokens dễ, lặp thêm cho tokens khó
- [ ] max_passes=4 không bao giờ bị vượt
- [ ] Placeholder `is_garbage()` và `should_learn()` có mặt
- [ ] Log: `avg_passes_per_token` metric
- [ ] Unit test: `tests/test_thalamic_gate.py`

---

## Bước A5: Knowledge Distillation — WikiText-2 (Ngày 5–7)

### Mục đích

Chuyển tri thức ngôn ngữ từ SpikeGPT-18L → ASTL-6L qua next-token prediction. **Adafactor optimizer**, fp16, batch_size=2.

### Files tạo mới

```
spike_llm/
├── data/
│   └── wikitext.py          # Tải + tokenize WikiText-2
├── train/
│   ├── __init__.py
│   ├── distill.py            # Distillation training loop
│   └── losses.py             # KL + CE loss
configs/train/
└── distill_poc.yaml          # Hyperparams chốt
```

### Pipeline

```
1. Tải WikiText-2 → tokenize (GPT-2 tokenizer)
2. Teacher: SpikeGPT-18L MLX (frozen fp16) → sinh soft logits per token
3. Student: ASTL-6L-D9216 (trainable fp16) → học bắt chước
4. Projection: Linear(768 → 9216) ánh xạ teacher embedding → student space
5. Loss: α·KL(soft_teacher, soft_student) + (1-α)·CE(student, target)
6. Optimizer: Adafactor, lr=3e-4, warmup 500 steps
7. batch_size=2, grad_accum=4 → effective_batch=8
```

### Distillation Loss

```python
def distill_loss(student_logits, teacher_logits, target_ids,
                 alpha=0.7, temperature=4.0):
    soft_teacher = mx.softmax(teacher_logits / temperature, axis=-1)
    log_soft_student = mx.log(mx.softmax(student_logits / temperature, axis=-1) + 1e-8)
    kl = -mx.sum(soft_teacher * log_soft_student) * (temperature ** 2)
    
    ce = cross_entropy(student_logits, target_ids)
    
    return alpha * kl + (1 - alpha) * ce
```

### Config chốt (`distill_poc.yaml`)

```yaml
model:
  n_layer: 6
  n_embd: 9216
  ffn_ratio: 4
  ctx_len: 128
  vocab_size: 50277

teacher:
  weights: sandbox/weights/SpikeGPT-216M.pth
  n_layer: 18
  n_embd: 768

distill:
  alpha: 0.7
  temperature: 4.0

train:
  optimizer: adafactor
  precision: float16
  batch_size: 2
  gradient_accumulation_steps: 4
  max_steps: 5000
  lr: 3e-4
  warmup_steps: 500
  eval_every: 500
  checkpoint_dir: artifacts/checkpoints/astl_poc/

data:
  dataset: wikitext-2-raw-v1
  max_length: 128
  tokenizer: gpt2
```

### Tiêu chí đóng A5

- [ ] Distillation loop chạy end-to-end, loss giảm
- [ ] RAM peak < 35GB trên Mac 48GB
- [ ] WikiText-2 val perplexity < 200
- [ ] Generate text samples — so sánh với teacher
- [ ] Ghi metrics vào `docs/progress.md`

---

## Cấu trúc File Tổng hợp Phase A

```
spike_llm/
├── nn/
│   ├── __init__.py
│   ├── alif.py                 # A1
│   ├── ei_mask.py              # A1
│   ├── astl_block.py           # A1
│   ├── astl_model.py           # A1
│   ├── sparse_ops.py           # A3
│   └── thalamic_gate.py        # A4
├── isal/
│   ├── __init__.py
│   ├── gab.py                  # A2
│   ├── dsl.py                  # A2
│   └── tracker.py              # A2
├── data/
│   └── wikitext.py             # A5
└── train/
    ├── __init__.py
    ├── distill.py              # A5
    └── losses.py               # A5

configs/train/
└── distill_poc.yaml            # A5

tests/
├── test_alif.py                # A1
├── test_astl_block.py          # A1
├── test_isal.py                # A2
├── test_sparse_ops.py          # A3
└── test_thalamic_gate.py       # A4
```

---

## Verification Plan

### Automated Tests (sau mỗi bước)

```bash
# A1
pytest tests/test_alif.py tests/test_astl_block.py -v

# A2
pytest tests/test_isal.py -v

# A3
pytest tests/test_sparse_ops.py -v

# A4
pytest tests/test_thalamic_gate.py -v

# A5
python -m spike_llm.train.distill --config configs/train/distill_poc.yaml
```

### Manual Verification

- So sánh text samples: teacher (SpikeGPT) vs student (ASTL) side-by-side
- Kiểm tra ISAL sparsity qua matplotlib histogram
- Monitor RAM bằng `Activity Monitor` hoặc `tracemalloc`
- Verify Adafactor states không phình (< 1GB)

---

## Ghi chú Kỹ thuật Quan trọng

### 1. Không dùng NumPy trong hot path

> Toàn bộ `isal/`, `nn/` chỉ import `mlx.core`. NumPy chỉ được phép trong I/O (load weights, save checkpoint) — **không bao giờ** trong forward pass hay training loop.

### 2. Dense fallback tự động

> Đầu distillation: sparsity ≈ 50% → dense matmul tự động.
> Sau vài nghìn steps: ALIF học sparsity → sparsity > 90% → sparse path kích hoạt.
> Quá trình chuyển đổi hoàn toàn tự động, không cần can thiệp.

### 3. ALIF parameters phải đủ gắt

> `tau_rho=20, beta_adapt=0.3` → threshold tăng 0.3 mỗi lần bắn, hạ nhiệt trong ~20 timesteps.
> Mục đích: ép hội tụ trong ≤4 passes để Thalamic Gate hoạt động hiệu quả.
> Nếu Gate luôn dùng hết 4 passes → **tăng beta_adapt** lên 0.5.

### 4. Weight sharing: KHÔNG

> Mỗi block có bộ weights riêng (không shared). Thalamic Gate lặp qua cùng 6 blocks vật lý.
> Lý do: 6 blocks đã ít, nếu share sẽ giảm capacity thêm.
