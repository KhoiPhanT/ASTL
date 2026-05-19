# Các Thành phần Hoãn — Phase B, C, D

> Ghi nhận các module chưa implement trong Phase A.
> Khi Phase A pass, quay lại đây để lên plan chi tiết cho từng phase.

---

## Phase B — Biểu diễn (Sau Phase A)

### B1: Cross-Layer Communication (Nói chuyện chéo)

**Yêu cầu:** Các tầng ẩn liên kết trực tiếp, nhảy tầng tự do qua State Map pointers.

**Giải pháp đã chốt:**
- State Map: bảng con trỏ trên Unified Memory
- Mỗi layer có thể đọc state bất kỳ layer nào khác qua pointer dereference — O(1)
- Tận dụng Unified Memory: CPU/GPU đọc chéo bằng pointer, không copy
- Zero-compute: không thêm matmul, chỉ pointer chasing

**Placeholder Phase A:** Chưa có. Cần thêm `state_map` argument vào `ASTLBlock.forward()`.

---

### B2: Predictive Coding (Tính sáng tạo)

**Yêu cầu:** Top-down + Bottom-up dual streams, prediction error tại mỗi layer.

**Giải pháp đã chốt:**
- Bottom-up: Input → L1 → ... → L6 (hiện có trong Phase A)
- Top-down: L6 predictions dội ngược → L5 → ... → L1
- Prediction error: `ε_i = bottom_up_i - top_down_prediction_i`
- "Hòa âm": top-down conflict bottom-up → novel representation
- Cơ chế này cho phép mô hình "sáng tạo"

**Placeholder Phase A:** Chưa có. Cần thêm top-down prediction path trong `astl_model.py`.

**Phụ thuộc:** B1 (Cross-Layer Comm) để top-down path truy cập state.

---

## Phase C — Bảo vệ (Sau Phase A)

### C1: Thalamic Gate Full — Noise Filter + STDP Lock

**Yêu cầu:** Phát hiện input rác → block bottom-up + khóa STDP/SSE.

**Giải pháp đã chốt:**
- Entropy check: nếu spike distribution gần uniform → input vô nghĩa
- Activation norm check: quá thấp → không có tín hiệu
- Khi garbage detected: `should_learn() = False` → SSE/STDP bị khóa cho timestep đó
- Block bottom-up: ép Thalamic Gate dừng ngay, không lặp

**Placeholder Phase A:** `is_garbage()` return False, `should_learn()` return True.

---

### C2: Snapshot & Rollback (Tránh loạn thần)

**Yêu cầu:** Phát hiện bão xung → ép ngất → dump debug → khôi phục.

**Giải pháp đã chốt:**
- Anomaly detector: `|DSL| > Θmax` liên tục K timesteps → trigger
- Snapshot: serialize (state, weights, ISAL) → disk
- Rollback: load checkpoint cuối cùng healthy
- Debug dump: DSL history, firing rates, sparsity timeline

**Placeholder Phase A:** Global Inhibition Ceiling (trong idea.md §4.3) — giới hạn sparsity 2%.

---

### C3: Virtual Hippocampus Buffer (Nhớ ngữ cảnh dài)

**Yêu cầu:** Ring buffer bắn xung gợi ý vào L1 → memory consolidation.

**Giải pháp đã chốt:**
- Ring buffer lưu K spike patterns có SSE credit cao nhất
- Replay mechanism: mỗi N timesteps, hippocampus inject spike cũ vào L1
- Giống memory consolidation trong giấc ngủ
- Giải quyết: nén 18L→6L mất trí nhớ dài hạn

**Placeholder Phase A:** `ISALTracker.history` (list lưu DSL qua thời gian).

**Phụ thuộc:** Phase A ISAL + Phase C1 (SSE learning).

---

### C4: TCD-Graph (ISAL Tầng 3)

**Yêu cầu:** Đồ thị kề thưa co-activation có dịch chuyển thời gian.

**Giải pháp đã chốt:**
- Sparse hash table: `(pre_id, post_id) → (Δt, strength)`
- Top-K connections per neuron (K=50)
- LRU eviction: flush edges yếu
- Sliding window: τ=2-3 timesteps
- Target: giữ < 8GB ở scale 7B

**Placeholder Phase A:** `ISALTracker.history` lưu DSL history.

---

## Phase D — Tối ưu Phần cứng (Sau Phase A-C)

### D1: Metal Shading Language Kernels

Custom Metal kernels cho sparse matmul nếu MLX primitive không đủ nhanh ở D=9216.

### D2: Xcode Instruments Profiling

GPU utilization, memory leak, cache miss rate. Tinh chỉnh hyperparams.

### D3: Catastrophic Forgetting Test

Nạp kiến thức xung đột → kiểm tra SSE có bảo toàn tri thức cũ.
