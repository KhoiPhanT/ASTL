# Thử nghiệm MPS (Apple GPU) — SpikeGPT sandbox

## Tham chiếu cộng đồng

| Nguồn | Gợi ý |
|--------|--------|
| [ChatRWKV #65](https://github.com/BlinkDL/ChatRWKV/issues/65) | RWKV (cùng họ `model_run`): `strategy = 'mps fp32'`, PyTorch ≥ 2.0 |
| SpikeGPT upstream | Chỉ `cuda` / `cpu` trong `run.py` — **không** có MPS sẵn |
| SpikingJelly | Không tối ưu Apple GPU; LIF dùng PyTorch `nn.Module.to('mps')` |

## Cách sandbox áp dụng

- Patch tại `scripts/mps_support.py` (không sửa `SpikeGPT/` upstream).
- Load weights trên CPU → chuyển tensor lên MPS (trừ `emb.weight`, giống CUDA).
- `float_mode` bắt buộc **fp32** khi `run_device: mps`.

## Lệnh

```bash
cd sandbox && source .venv/bin/activate
python scripts/smoke_generate.py --config baseline_18l_mps.yaml
python scripts/benchmark_devices.py
```

Báo cáo: `logs/benchmark_cpu_vs_mps.md`.

## Kết quả (Mac Apple Silicon, PyTorch 2.12, L18 fp32, 40 token)

| Device | preprocess | generate | total | Ghi chú |
|--------|------------|----------|-------|---------|
| CPU | ~0.11s | ~0.48s | ~0.59s | Baseline ổn định |
| MPS | ~0.18s | ~0.54s | ~0.72s | Patch sandbox; **~0.9× tốc độ generate** (chậm hơn nhẹ) |

- **Trạng thái:** MPS **chạy được** (không crash); `emb.weight` giữ CPU, các block/head trên `mps:0`.
- **Output:** Khác CPU giữa hai lần chạy — do **sampling ngẫu nhiên** (`top_p`, `temperature`) và có thể lệch số MPS; không dùng để đánh giá chất lượng model.
- **Lần chạy MPS đầu** có thể ~2–3s (JIT/warmup); lần sau ~0.7s.
- **Khuyến nghị sandbox:** giữ **`run_device: cpu`** cho pipeline 18L→6L; MPS chỉ để thử GPU.

Báo cáo tự động: [`logs/benchmark_cpu_vs_mps.md`](../logs/benchmark_cpu_vs_mps.md).
