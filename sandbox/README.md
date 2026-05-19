# Sandbox SpikeGPT

Thử nghiệm [SpikeGPT](https://github.com/ridgerchu/SpikeGPT) (L18-D768) trên Mac và cắt depth xuống **6 lớp** bằng weight surgery (không train lại).

Mapping sang ASTL: [`docs/spikegpt_astl_mapping.md`](docs/spikegpt_astl_mapping.md).

**MLX baseline 1:1** (infer, equiv PyTorch): [`spikegpt_mlx/README.md`](spikegpt_mlx/README.md).

## Yêu cầu

- macOS Apple Silicon
- Python 3.11+
- ~2 GB disk (repo + weights)

## Setup một lần

```bash
cd sandbox

# Clone upstream (nếu chưa có)
git clone https://github.com/ridgerchu/SpikeGPT.git SpikeGPT

# Venv riêng
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-spikegpt.txt

# Tải checkpoint (~861 MB)
python scripts/download_weights.py
```

## Lệnh thường dùng

```bash
source .venv/bin/activate

# Kiểm tra kiến trúc / keys checkpoint
python scripts/inspect_architecture.py

# Generate baseline 18 lớp (CPU)
python scripts/smoke_generate.py --config baseline_18l.yaml

# Ghi đè không cần sửa YAML: 150 token, Apple GPU
python scripts/smoke_generate.py --config baseline_18l.yaml --tokens 150 --device mps

# Thử Apple GPU (MPS, fp32) — patch sandbox, xem docs/mps_experiment.md
python scripts/smoke_generate.py --config configs/baseline_18l_mps.yaml
python scripts/benchmark_devices.py

# Cắt 18 → 6 lớp (uniform map)
python scripts/prune_checkpoint.py

# Generate 6 lớp
python scripts/smoke_generate.py --config configs/pruned_6l.yaml
```

## Giới hạn Mac

- Inference qua `model_run.RWKV_RNN` — mặc định **CPU**; **MPS** thử nghiệm qua `mps_support.py` (không chính thức từ SpikeGPT).
- Train / CUDA WKV kernel vẫn **không** chạy trên Mac.
- Chất lượng model 6L pruned **thấp hơn** 18L — chỉ để thử pipeline.
- License SpikeGPT: Apache-2.0.
