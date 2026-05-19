# SpikeGPT MLX baseline 1:1

Port **infer** [`model_run.RWKV_RNN`](../SpikeGPT/src/model_run.py) sang [MLX](https://github.com/ml-explore/mlx), giữ nguyên tên key checkpoint, chứng minh số học với PyTorch CPU.

**Chưa port:** train path [`model.py`](../SpikeGPT/src/model.py) (CUDA WKV + MultiStepLIF cupy).

## Setup

```bash
cd sandbox
python3 -m venv .venv   # hoặc dùng .venv sẵn
source .venv/bin/activate
pip install -r spikegpt_mlx/requirements-mlx.txt
pip install -r requirements-spikegpt.txt   # tokenizer / PyTorch equiv
```

Cần [`weights/SpikeGPT-216M.pth`](../weights/) (Plan SB1).

## 1. Convert weights

```bash
python spikegpt_mlx/scripts/convert_weights.py --verify
# → weights/SpikeGPT-216M.safetensors
# → weights/SpikeGPT-216M.weights_manifest.json
```

Tensor **thô** như `.pth`; refine (`time_decay`, rescale) áp dụng khi load model (giống upstream).

## 2. Equivalence test

```bash
python spikegpt_mlx/tests/test_equivalence.py
# → spikegpt_mlx/logs/equiv_report.json
```

Tiêu chí: per-block hidden + logits, `atol=1e-5` (fp32).

## Cấu trúc module ↔ state_dict key

| Key | MLX |
|-----|-----|
| `emb.weight` | embedding lookup |
| `blocks.{i}.ln0/ln1/ln2` | `layer_norm` |
| `blocks.{i}.att.*` | `time_mix_sa` |
| `blocks.{i}.ffn.*` | `channel_mix_ff` |
| `ln_out.*` | `layer_norm` |
| `head.weight` | `matmul` |

LIF: [`spikegpt_mlx/lif.py`](spikegpt_mlx/lif.py) — single-step, heaviside (Sigmoid surrogate infer).

## Cấu hình

[`configs/spikegpt_216m.yaml`](configs/spikegpt_216m.yaml) — L18, D768, ctx 1024.

## Giới hạn

- Không train MLX trong phase này.
- Không ALIF / ASTL / ISAL.
- License SpikeGPT: Apache-2.0.

Chi tiết: [`docs/spikegpt_upstream_report.md`](../docs/spikegpt_upstream_report.md).
