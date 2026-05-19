# Quy ước dự án

## Ưu tiên thư viện (library-first)

**Nguyên tắc:** Nếu đã có thư viện mature, đúng domain — **dùng thư viện**, hạn chế tự implement. Code trong repo chỉ nên là: config, glue, và phần **độc quyền ASTL** (ISAL, SSE, Metal) chưa có sẵn.

### Bản đồ thư viện theo tầng

| Tầng | Dùng thư viện | Tránh tự viết |
|------|----------------|---------------|
| Tải corpus | [`datasets`](https://huggingface.co/docs/datasets), `huggingface_hub` | Crawler riêng |
| Tokenize | [`transformers`](https://huggingface.co/docs/transformers) `AutoTokenizer` | BPE từ đầu |
| Embedding | `transformers` / `torch.nn.Embedding` | — |
| Spike encoding | [**snnTorch** `spikegen`](https://snntorch.readthedocs.io/en/latest/snntorch.spikegen.html) (`rate`, `latency`) | Rate/TTFS thủ công *(pipeline 1B dùng rate tự viết — có thể chuyển dần)* |
| SNN layers + surrogate | [**snnTorch**](https://snntorch.readthedocs.io/) (`snn.Leaky`, `snn.Synaptic`, BPTT) | LIF + atan gradient từ đầu |
| Train loop (PoC) | **PyTorch** (`DataLoader`, `Adam`, MPS/CUDA) | Framework train riêng |
| Metrics / eval | `torchmetrics` hoặc `sklearn` (tuỳ task) | — |
| Config | YAML + `pyproject.toml` | — |
| ISAL / GAB / DSL / SSE | Tự implement (Plan 3+) | — |
| Zero-copy Mac scale | MLX / Metal (Plan 3C+, sau khi thuật toán ổn) | — |

### Stack pre-train giai đoạn 1 (Plan 2)

Theo [`idea.md`](idea.md) §5 và [`plan.md`](plan.md) Bước 2:

- **Chính:** PyTorch + **snnTorch** (surrogate gradient, BPTT đã được kiểm chứng).
- **MLX:** Hoãn tới khi cần tối ưu Unified Memory / kernel tùy chỉnh (Plan 3C), không viết LIF/surrogate MLX thủ công cho PoC.

### Khi nào được phép tự viết

1. Thành phần **ASTL** chưa có trong ecosystem (TCD-Graph, metabolic credits, Thalamic gate tích hợp ISAL).
2. Glue mỏng: CLI, manifest, migrate schema, `SpikeDataset` đọc shard nội bộ.
3. Thư viện quá nặng / không khớp license — ghi rõ lý do trong plan tương ứng.

### Cài đặt theo nhóm công việc

```bash
pip install -e .              # data pipeline (datasets, transformers, torch)
pip install -e ".[train]"     # Plan 2: snnTorch + train
pip install -e ".[dev]"       # ruff, pytest
```
