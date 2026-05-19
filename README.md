# spike_llm

Nghiên cứu **Spiking LLM (ASTL)** — pre-train có gradient (SNN + surrogate), sau đó học online bằng predictive coding.

- Ý tưởng kiến trúc: [`docs/idea.md`](docs/idea.md)
- Lộ trình thực thi: [`docs/plan.md`](docs/plan.md)
- Mini-plan từng giai đoạn: [`docs/plans/README.md`](docs/plans/README.md)
- Quy ước (ưu tiên thư viện): [`docs/conventions.md`](docs/conventions.md)
- Tiến độ: [`docs/progress.md`](docs/progress.md)
- Quy ước dữ liệu: [`docs/data_pipeline.md`](docs/data_pipeline.md)

## Bắt đầu nhanh

```bash
make install
make data-fetch      # corpus PoC → data/raw/
make data-prepare    # migrate-raw + tokenize + encode (shard v1.1)
make data-verify-all
```

CLI:

```bash
spike-llm data fetch --config configs/data/poc.yaml
spike-llm data prepare
spike-llm data verify
```
