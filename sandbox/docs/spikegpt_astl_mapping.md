# SpikeGPT ↔ ASTL (ý tưởng dự án)

Tài liệu mapping giữa [SpikeGPT](https://github.com/ridgerchu/SpikeGPT) (sandbox) và [`docs/idea.md`](../../docs/idea.md) (ASTL / Spiking LLM).

## Tóm tắt SpikeGPT

| Thành phần | Mô tả |
|------------|--------|
| Backbone | RWKV (TimeMix + ChannelMix), O(T) theo chiều dài chuỗi |
| Spiking | SpikingJelly LIF sau attention và FFN |
| Scale mặc định | L18, D768, ctx 1024, ~216M params (OpenWebText) |
| Inference | `RWKV_RNN` — stateful, từng token (phù hợp streaming) |
| Pretrain | Gradient + surrogate (ATan), checkpoint `.pth` |

## So sánh với ASTL

| Khía cạnh | SpikeGPT | ASTL (mục tiêu) |
|-----------|----------|-----------------|
| Bộ nhớ hoạt động | Dense state RWKV per layer | ISAL: GAB + DSL + TCD-Graph (thưa) |
| Attention | RWKV linear mix | Không Transformer O(N²); đồ thị xung cục bộ |
| Học online | Không (chỉ infer checkpoint) | SSE + Predictive Coding, không gradient |
| Scale | 216M đã train | Hướng 7B+ |
| Hardware | CUDA train; CPU RNN infer | Unified Memory, zero-copy Mac |
| Depth PoC sandbox | **6 lớp** (prune từ 18) | Block stack thử nghiệm trước khi custom SNN |

## Bài học có thể mang sang ASTL

1. **Spike sau khối tính toán** — SpikeGPT đặt LIF sau att và FFN; tương tự “biến activation thành xung” trong pipeline data.
2. **RWKV / linear recurrence** — Giảm chi phí context so với full attention; có thể tham khảo cho “xa lộ” ngữ nghĩa giai đoạn 1 (khác TCD-Graph dài hạn).
3. **Stateful inference** — RNN hidden state gợi ý triển khai online từng bước thời gian, khớp DSL theo timestep.
4. **Depth pruning** — Sandbox 6 lớp không train: đo tradeoff latency/chất lượng trước khi thiết kế stack ASTL nhỏ.

## Việc **không** copy trực tiếp

- Checkpoint SpikeGPT **không** gắn ISAL/SSE; cần pretrain riêng rồi ngắt gradient (hybrid pipeline).
- CUDA WKV kernel không chạy trên Mac — ASTL PoC trên Mac dùng snnTorch/MLX khác đường infer.
- Pruned 6L chỉ là **weight surgery** — không thay thế train ASTL.

## Bước tiếp theo gợi ý

1. Hoàn tất Plan 2A (snnTorch smoke) trên data SST-2 của repo chính.
2. Dùng sandbox 6L SpikeGPT làm **baseline SNN-LM** (latency, text quality log).
3. Thiết kế block ASTL nhỏ (6 layer tương đương) với E/I + sparse ledger — Plan 3A.
