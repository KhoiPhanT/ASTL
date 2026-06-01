# Hướng dẫn các Chỉ số Log Huấn luyện (Training Log Metrics Guide)

Dự án **ASTL (Asynchronous Spatiotemporal Ledger)** sử dụng kiến trúc Mạng nơ-ron Gai (Spiking Neural Network - SNN) kết hợp với Cơ chế điều hòa sinh học (Homeostatic Control), Ức chế cục bộ (Local Inhibition) và Động học Thalamocortical (TCD Graph). 

Khi chạy huấn luyện chưng cất tri thức (Knowledge Distillation), log hiển thị chi tiết trạng thái hoạt động của mô hình thông qua nhiều chỉ số sinh học và toán học. Dưới đây là ý nghĩa chi tiết của từng chỉ số và cách đánh giá xem mô hình có đang chạy tốt hay không.

---

## 1. Dòng Step Chính (Main Step Log)
Dòng này hiển thị thông tin tổng quan về quá trình huấn luyện tại step hiện tại.

**Ví dụ:**
```text
Step   110/5600 (Ep 110) | Phase: gentle_start         | Ctx:  64 | Lr: 2.310e-05 | Loss: 11.7449 [CE: 10.4590 | KL: 34.9054 | FReg: 0.0636/0.0636/0.0000] | 4.60s/seq | ETA 8.8h
```

### Chi tiết chỉ số:
*   **Step X/Y**: Tiến trình huấn luyện hiện tại (Step X) trên tổng số step dự kiến (Y).
*   **Ep Z**: Epoch hiện tại.
*   **Phase**: Giai đoạn huấn luyện hiện tại trong Bio-Curriculum:
    *   `gentle_start`: Giai đoạn khởi đầu, context length ngắn (64), learning rate tăng dần (warm-up).
    *   `context_readaptation`: Giai đoạn chuyển tiếp, tăng context length lên trung bình (128), learning rate được điều chỉnh lại để thích nghi.
    *   `maturation`: Giai đoạn hoàn thiện, context length đạt tối đa (256), learning rate phân rã theo cosine decay.
*   **Ctx**: Context length (độ dài ngữ cảnh) của sequence đang huấn luyện.
*   **Lr**: Học suất (learning rate) hiện tại. Giá trị này bằng `Base_LR * Lr-Multiplier` (được điều chỉnh bởi bộ điều hòa Homeostasis).
*   **Loss**: Tổng loss huấn luyện, bằng: $\alpha \times \text{KL} \times T^2 + (1-\alpha) \times \text{CE} + \text{FReg}$.
*   **CE (Cross-Entropy)**: Loss đo lường khả năng dự đoán từ tiếp theo của Student so với nhãn cứng (hard targets).
*   **KL (Kullback-Leibler)**: Loss chưng cất đo sự khác biệt phân phối xác suất giữa Student và Teacher (SpikeGPT).
*   **FReg (Firing Regularization)**: Phạt nơ-ron nếu tần suất bắn xung nằm ngoài khoảng lý tưởng. Định dạng: `FReg: Total / Low / High`
    *   `Total`: Tổng loss phạt tần suất bắn xung.
    *   `Low`: Phạt khi nơ-ron quá lười bắn (dưới ngưỡng tối thiểu, tránh hiện tượng nơ-ron chết - dead neurons).
    *   `High`: Phạt khi nơ-ron bắn quá nhiều (vượt ngưỡng tối đa, tránh hiện tượng quá nhiệt - overheating).
*   **s/seq**: Thời gian xử lý trung bình cho một chuỗi (giây).
*   **ETA**: Thời gian dự kiến hoàn thành huấn luyện.

### Như thế nào là tốt?
*   **CE & KL Loss**: Cần giảm dần một cách mượt mà theo thời gian. 
    *   CE ban đầu khoảng `10.0 - 11.5`, mục tiêu giảm xuống dưới `8.5 - 7.5` là rất tốt.
    *   KL ban đầu khoảng `34.0 - 35.0`, mục tiêu giảm xuống dưới `31.0 - 29.0`.
*   **FReg Loss**: Càng nhỏ càng tốt, lý tưởng là **`< 0.05`** và tiếp tục giảm về **`< 0.01`**. Nếu FReg cao, tức là mô hình đang phải chịu hình phạt nặng do nơ-ron bắn quá ít hoặc quá nhiều.

---

## 2. Dòng Tần Suất Bắn Xung (⚡ Spikes Line)
Hiển thị tỷ lệ nơ-ron bắn xung (spiking activity) trung bình trên từng layer.

**Ví dụ:**
```text
⚡ Spikes | Att:  1.15%  1.15%  0.78%  0.67%  0.45%  0.35% | Ffn:  1.12%  1.07%  1.02%  0.93%  0.88%  0.79%
```

### Chi tiết chỉ số:
*   **Att**: Tỷ lệ phần trăm nơ-ron bắn xung trung bình tại block Attention của mỗi layer (từ layer 0 đến layer 5).
*   **Ffn**: Tỷ lệ phần trăm nơ-ron bắn xung trung bình tại block Feedforward Network (FFN) của mỗi layer.

### Như thế nào là tốt?
*   Kiến trúc SNN hướng tới tính thưa (sparsity) cao để tiết kiệm năng lượng.
*   **Tỷ lệ lý tưởng:**
    *   **Attention (Att)**: Nên duy trì trong khoảng **`8.0% - 15.0%`**.
    *   **FFN (Ffn)**: Nên duy trì trong khoảng **`10.0% - 17.0%`**.
*   **Cảnh báo:**
    *   Tỷ lệ **`< 5%`**: Quá thưa, các lớp có nguy cơ bị "chết", không truyền tải đủ thông tin (cần giảm ngưỡng threshold hoặc giảm phạt FReg_low).
    *   Tỷ lệ **`> 20%`**: Quá dày, mô hình mất tính thưa, tốn năng lượng và dễ gây mất ổn định gradient (cần tăng ngưỡng threshold hoặc tăng phạt FReg_high).

---

## 3. Dòng Điều Hòa Sinh Học (🧠 Homeo Line)
Theo dõi trạng thái của bộ điều hòa sinh học vòng lặp kín (Closed-loop Homeostatic Controller). Cơ chế này giám sát tần suất bắn xung để tự động điều chỉnh learning rate và ngưỡng kích hoạt nhằm bảo vệ mô hình khỏi hiện tượng "quá nhiệt" hoặc "đóng băng".

**Ví dụ:**
```text
🧠 Homeo  | Status: normal     | Lr-Mult: 1.00 | Max-Act:  1.15% | Deep-FFN:  0.88% | Global:  0.86% | Growth:  0.55% | Cooldown: 0
```

### Chi tiết chỉ số:
*   **Status**: Trạng thái hiện tại của bộ điều hòa:
    *   `normal`: Mọi thứ ổn định. Lr-Mult giữ nguyên ở `1.00`.
    *   `warning`: Xuất hiện nơ-ron bắn hơi cao hoặc tốc độ tăng trưởng nhanh. Lr-Mult giảm xuống `0.50`.
    *   `damping`: Hoạt động bắn xung tăng cao. Lr-Mult bị siết xuống `0.25`.
    *   `cooldown`: Giai đoạn hồi sức sau khi gặp trạng thái khẩn cấp. Lr-Mult giữ ở mức thấp `0.10`.
    *   `emergency_skip`: Hoạt động bắn xung vượt quá mức nguy hiểm. Mô hình sẽ **bỏ qua cập nhật trọng số** của step này (`skip_update = True`) để tránh nổ gradient.
    *   `hard_stop`: Dừng cuộc chạy huấn luyện ngay lập tức để bảo vệ mô hình do hoạt động bắn xung ở mức nguy hiểm liên tục nhiều bước hoặc các lớp FFN sâu bị mất kiểm soát.
*   **Lr-Mult**: Hệ số nhân learning rate tự thích ứng (từ `0.0` đến `1.0`).
*   **Max-Act**: Tần suất bắn xung lớn nhất ghi nhận được trong số tất cả các lớp.
*   **Deep-FFN**: Tần suất bắn xung cao nhất tại các lớp FFN sâu (thường là 2 layer cuối). Các lớp sâu này rất dễ bị mất kiểm soát về tần suất bắn xung.
*   **Global**: Tần suất bắn xung trung bình toàn cục của cả mô hình.
*   **Growth**: Độ tăng trưởng (tốc độ thay đổi) lớn nhất của tần suất bắn xung so với Exponential Moving Average (EMA) trước đó.
*   **Cooldown**: Số step còn lại trong trạng thái cooldown để hồi phục độ ổn định.

### Như thế nào là tốt?
*   Trạng thái **`normal`** chiếm chủ yếu (từ 85% trở lên số step chạy).
*   Thỉnh thoảng chuyển sang `warning` hoặc `damping` là bình thường khi mô hình tiếp cận dữ liệu mới hoặc đổi ngữ cảnh dài hơn.
*   **`Lr-Mult`** duy trì gần mức **`1.00`**.
*   **`Growth`** nhỏ hơn **`1.5%`**. Nếu `Growth > 2.5%`, mô hình đang phát triển xung đột ngột, dễ mất kiểm soát.
*   **Cảnh báo:** Nếu liên tục thấy `emergency_skip` hoặc bị `hard_stop`, bạn cần hạ `lr_peak` trong cấu hình hoặc kiểm tra lại trọng số khởi tạo.

---

## 4. Dòng Ức Chế Cục Bộ (🧩 Local Line)
Cơ chế ức chế cục bộ điều chỉnh động ngưỡng bắn xung của từng nhóm nơ-ron nhằm đảm bảo tính thưa và ngăn chặn các nơ-ron chiếm ưu thế quá mức. Chỉ xuất hiện khi `local_inhibition.enabled: true`.

**Ví dụ:**
```text
🧩 Local  | OffMax A/F: 0.049/0.089 | OffMean A/F: 0.001/0.002 | TraceMax A/F: 11.14%/25.33%
```

### Chi tiết chỉ số:
*   **OffMax A/F**: Độ lệch ngưỡng kích hoạt tối đa (Offset Max) tự thích ứng được áp dụng cho Attention (A) và FFN (F). Chỉ số này tăng lên để chặn các nơ-ron bắn quá nhiều.
*   **OffMean A/F**: Độ lệch ngưỡng kích hoạt trung bình (Offset Mean) tự thích ứng của Attention và FFN.
*   **TraceMax A/F**: Giá trị vết hoạt động (Activity Trace) tối đa của Attention và FFN.

### Như thế nào là tốt?
*   **OffMax A/F**: Nằm dưới giới hạn cấu hình (ví dụ: `max_threshold_offset_att: 0.30` và `max_threshold_offset_ffn: 0.28`). Nó không nên bị kịch trần liên tục.
*   **OffMean A/F**: Nhỏ (ví dụ `< 0.05`). Điều này chứng tỏ phần lớn các nơ-ron đều hoạt động ổn định và không cần tăng ngưỡng lên quá nhiều.
*   **TraceMax A/F**: Nên duy trì ổn định, phản ánh đúng hoạt động bắn xung của mô hình mà không có hiện tượng tích tụ vô hạn.

---

## 5. Dòng Cân Bằng E/I (🧩 E/I Line)
Giám sát cân bằng giữa Tế bào kích thích (Excitation) và Tế bào ức chế (Inhibition). Chỉ xuất hiện khi `local_inhibition.enabled: true`.

**Ví dụ:**
```text
🧩 E/I    | InhTrace A/F: 11.14%/25.33% | TraceMean A/F: 2.87%/7.88% | Fatigue A/F: 3.23%/6.83% | Exc/Inh A: 7.69%/16.67% | Exc/Inh F: 26.92%/66.67%
```

### Chi tiết chỉ số:
*   **InhTrace A/F**: Cường độ tối đa của vết ức chế ngược (Inhibitory Trace) tại Attention (A) và FFN (F).
*   **TraceMean A/F**: Giá trị trung bình của vết hoạt động nơ-ron.
*   **Fatigue A/F**: Mức độ mỏi tối đa (Fatigue Trace / Phân rã trơ của nơ-ron). Khi nơ-ron bắn quá nhiều liên tục, mức mỏi tăng lên làm tăng ngưỡng kích hoạt để bắt nơ-ron nghỉ ngơi.
*   **Exc/Inh A**: Tỷ lệ kích hoạt giữa nhóm tế bào Kích thích / Ức chế trong Attention.
*   **Exc/Inh F**: Tỷ lệ kích hoạt giữa nhóm tế bào Kích thích / Ức chế trong FFN.

### Như thế nào là tốt?
*   **Exc/Inh**: Sự cân bằng kích thích/ức chế sinh học là chìa khóa để giữ mạng ổn định. Tỷ lệ này không nên bị lệch hẳn về một phía (ví dụ 100% Kích thích hoặc 100% Ức chế).
*   **Fatigue A/F**: Nên duy trì ở mức vừa phải (thường dưới `15%`). Nếu Fatigue vọt lên quá cao (>30%), chứng tỏ nơ-ron bị ép bắn liên tục và mất khả năng phản hồi thông tin.

---

## 6. Dòng Thalamocortical Dynamics (🗺️ TCD Line)
TCD-Graph là một cấu trúc đồ thị định hướng thời gian thưa lưu trữ liên kết giữa các nơ-ron kích hoạt đồng thời. Đồ thị này phát ra các tín hiệu điều khiển ngược lên SNN để tạo bộ nhớ đệm và định tuyến động. Chỉ xuất hiện khi `tcd_map.enabled: true`.

**Ví dụ:**
```text
🗺️  TCD    | Edges: 90984 | Events: 1152 | ProfileMax: 26.56% | Mem≈2.1MB | Edge μ/max: 0.004/0.039 | Assoc μ/max: 0.019/0.118 | Fatigue/Inhib: 15.13%/30.62% | Bias/Relief: 0.141/0.002 | Scale: 0.71-1.00
```

### Chi tiết chỉ số:
*   **Edges**: Số lượng cạnh (liên kết co-activation) hiện có trong đồ thị TCD.
*   **Events**: Số lượng sự kiện bắn xung mạnh được đồ thị ghi nhận ở step hiện tại.
*   **Mem**: Dung lượng bộ nhớ RAM CPU ước tính dùng để lưu trữ đồ thị (đơn vị MB).
*   **Edge μ/max**: Trọng số liên kết trung bình / tối đa giữa các nơ-ron trong đồ thị (khoảng từ `0.0` đến `1.0`).
*   **Assoc μ/max**: Lực liên tưởng (Association Drive) trung bình / tối đa truyền qua đồ thị.
*   **Fatigue/Inhib**: Giá trị mỏi và ức chế tối đa trong TCD Graph.
*   **Bias/Relief**: Độ lệch ngưỡng kích hoạt tối đa (Bias - nâng ngưỡng để giảm hoạt động) và độ giảm ngưỡng tối đa (Relief - hạ ngưỡng đối với nơ-ron ít bắn).
*   **Scale**: Khoảng hệ số nhân điều chỉnh (Residual Scale) tác động lên các đường truyền tắt (residual pathways).

### Như thế nào là tốt?
*   **Edges**: Ban đầu số cạnh sẽ tăng nhanh (học liên kết), sau đó tiệm cận một mức ổn định do cơ chế cắt tỉa (pruning) kích hoạt. Mức ổn định lý tưởng phụ thuộc vào quy mô mô hình (thường từ `50,000` đến `200,000` cạnh).
*   **Mem**: Cần giữ ổn định (dưới **`5.0 MB`** đối với cấu hình nơ-ron hiện tại) nhờ cơ chế pruning liên tục. Nếu Mem tăng liên tục không điểm dừng, đồ thị đang bị rò rỉ bộ nhớ hoặc pruning quá yếu.
*   **Scale**: Hệ số scale hoạt động tốt nhất trong khoảng **`0.60 - 1.10`**.

---

## 7. Dòng Tuyển Chọn Neuron (🗺️ Width Line)
Theo dõi cơ chế chọn lọc neuron động (Width Expansion / Dynamic Selection) để phân bổ năng lượng hiệu quả.

**Ví dụ:**
```text
🗺️  Width  | Sel S/C/A/E: 192/96/57/38 | ColCover: 68.20% | ColUse μ/max: 0.012/0.155 | Bon/Pen S/N/F: 0.082/0.045/0.023
```

### Chi tiết chỉ số:
*   **Sel S/C/A/E**: Số lượng nơ-ron được chọn từ mỗi nhóm:
    *   `S` (Specialist - Tế bào chuyên biệt): Nạp từ vết bắn xung đã định hình.
    *   `C` (Cold - Tế bào lạnh): Nơ-ron ít hoạt động được đưa vào để khám phá học tập.
    *   `A` (Association - Tế bào liên tưởng): Chọn qua các liên kết mạnh trên TCD Graph.
    *   `E` (Explore - Tế bào khám phá): Chọn ngẫu nhiên hoặc dựa trên tính mới (novelty) để tăng khả năng học rộng.
*   **ColCover**: Tỷ lệ bao phủ cột (Column Coverage) thể hiện độ rộng phân bổ hoạt động trong chiều ẩn của mô hình.
*   **ColUse μ/max**: Tần suất sử dụng các cột (Column Usage).
*   **Bon/Pen S/N/F**: Giá trị thưởng/phạt cao nhất được áp dụng: thưởng Chuyên biệt (Specialist Bonus - S), thưởng Tính mới (Novelty Bonus - N), phạt Mỏi (Fatigue Penalty - F).

### Như thế nào là tốt?
*   Tỷ lệ nơ-ron được chọn nên tuân thủ tương đối quota phân bổ trong cấu hình (ví dụ: Specialist chiếm đa số để khai thác tri thức cũ, Cold và Explore chiếm tỷ lệ nhỏ để liên tục học cái mới).
*   **ColCover**: Nên ổn định quanh mục tiêu cấu hình (ví dụ: `target_column_coverage: 0.65` tức là khoảng **`65%`**).

---

## 8. Dòng Tập Hợp Liên Kết (🗺️ Assem Line)
Đo lường sự hình thành các tập hợp nơ-ron liên kết chặt chẽ (Dynamic Assemblies) tương đương với các khối kiến thức thưa.

**Ví dụ:**
```text
🗺️  Assem  | Count/Active: 72/3 | Memberships: 288 | PerComp: 12/16 | Drive μ/max: 0.015/0.180 | OverlapMax: 0.120 | New/Match/Weak/Exp/Prune: 2/1/0/0/1
```

### Chi tiết chỉ số:
*   **Count/Active**: Tổng số tập hợp nơ-ron đang được duy trì / Số lượng tập hợp kích hoạt đồng thời ở step hiện tại.
*   **Memberships**: Tổng số lượng nơ-ron tham gia vào ít nhất một tập hợp.
*   **PerComp**: Số lượng tập hợp tối thiểu / tối đa trên một thành phần mạng.
*   **Drive μ/max**: Lực kích hoạt trung bình / tối đa của các tập hợp.
*   **OverlapMax**: Mức độ chồng chéo lớn nhất giữa các tập hợp nơ-ron.
*   **New/Match/Weak/Exp/Prune**: Số tập hợp vừa được tạo mới / trùng khớp / yếu đi / hết hạn / bị cắt tỉa trong step này.

### Như thế nào là tốt?
*   **Count (Số tập hợp)**: Nên duy trì trong phạm vi cấu hình (ví dụ: từ `min_assemblies_per_component: 48` đến `max_assemblies_per_component: 128`).
*   **OverlapMax**: Không nên quá cao (dưới `0.40`), đảm bảo các tập hợp đại diện cho các đặc trưng kiến thức độc lập khác nhau.

---

## 9. Đánh Giá Chất Lượng Huấn Luyện Qua Kiểm Tra Validation
Sau mỗi `eval_every` step, log sẽ in thông số kiểm tra tập validation:

**Ví dụ:**
```text
  → Val[wikitext103_val] loss=7.6771, PPL=2158.3
  → Val[wikitext103_test_probe] loss=7.5795, PPL=1957.7
  🏆 New best! Saved best checkpoint.
```

### Chi tiết chỉ số:
*   **Val loss**: Trực tiếp là Cross-Entropy loss trên tập validation.
*   **PPL (Perplexity)**: Độ bối rối của mô hình, được tính bằng $e^{\text{val\_loss}}$. PPL phản ánh mô hình có khả năng sinh văn bản tự nhiên tốt hay không.

### Như thế nào là tốt?
*   **Val loss** và **PPL** phải giảm liên tục qua các chu kỳ eval.
*   Giá trị khởi đầu của PPL trên các mô hình SNN lớn thường rất cao (>8000). Sau quá trình huấn luyện, PPL giảm xuống mức **`50.0 - 200.0`** là mô hình đã học thành công và có chất lượng ngôn ngữ tốt.
*   Nếu Val loss tăng hoặc đi ngang trong khi Train loss giảm mạnh, mô hình đang bị quá khớp (overfitting) hoặc nơ-ron bị suy thoái.

---

## Tóm tắt bảng tra cứu nhanh độ khỏe mạnh của mô hình

| Chỉ số | Khoảng giá trị tốt | Dấu hiệu bất thường | Hướng xử lý |
| :--- | :--- | :--- | :--- |
| **FReg Loss** | $< 0.05$ (càng gần $0.0$ càng tốt) | $> 0.15$ | Tăng trọng số phạt `firing_regularization.weight` hoặc điều chỉnh ngưỡng cơ bản `v_threshold_base` |
| **Spikes Att** | $8.0\% - 15.0\%$ | $< 5.0\%$ (quá thưa/chết) hoặc $> 22.0\%$ (quá nhiệt) | Thay đổi `spike_gain_att` hoặc điều chỉnh các tham số homeostasis |
| **Spikes Ffn** | $10.0\% - 17.0\%$ | $< 5.0\%$ hoặc $> 24.0\%$ | Tương tự đối với FFN |
| **Homeo Status**| Chủ yếu là `normal` | Liên tục `emergency_skip` hoặc bị `hard_stop` | Hạ `lr_peak`, giảm học suất khởi điểm hoặc tăng ngưỡng điện thế kích hoạt |
| **Growth** | $< 1.5\%$ | $> 2.5\%$ liên tục | Tăng hệ số giảm chấn `damping` trong cấu hình homeostasis |
| **TCD Mem** | Giữ ổn định (ví dụ $< 5.0 \text{ MB}$) | Tăng liên tục không dừng | Kiểm tra lại cơ chế pruning của TCD Graph |
| **PPL (Perplexity)**| Giảm từ $>8000$ về dưới $200.0$ | Không giảm hoặc vọt lên cực đại | Quá trình học bị phân kỳ, cần hạ LR hoặc kiểm tra lại sự cân bằng E/I |
