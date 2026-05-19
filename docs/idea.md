# BẢN THIẾT KẾ KIẾN TRÚC NGHIÊN CỨU CHUYÊN SÂU

## Hệ Sinh Thái Khớp Thần Kinh Thưa trên Nền tảng Bộ nhớ Đồng nhất (Unified Memory)

### Mã dự án đề xuất: Asynchronous Spatiotemporal Ledger (ASTL) / Spiking LLM Architecture

Tài liệu này hệ thống hóa toàn bộ ý tưởng đột phá về một mô hình mạng nơ-ron xung (SNN) quy mô lớn (định hướng 3.6B+), vận hành dựa trên cơ chế tự tổ chức không Gradient (Gradient-Free), tối ưu hóa cấu trúc dữ liệu thưa trực tiếp trên kiến trúc phần cứng Bộ nhớ đồng nhất (Unified Memory).

---

## 1. Triết lý Thiết kế & Tuyên bố Bài toán

Các mô hình Large Language Model (LLM) hiện đại (Transformer) dựa trên toán học Gradient (Lan truyền ngược) đang đối mặt với "bức tường Von Neumann": chi phí bộ nhớ tỉ lệ thuận với bình phương độ dài ngữ cảnh ($O(N^2)$), ngốn RAM cục bộ để lưu đồ thị tính toán (Computation Graph) và mất khả năng học online thời gian thực (Continuous Online Learning).

Dự án này rẽ hướng sang một paradigm hoàn toàn mới: **Xem cấu trúc tri thức là các quỹ đạo xung thưa (Spatiotemporal Spiking Trajectories) tự tiến hóa trong một không gian kinh tế phi tập trung.** Hệ thống tận dụng tối đa năng lực xử lý logic của CPU và tính toán song song thưa của GPU trên cùng một bể bộ nhớ đồng nhất để triệt tiêu độ trễ truyền tải phần cứng (Zero-Copy Transfer).

---

## 2. Cấu trúc Dữ liệu Cốt lõi: Bản đồ Chỉ mục Ngược của Xung (Inverted Spike Activation Ledger - ISAL)

Để theo dõi hành vi của 7 tỷ nơ-ron mà không làm tràn bộ nhớ, hệ thống từ bỏ ma trận dày (Dense Tensor), thay thế bằng kiến trúc quản lý bộ nhớ 3 tầng phân cấp trực tiếp trên RAM:

### Tầng 1: Global Activation Bitset (GAB)

* **Bản chất:** Một mảng bit (Mã nhị phân $0$ và $1$) đại diện cho trạng thái bắn xung của toàn bộ $N$ nơ-ron trong mạng tại timestep $t$ hiện tại.
* **Chi phí lưu trữ:** Với $N = 7 \times 10^9$, cấu trúc này chỉ chiếm:

$$\text{Dung lượng RAM} = \frac{7 \times 10^9 \text{ bits}}{8 \times 10^6} \approx 875 \text{ MB}$$


* **Chức năng:** Bộ lọc thô (O(1)) tốc độ cao cho phép CPU kiểm tra trạng thái kích hoạt của bất kỳ nơ-ron nào.

### Tầng 2: Dynamic Spike List (DSL)

* **Bản chất:** Một mảng động chứa ID (địa chỉ số nguyên) của các nơ-ron có bit kích hoạt bằng $1$ tại Tầng 1.
* **Đặc tính thưa:** Hệ động lực học bắt buộc tỷ lệ nơ-ron hoạt động ổn định ở mức tỷ lệ thưa $s \le 1\% - 2\%$. Số lượng phần tử cần xử lý thực tế lúc này chỉ là $K = s \times N \approx 70 \times 10^6$ nơ-ron.
* **Chức năng:** Thu hẹp không gian tính toán từ toàn cục (7B) về cục bộ (vài chục triệu nơ-ron hoạt động).

### Tầng 3: Time-shifted Co-activation Directed Graph (TCD-Graph)

* **Bản chất:** Một cấu trúc đồ thị kề thưa (Adjacency List) hoặc Bảng băm thưa (Sparse Hash Table) lưu trữ lịch sử kích hoạt trùng phùng có dịch chuyển thời gian ($\Delta t$).
* **Cấu trúc một bản ghi (Edge):**

$$\text{Record}_{ij} = \langle \text{ID}_{\text{pre}}, \text{ID}_{\text{post}}, \Delta t \rangle$$


* **Chức năng:** Đóng vai trò là "Sổ cái nhân quả". CPU liên tục cập nhật trọng số của đồ thị này bằng cách lấy tích Descartes của mảng `DSL` ở timestep hiện tại với mảng `DSL` ở các timestep quá khứ gần ($t-1, t-2, \dots, t-\tau$).

---

## 3. Thuật toán Học tập Cục bộ: Kinh tế Khớp Thần Kinh Thưa (Sparse Synaptic Economy - SSE)

Mô hình loại bỏ hoàn toàn việc truyền ngược sai số toàn cục. Quá trình học tập được chuyển hóa thành bài toán tối ưu hóa lợi ích kinh tế vi mô tại chỗ của từng nơ-ron riêng biệt.

### Cơ chế Tiền tệ hóa Hệ thống (Metabolic Credits)

* Mỗi nơ-ron $j$ sở hữu một ví tiền tích lũy năng lượng $E_j(t)$.
* **Chi phí (Metabolic Cost - $C_j$):** Mỗi khi nơ-ron bắn một xung nhị phân, nó phải tiêu hao một lượng tín dụng cố định $\gamma$.
* **Doanh thu (Revenue - $R_j$):** Khi nơ-ron $j$ bắn xung và đóng góp chính xác vào việc giúp nơ-ron lớp sau (hoặc Head đầu ra) dự đoán đúng token, nơ-ron lớp sau sẽ chuyển khoản ngược lại một lượng tín dụng $\text{Credit}_{k \rightarrow j}$.

### Hàm Hữu dụng & Quy tắc Cập nhật Trọng số

Mỗi nơ-ron độc lập tối ưu hóa hàm hữu dụng:

$$U_j(t) = R_j(t) - C_j(t)$$

Quy tắc cập nhật ma trận liên kết thời gian giữa nơ-ron trước ($i$) và nơ-ron sau ($j$) được định nghĩa dựa trên sự chênh lệch trạng thái hai pha (Contrastive Hebbian Learning kết hợp với STDP dịch thời gian):

$$\Delta W_{ij} = \eta \cdot \left[ \left( x_i^+(t-\Delta t) \cdot x_j^+(t) \right) - \left( x_i^-(t-\Delta t) \cdot x_j^-(t) \right) \right]$$

*Trong đó:*

* $+$ đại diện cho Pha Ràng buộc (Clamped/Positive Phase): Khi đầu ra bị ép bằng đáp án đúng, dòng tiền Credits dội ngược làm thay đổi quỹ đạo nhịp bắn lý tưởng.
* $-$ đại diện cho Pha Tự do (Free/Negative Phase): Khi mạng tự dự đoán theo bản năng.
* $\Delta t$ là khoảng trễ thời gian vật lý của xung truyền giữa hai nơ-ron.

---

## 4. Cơ chế Ổn định Hệ động lực: Cân bằng Nội môi (Homeostasis)

Để ngăn chặn thảm họa bùng nổ thông tin (Bão xung gây tràn bộ nhớ) hoặc tắt lịm tín hiệu trong mạng hồi quy 7B, hệ thống áp dụng bộ ba cơ chế điều hòa:

### 1. Cấu hình Cấu trúc Cứng (E/I Balance)

Mạng lưới được phân chia theo tỷ lệ vàng sinh học: **80% nơ-ron kích thích (Excitatory) và 20% nơ-ron ức chế (Inhibitory)**. Cơ chế ức chế bao quanh (Lateral Inhibition) đảm bảo các cụm nơ-ron cạnh tranh khốc liệt, chỉ cho phép cụm chiến thắng duy nhất (Winner-Take-All) được phép ghi lại dấu vết trên RAM.

### 2. Ngưỡng thích ứng nơ-ron ALIF (Adaptive LIF)

Mỗi nơ-ron được mô phỏng bằng phương trình điện thế màng thích ứng. Khi một nơ-ron bắn xung liên tục, ngưỡng kích hoạt $V_{th}(t)$ của nó tự động bị đẩy lên cao, ép nó phải rơi vào trạng thái "mệt mỏi" và nhường không gian cho nơ-ron khác:

$$\tau_{\rho} \frac{d\rho(t)}{dt} = -\rho(t) + \beta \cdot S(t)$$

$$V_{th}(t) = V_{th0} + \rho(t)$$

*Trong đó $\rho(t)$ là lượng ngưỡng tăng thêm, $\tau_{\rho}$ là hằng số thời gian hạ nhiệt, và $S(t) \in \{0, 1\}$ là trạng thái xung.*

### 3. Ngưỡng cắt an toàn bộ nhớ (Global Inhibition Ceiling)

Cài đặt một hàm kiểm soát phần cứng trực tiếp trong vòng lặp:
Nếu $|DSL| > 0.02 \times N$ (số lượng nơ-ron kích hoạt vượt quá 2%), hệ thống tự động kích hoạt một hệ số ức chế toàn cục tỷ lệ thuận với độ phình của mảng nhằm dập tắt các xung điện yếu, bảo vệ RAM khỏi hiện tượng bùng nổ tổ hợp (Index Flooding).

---

## 5. Lộ trình Triển khai Thực nghiệm Lai (Hybrid Execution Pipeline)

Để giải quyết bài toán scale lớn một cách thực dụng trên phần cứng hiện đại, dự án phân rã quá trình huấn luyện thành 2 giai đoạn:

```
[ GIAI ĐOẠN 1: PRE-TRAINING ]
Dữ liệu lớn ---> PyTorch + Surrogate Gradients ---> Xây dựng khung xa lộ ngữ nghĩa 7B (Hố hút Attractor)
                                                                 |
                                                                 v Ngắt Gradient hoàn toàn
[ GIAI ĐOẠN 2: ONLINE INFERENCE & ADAPTATION ]
Dữ liệu mới ---> CPU/GPU Unified Memory ---> Thuật toán Thưa ISAL + Học cục bộ SSE (Micro-giây)

```

1. **Giai đoạn 1 (Toán học xây nền):** Sử dụng **Surrogate Gradients** và thuật toán Lan truyền ngược cắt đoạn (Truncated BPTT) trên PyTorch để huấn luyện mô hình nền tảng cấu trúc thưa. Mục tiêu: Ép mạng tạo ra các phân vùng ý niệm tổng quát và các "hố hút trọng lực" (Attractor Basins) chuẩn xác về mặt cấu trúc ngôn ngữ.
2. **Giai đoạn 2 (Sinh học thích ứng):** Khi triển khai thực tế, **ngắt hoàn toàn đồ thị Gradient**. Khi mô hình tiếp nhận thông tin mới từ người dùng, hệ thống kích hoạt cấu trúc đồ thị `ISAL` và thuật toán `SSE`. Mô hình tự động rẽ nhánh các lối mòn synap nhỏ dựa trên các xa lộ có sẵn từ giai đoạn pre-train, giúp học online liên tục với chi phí RAM phẳng ($O(1)$) mà không bị lỗi quên thảm họa.

---

## 6. Phân tích Tiện ích Phần cứng Độc quyền (System-on-Chip Tối ưu)

Kiến trúc này được thiết kế chuyên biệt để khai thác tối đa sức mạnh của cấu trúc **SoC tích hợp Bộ nhớ đồng nhất (Unified Memory)**, sửa chữa hoàn toàn thất bại của các dự án chạy VGA rời trước đây:

* **Xóa bỏ nút thắt cổ chai PCIe (Zero-Copy):** CPU đảm nhiệm việc băm dữ liệu, tìm kiếm con trỏ (Pointer chasing) để cập nhật bảng chỉ mục xung `ISAL` trên RAM. Do GPU chung một không gian vật lý với RAM, GPU/AMX đọc trực tiếp các địa chỉ này để thực hiện phép toán cộng ma trận thưa mà không tốn bất kỳ chi phí sao chép dữ liệu nào.
* **Giải pháp lập trình bắt buộc:** Để đạt hiệu năng tối đa, mô hình không thể chạy qua tầng trung gian của PyTorch gốc. Nhân tính toán phải được viết trực tiếp bằng **C++** để quản lý các mảng chỉ mục, kết hợp với các Custom Kernel viết bằng ngôn ngữ lập trình đồ họa cấp thấp (như **Metal Shading Language - MSL**) để can thiệp trực tiếp vào cấu trúc phân bổ luồng xử lý của GPU.

---

> **Mục tiêu nghiên cứu tiếp theo:** Khảo sát toán học về cấu trúc đồ thị kề `TCD-Graph` để tìm ra hằng số thời gian trượt (Sliding Window) lý tưởng nhằm tối ưu hóa bộ nhớ làm việc (Context Window) dạng xung của mô hình mà không làm suy giảm các liên kết ngữ nghĩa dài hạn.