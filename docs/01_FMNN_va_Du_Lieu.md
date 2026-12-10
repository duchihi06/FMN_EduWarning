# PHẦN 1: MẠNG NƠ-RON MỜ FMNN ĐỂ LÀM GÌ VÀ DỮ LIỆU GỐC CSV ĐƯỢC DÙNG NHƯ THẾ NÀO?

Tài liệu này giải thích bản chất của thuật toán **Fuzzy Min-Max Neural Network (FMNN)**, ý nghĩa của 2 tham số $\theta$ (`theta`) và $\gamma$ (`gamma`), cũng như cách sử dụng file CSV dữ liệu gốc để huấn luyện và kiểm tra xem mô hình đoán đúng hay sai.

---

## 1. Mạng nơ-ron mờ FMNN để làm gì?

Trong đề tài **Cảnh báo học tập (`FMN_EduWarning`)**, mục tiêu của chúng ta là xây dựng một hệ thống AI có khả năng:
- **Đầu vào (Input)**: 5 thông số học tập của một sinh viên:
  1. `TBC HK`: Điểm trung bình chung học kỳ (thang 4.0)
  2. `TBC TL`: Điểm trung bình chung tích lũy (thang 4.0)
  3. `Số TC Đạt`: Tổng số tín chỉ đã đạt
  4. `Số TC F`: Số tín chỉ bị điểm F trong kỳ
  5. `Kỳ xét`: Học kỳ hiện tại đang xét (1, 2, ..., 7)
- **Đầu ra (Output)**:
  1. Dự đoán **Xếp loại Học lực** (`1: Kém`, `2: Yếu`, `3: Trung bình`, `4: Khá`, `5: Giỏi`, `6: Xuất sắc`).
  2. Dự đoán **Cảnh báo học tập** (`0: Bình thường`, `1: Cảnh báo học tập`).

### FMNN hoạt động như thế nào? (Khái niệm Siêu hộp mờ - Hyperbox)
Hãy tưởng tượng mỗi sinh viên là **1 điểm** nằm trong không gian 5 chiều (tương ứng 5 chỉ số học tập đã được chuẩn hóa về đoạn `[0, 1]`).

Mạng **FMNN** học bằng cách **vẽ các chiếc hộp hình chữ nhật (Siêu hộp mờ – Hyperbox)** để gom các sinh viên có cùng kết quả (ví dụ: cùng bị `Cảnh báo = 1` hoặc cùng là `Bình thường = 0`) vào chung một hộp. Mỗi chiếc hộp được định nghĩa bởi đúng 2 điểm:
- **Điểm nhỏ nhất (`v` – Min)**: góc dưới của hộp.
- **Điểm lớn nhất (`w` – Max)**: góc trên của hộp.

Quá trình học của FMNN chỉ đi qua dữ liệu **đúng 1 lượt** với 3 bước:
1. **Mở rộng (Expansion)**: Khi gặp một sinh viên mới, FMNN tìm chiếc hộp cùng nhãn gần nhất. Nếu kéo giãn hộp ra để chứa thêm sinh viên này mà kích thước hộp **không vượt quá giới hạn `theta`** thì mở rộng hộp; ngược lại thì **tạo một hộp mới**.
2. **Kiểm tra chồng lấn (Overlap Test)**: Kiểm tra xem hộp vừa mở rộng có vô tình đè lên hộp của nhãn khác (ví dụ: hộp `Bình thường` đè lên hộp `Cảnh báo`) hay không.
3. **Thu hẹp (Contraction)**: Nếu có đè lên nhau, FMNN tự động đẩy lùi mép của 2 hộp lại để tách ranh giới rõ ràng.

### Tại sao chọn FMNN cho bài toán giáo dục?
- **Tốc độ học rất nhanh**: Chỉ cần duyệt qua dữ liệu 1 lần duy nhất (online learning).
- **Giải thích được lý do (Mô hình hộp trắng – Explainable AI)**: Khác với các mạng nơ-ron sâu (Deep Learning) là "hộp đen" không biết tại sao nó đoán thế, mỗi **Siêu hộp mờ** của FMNN dịch thẳng ra được thành **luật logic `NẾU ... THÌ ...`** (ví dụ: *NẾU `0.00 <= TBC HK <= 0.75` VÀ `Số TC F >= 6` THÌ `Cảnh báo học tập`*). Điều này cực kỳ có giá trị khi cố vấn học tập hoặc nhà trường cần giải thích cho sinh viên.

### Kiến trúc 2 giai đoạn (Cascade Pipeline) trong `FMN_EduWarning.ipynb`
```mermaid
flowchart LR
    A["5 chỉ số học tập<br/>(TBC HK, TBC TL, TC Đạt, TC F, Kỳ xét)"] --> B["Stage 1: FMNN Học lực<br/>(dùng theta_hl, gamma_hl)"]
    B --> C{"Học lực <= 2?<br/>(Yếu / Kém)"}
    C -- "Không (> 2)" --> D["Bình thường (0)"]
    C -- "Có (<= 2)" --> E["Stage 2: FMNN Cảnh báo<br/>(dùng theta_cb, gamma_cb)"]
    E --> F["Kết hợp Luật dự phòng<br/>(Fallback Rules)"]
    D --> F
    F --> G["Kết luận cuối cùng:<br/>0 (Bình thường) / 1 (Cảnh báo)"]
```

---

## 2. Ý nghĩa của 2 tham số `theta` ($\theta$) và `gamma` ($\gamma$)

Mạng FMNN có 2 "núm vặn" quan trọng nhất quyết định độ thông minh của nó:

### a) Tham số `theta` ($\theta \in (0, 1]$) – Kích thước tối đa của mỗi hộp mờ
- **Ví dụ dễ hiểu**: `theta` quy định **chiếc hộp được phép phình to tối đa đến cỡ nào**.
- **Nếu `theta` nhỏ** (ví dụ `0.05` – `0.12`):
  - Các hộp nhỏ, chi tiết, bám rất sát ranh giới phức tạp giữa sinh viên bình thường và sinh viên cảnh báo.
  - Sinh ra nhiều hộp (`Boxes` nhiều), tốn thời gian tính toán hơn một chút, nếu quá nhỏ dễ bị học vẹt (overfitting).
- **Nếu `theta` lớn** (ví dụ `0.25` – `0.50`):
  - Các hộp phình rất to, gom nhiều sinh viên vào ít hộp (`Boxes` ít, mô hình gọn nhẹ).
  - Nhưng hộp to quá dễ bị thô, lấn sang vùng ranh giới làm giảm độ chính xác.
- Trong dự án có 2 giai đoạn nên tách thành:
  - **`theta_hl`**: Kích thước hộp cho bộ phân loại **Học lực (Stage 1)**.
  - **`theta_cb`**: Kích thước hộp cho bộ phân loại **Cảnh báo (Stage 2)**.

### b) Tham số `gamma` ($\gamma > 0$) – Độ nhạy của hàm thuộc mờ
- Khi một sinh viên mới rơi vào **bên trong** một chiếc hộp mờ, độ thuộc mờ (độ khớp) của sinh viên đó với hộp là **`1.0` (100%)**.
- Khi sinh viên rơi ra **bên ngoài** tất cả các hộp, FMNN phải tính xem sinh viên đó **gần hộp nào nhất** bằng hàm độ thuộc mờ có chứa tham số `gamma`:
  - **`gamma` nhỏ (`0.5` – `1.0`)**: Độ thuộc giảm từ từ khi đi xa khỏi mép hộp (vùng biên "mềm" hơn).
  - **`gamma` lớn (`2.0` – `4.0`)**: Độ thuộc giảm rất dốc ngay khi vừa ra khỏi mép hộp (vùng biên "cứng/gắt" hơn).

---

## 3. Làm thế nào để biết mô hình đánh giá đúng? Có phải dựa vào file CSV dữ liệu gốc không?

**Câu trả lời là: ĐÚNG 100%!**

Trong Học máy có giám sát (Supervised Learning), **file CSV dữ liệu gốc** chính là **"bộ đề kèm đáp án chuẩn" (Ground Truth)** đã được phòng đào tạo nhà trường xét duyệt thực tế trong quá khứ:
- Mỗi dòng trong file CSV gốc đã ghi rõ 5 đặc trưng đầu vào (`TBC HK`, `TBC TL`, `Số TC Đạt`, `Số TC F`, `Kỳ xét`) **VÀ** 2 cột đáp án thật (`Học lực`, `Cảnh báo`).

### Luồng đi của dữ liệu từ file CSV gốc đến lúc chấm điểm mô hình

```mermaid
flowchart TD
    RAW["1. File CSV dữ liệu gốc (datasets/raw)<br/>21,878 + 25,985 = 47,863 dòng"] --> CLEAN["2. Tiền xử lý ở Tienxl.ipynb<br/>Làm sạch, bỏ trùng lặp -> 24,963 sinh viên sạch"]
    CLEAN --> SPLIT["3. Chia sẵn thành 2 tập tách biệt<br/>(lưu trong datasets/processed/cleaned_data.parquet)"]
    SPLIT --> TRAIN["Tập TRAIN (80% = 19,970 SV)<br/>Dùng để TÌM tham số (StratifiedKFold)<br/>và HUẤN LUYỆN mô hình FMNN"]
    SPLIT --> TEST["Tập TEST (20% = 4,993 SV)<br/>Giữ kín làm ĐỀ THI THẬT<br/>để kiểm tra mô hình ở bước cuối"]
```

### Quy tắc chấm điểm "Học bài và Đi thi"
Để biết mô hình FMNN dự đoán đúng hay sai trên tập kiểm tra (`Test` hoặc tập `Validation` trong từng Fold), máy tính làm đúng 3 bước:
1. **Che cột đáp án thật (`Cảnh báo`, `Học lực`)** của file CSV đi, chỉ đưa 5 cột điểm số (`X`) cho mô hình FMNN.
2. Mô hình FMNN tự tính toán độ thuộc mờ qua các siêu hộp và đưa ra **kết quả dự đoán (`y_pred`)** cho từng sinh viên.
3. **Mở cột đáp án thật (`y_true`) từ file CSV ra so sánh từng dòng một** với `y_pred`:
   - Nếu `y_true == 1` và `y_pred == 1` $\rightarrow$ **Đoán ĐÚNG sinh viên bị cảnh báo**.
   - Nếu `y_true == 0` và `y_pred == 0` $\rightarrow$ **Đoán ĐÚNG sinh viên bình thường**.
   - Nếu `y_true == 1` mà `y_pred == 0` $\rightarrow$ **Đoán SAI (bỏ sót sinh viên bị cảnh báo)**.
   - Nếu `y_true == 0` mà `y_pred == 1` $\rightarrow$ **Đoán SAI (báo động giả)**.

Từ tổng số câu đoán đúng và đoán sai này, ta tính ra các chỉ số `Accuracy`, `Precision`, `Recall`, `F1-Score`, `Sensitivity`, `Specificity` (được giải thích chi tiết ở **Phần 2**).
