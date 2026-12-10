# PHẦN 2: MỤC ĐÍCH CỦA `StratifiedKFold` VÀ Ý NGHĨA CÁC CHỈ SỐ ĐÁNH GIÁ MÔ HÌNH

Tài liệu này giải thích rõ: **Tại sao phải dùng `StratifiedKFold.ipynb` để tìm `theta`, `gamma`?** Và **các chỉ số `Accuracy`, `Precision`, `Recall`, `F1-Score`, `Sensitivity`, `Specificity` được tính dựa trên cái gì, đọc như thế nào để biết bộ tham số nào tốt nhất?**

---

## 1. Lấy `theta` và `gamma` từ file `StratifiedKFold.ipynb` để làm gì? Mục đích là gì?

### Vấn đề đặt ra
Trước khi huấn luyện mô hình FMNN chính thức trong `FMN_EduWarning.ipynb`, ta phải điền giá trị cho `theta` và `gamma`. Nhưng **chúng ta không biết trước con số nào là tốt nhất** (`0.05`, `0.12`, `0.18`, `0.20`, hay `0.35`?).
- Nếu chọn bừa một con số (ví dụ `theta = 0.5`), mô hình có thể dự đoán kém.
- Nếu mang tập `Test (20%)` ra thử đi thử lại nhiều giá trị `theta` rồi chọn giá trị có điểm cao nhất trên tập `Test` thì bị vi phạm quy tắc khoa học gọi là **rò rỉ dữ liệu (Data Leakage)** — giống như việc **lấy đề thi thật ra xem trước để tủ bài**, khiến kết quả đánh giá không còn khách quan.

### Giải pháp chuẩn khoa học: 10-Fold Stratified Cross-Validation (`StratifiedKFold`)
Mục đích duy nhất của file `StratifiedKFold.ipynb` là **tổ chức "thi thử 10 vòng" chỉ trên tập `Train (80%)`** để tìm ra cặp `(theta, gamma)` tốt nhất một cách khách quan, hoàn toàn không đụng vào tập `Test (20%)`:

1. Chỉ lấy **`19,970` sinh viên của tập `Train`**.
2. Chia đều thành **10 phần bằng nhau (10 Folds)**, mỗi phần `1,997` sinh viên. Chữ **`Stratified` (Phân tầng)** đảm bảo cả 10 phần đều có cùng tỷ lệ sinh viên bị cảnh báo (`1.84%`, tức khoảng `36–37` sinh viên/phần).
3. Với mỗi cặp `(THETA, GAMMA)` bạn thử:
   - Chạy 10 vòng: mỗi vòng lấy **9 phần (90%) để học** và **1 phần (10%) còn lại để chấm điểm**.
   - Tính **trung bình cộng 10 vòng (`TB 10-F`)** và lưu kết quả vào thư mục `results/`:
     - `results/hocluc_theta_...txt` (dành cho **Học lực - Stage 1**)
     - `results/canhbao_theta_...txt` (dành cho **Cảnh báo - Stage 2**)
4. Sau khi thử nhiều cặp `(theta, gamma)`, file `FMN_EduWarning.ipynb` sẽ **tự động chọn cặp có `F1-Score (TB 10-F)` cao nhất** để đưa vào huấn luyện mô hình FMNN chính thức trên toàn bộ `19,970` mẫu `Train`!

```mermaid
flowchart LR
    T["1. Tienxl.ipynb<br/>Làm sạch CSV gốc<br/>Chia 80% Train / 20% Test"] --> S["2. StratifiedKFold.ipynb<br/>Chỉ dùng 80% Train chia 10-Fold<br/>Thử nhiều (theta, gamma)"]
    S --> R["Thư mục results/<br/>Lưu bảng điểm 10-Fold<br/>(hocluc_...txt, canhbao_...txt)"]
    R --> F["3. FMN_EduWarning.ipynb<br/>Tự lấy (theta, gamma) có F1 cao nhất<br/>Huấn luyện trên 80% Train & Kiểm thử"]
```

---

## 2. Các chỉ số đánh giá dựa trên cái gì? (Ma trận nhầm lẫn – Confusion Matrix)

Khi so sánh **kết quả mô hình đoán (`y_pred`)** với **đáp án thật từ file CSV (`y_true`)** cho bài toán **Cảnh báo học tập** (`1`: Cảnh báo, `0`: Bình thường), mọi sinh viên đều rơi vào đúng **1 trong 4 ô** sau:

| Thực tế (File CSV gốc) \ Mô hình dự đoán | Mô hình đoán **Cảnh báo (1)** | Mô hình đoán **Bình thường (0)** |
| :--- | :--- | :--- |
| **Thực tế Bị cảnh báo (1)** | **TP (True Positive)**<br/>✅ *Bắt đúng sinh viên có nguy cơ* | **FN (False Negative)**<br/>❌ *Bỏ sót sinh viên có nguy cơ (Nguy hiểm!)* |
| **Thực tế Bình thường (0)** | **FP (False Positive)**<br/>⚠️ *Báo động giả (học tốt nhưng bị báo nhầm)* | **TN (True Negative)**<br/>✅ *Nhận diện đúng sinh viên bình thường* |

**Tất cả các chỉ số đánh giá (`Accuracy`, `Precision`, `Recall`, `F1-Score`, `Sensitivity`, `Specificity`) đều được tính trực tiếp từ 4 con số `TP`, `TN`, `FP`, `FN` này!**

---

## 3. Giải thích chi tiết từng chỉ số đánh giá

### 1. Accuracy (Độ chính xác tổng thể)
$$\text{Accuracy} = \frac{TP + TN}{TP + TN + FP + FN}$$
- **Ý nghĩa**: Trong tổng số sinh viên, mô hình đoán đúng được bao nhiêu phần trăm?
- **Cảnh báo quan trọng (Cái bẫy của Accuracy)**:
  Dữ liệu của chúng ta rất mất cân bằng: **`98.16%`** là Bình thường, chỉ có **`1.84%`** là Cảnh báo. Nếu một mô hình "lười biếng" không học gì cả mà đoán bừa **100% sinh viên đều Bình thường**, thì `Accuracy` của nó vẫn đạt tới **`98.16%`** — nhưng thực chất nó **vô dụng** vì bỏ sót toàn bộ sinh viên bị cảnh báo!
  $\rightarrow$ Vì vậy **không bao giờ chỉ nhìn vào `Accuracy`** để chọn mô hình tốt nhất.

### 2. Sensitivity – Độ nhạy (hay Recall của lớp Cảnh báo)
$$\text{Sensitivity} = \frac{TP}{TP + FN}$$
- **Ý nghĩa**: Trong tổng số sinh viên **thực sự bị cảnh báo**, mô hình phát hiện (bắt) được bao nhiêu phần trăm?
- **Ví dụ**: Nếu có 100 sinh viên thực sự sắp bị cảnh báo mà mô hình phát hiện đúng 95 người (bỏ sót 5 người) thì `Sensitivity = 95%`.
- **Tầm quan trọng**: Trong giáo dục, **bỏ sót sinh viên có nguy cơ bị buộc thôi học (`FN`) là lỗi nghiêm trọng nhất**, nên `Sensitivity` càng cao càng tốt.

### 3. Specificity – Độ đặc hiệu (hay Recall của lớp Bình thường)
$$\text{Specificity} = \frac{TN}{TN + FP}$$
- **Ý nghĩa**: Trong tổng số sinh viên **thực sự học bình thường**, mô hình nhận diện đúng là bình thường được bao nhiêu phần trăm?
- Nếu `Specificity` cao (`~99.8%`), nghĩa là mô hình rất ít gây phiền hà bằng cảnh báo giả (`FP` cực thấp).

### 4. Precision – Độ chuẩn xác
$$\text{Precision}_{\text{cảnh báo}} = \frac{TP}{TP + FP}$$
- **Ý nghĩa**: Trong tất cả những sinh viên bị mô hình giơ cờ báo "Cảnh báo", có bao nhiêu phần trăm là **đúng sự thật**?
- Trong code, ta dùng **`Precision (Macro)`** = trung bình cộng `Precision` của cả 2 lớp (`Cảnh báo = 1` và `Bình thường = 0`).

### 5. Recall (Macro)
- Trong code, **`Recall (Macro)`** chính là trung bình cộng giữa `Sensitivity` (Recall lớp Cảnh báo) và `Specificity` (Recall lớp Bình thường):
$$\text{Recall (Macro)} = \frac{\text{Sensitivity} + \text{Specificity}}{2}$$

### 6. F1-Score (Macro) — 🏆 CHỈ SỐ QUAN TRỌNG NHẤT ĐỂ CHỌN `theta`, `gamma`
$$F1 = 2 \times \frac{\text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}}$$
- **Ý nghĩa**: Là trung bình điều hòa giữa `Precision` (độ chuẩn xác, tránh báo động giả) và `Recall` (độ nhạy, tránh bỏ sót).
- **Tại sao chọn `F1-Score` để quyết định cặp `(theta, gamma)` tốt nhất?**
  - Nếu một mô hình báo động giả quá nhiều $\rightarrow$ `Precision` tụt $\rightarrow$ `F1-Score` tụt.
  - Nếu một mô hình bỏ sót sinh viên cảnh báo $\rightarrow$ `Recall` / `Sensitivity` tụt $\rightarrow$ `F1-Score` tụt.
  - Chỉ khi mô hình vừa **ít bỏ sót** vừa **ít báo nhầm** thì **`F1-Score` mới cao**.

### 7. Số lượng Hyperboxes (`Boxes`) & Thời gian (`Time`)
- Nếu 2 cặp `(theta, gamma)` có **`F1-Score` gần bằng nhau** (ví dụ `96.03%` và `95.92%`), bạn có thể cân nhắc chọn cặp có số **`Boxes` ít hơn** để mô hình gọn nhẹ và dễ diễn giải thành luật `IF-THEN` hơn.

---

## 4. Ví dụ thực tế cách đọc kết quả từ thư mục `results/` của bạn

So sánh 3 file thử nghiệm Cảnh báo hiện có trong thư mục `results/`:

| File kết quả (`results/`) | `THETA` | `GAMMA` | `Accuracy` | `Precision` | `Recall` | **`F1-Score`** | `Sensitivity` | `Boxes` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `canhbao_theta_0.12_gamma_1.0.txt` | `0.12` | `1.0` | `99.70%` | `94.98%` | `97.19%` | **`96.03%`** 🏆 | `94.57%` | `475.3` |
| `canhbao_theta_0.2_gamma_0.95.txt` | `0.20` | `0.95` | `99.69%` | `94.69%` | `97.31%` | `95.92%` | `94.83%` | `180.5` |
| `canhbao_theta_0.2_gamma_1.0.txt` | `0.20` | `1.0` | `99.69%` | `94.67%` | `97.18%` | `95.85%` | `94.56%` | `181.1` |

- **Nhận xét**:
  - Cặp **`THETA_CANHBAO = 0.12, GAMMA_CANHBAO = 1.0`** có **`F1-Score = 96.03%`** cao nhất $\rightarrow$ `FMN_EduWarning.ipynb` sẽ tự động lấy cặp này.
  - Ngoài ra, cặp `THETA = 0.2, GAMMA = 0.95` cũng rất đáng chú ý vì `Sensitivity` cao hơn một chút (`94.83%`) và số hộp mờ giảm hơn một nửa (chỉ còn `180.5` hộp thay vì `475.3` hộp).
