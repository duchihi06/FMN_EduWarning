# FMN_EduWarning — Trang Web Trình bày Dự án & Mô phỏng Dự báo Học tập (HaUI)

Ứng dụng web trực quan hóa dữ liệu, giải thích mô hình **Mạng Nơ-ron Mờ Liên hoàn (Cascade Fuzzy Min-Max Neural Network - FMNN)** và mô phỏng dự báo cảnh báo học tập tích hợp **Quy chế Đào tạo trình độ đại học Trường Đại học Công nghiệp Hà Nội (HaUI)**.

## Cấu trúc thư mục `demo/`

- `index.html` — Giao diện chính gồm 5 phân hệ học thuật & tương tác (`Tổng quan`, `Quy chế ĐHCNHN`, `Mạng mờ FMNN`, `Đánh giá & Luật`, `Dự báo AI`).
- `assets/styles.css` — Hệ thống giao diện Học thuật HaUI (hỗ trợ chế độ Sáng / Tối).
- `assets/project_data.js` & `assets/project_data.json` — Thống kê thực tế từ **24,963 hồ sơ sạch**, kết quả **10-Fold Stratified CV**, chỉ số đánh giá **Train (19,970 mẫu) & Test độc lập (4,993 mẫu)** và toàn bộ **314 siêu hộp mờ (182 hộp Học lực + 132 hộp Cảnh báo)** đã huấn luyện.
- `assets/app.js` — Bộ vẽ biểu đồ tương tác (Chart.js + HTML5 Canvas 2D Hyperbox Lab), kho luật logic mờ `NẾU – THÌ` và bộ suy diễn Cascade FMNN + Quy chế ĐHCNHN thời gian thực.
- `server.py` — Script mở nhanh máy chủ cục bộ tại `http://localhost:8050`.

## Cách khởi chạy

1. **Cách 1 (Không cần cài đặt, mở trực tiếp):** Nhấp đúp vào tệp `demo/index.html` trên trình duyệt Chrome / Edge.
2. **Cách 2 (Chạy qua máy chủ HTTP Python):**
   ```powershell
   py demo/server.py
   ```
   Trình duyệt sẽ tự động mở địa chỉ `http://localhost:8050`.
