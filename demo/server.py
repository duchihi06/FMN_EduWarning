"""
Máy chủ Web cục bộ cho trang trình bày dự án FMN_EduWarning (HaUI).
Cách chạy:
    py demo/server.py
Hoặc bạn có thể mở trực tiếp file demo/index.html bằng trình duyệt bất kỳ!
"""
import os
import webbrowser
from http.server import HTTPServer, SimpleHTTPRequestHandler

PORT = 8050
DEMO_DIR = os.path.dirname(os.path.abspath(__file__))

if __name__ == "__main__":
    os.chdir(DEMO_DIR)
    url = f"http://localhost:{PORT}"
    print(f"🚀 Đang chạy cổng trình bày dự án FMN_EduWarning tại: {url}")
    print("Nhấn Ctrl+C để dừng máy chủ.")
    try:
        webbrowser.open(url)
    except Exception:
        pass
    HTTPServer(("0.0.0.0", PORT), SimpleHTTPRequestHandler).serve_forever()
