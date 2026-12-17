# run_pipeline.py - Chạy toàn bộ hoặc từng bước của pipeline dự án DAP-11.

import os
import sys
import time
import argparse
import subprocess

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(BASE_DIR)

sys.stdout.reconfigure(encoding='utf-8')

STEPS = [
    (1, "Khởi tạo 81 Điểm Tiện ích Đô thị POI", "src/02_spatial_poi_builder.py"),
    (2, "Tiền xử lý, Lọc ngoại lai & Chia tập Dữ liệu", "src/03_preprocessing.py"),
    (3, "Tích hợp Đặc trưng Không gian H3 Grid & 81 POI", "src/04_spatial_features.py"),
    (4, "Xuất Hệ Thống 8 Biểu Đồ EDA Đạt Chuẩn", "src/05_eda_visualization.py"),
    (5, "Kiểm tra VIF, Huấn luyện 4 Mô hình, Spatial CV & SHAP", "src/06_modeling.py"),
]


# Chạy tuần tự các bước pipeline được lọc theo step/from_step qua subprocess, dừng ngay nếu có bước lỗi.
def run_pipeline(step=None, from_step=1, dry_run=False, cafeland_only=False):
    start_total = time.time()
    print("Bắt đầu chạy pipeline dự án DAP-11.")

    selected = [s for s in STEPS if (s[0] == step if step is not None else s[0] >= from_step)]

    for idx, title, script in selected:
        cmd = [sys.executable, script]
        if idx == 2 and cafeland_only:
            cmd.append("--cafeland-only")

        print(f"\n[{idx}/{len(STEPS)}] {title} ({' '.join(cmd[1:])})")
        if dry_run:
            print("  [DRY-RUN] Bỏ qua thực thi.")
            continue

        t0 = time.time()
        result = subprocess.run(cmd, capture_output=False)
        if result.returncode != 0:
            print(f"Lỗi tại {script} (mã lỗi: {result.returncode}). Dừng pipeline.")
            sys.exit(1)
        print(f"Hoàn thành trong {time.time() - t0:.2f} giây.")

    if dry_run:
        print("\nDry-run hoàn tất (không có file nào bị thay đổi).")
    else:
        print(f"\nHoàn tất pipeline trong {time.time() - start_total:.2f} giây.")
        print("Khởi chạy ứng dụng web bằng lệnh: streamlit run app.py")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Chạy Pipeline dự án DAP-11")
    parser.add_argument('--step', type=int, choices=[1, 2, 3, 4, 5], default=None, help='Chỉ chạy đúng 1 bước cụ thể')
    parser.add_argument('--from-step', type=int, choices=[1, 2, 3, 4, 5], default=1, help='Chạy từ bước N trở đi')
    parser.add_argument('--dry-run', action='store_true', help='In kế hoạch chạy, không thực thi')
    parser.add_argument('--cafeland-only', action='store_true', help='Chỉ tiền xử lý nguồn CafeLand')
    args = parser.parse_args()
    run_pipeline(step=args.step, from_step=args.from_step, dry_run=args.dry_run, cafeland_only=args.cafeland_only)
