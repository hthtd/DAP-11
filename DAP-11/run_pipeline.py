"""
Script Chạy Toàn Bộ Pipeline Dự Án (End-to-End Master Pipeline)
Hỗ trợ chạy toàn bộ hoặc từng bước (--step, --from-step, --dry-run, --cafeland-only):
1. Khởi tạo 81 điểm tiện ích đô thị GeoJSON (src/02_spatial_poi_builder.py)
2. Tiền xử lý, lọc ngoại lai & chia tập dữ liệu (src/03_preprocessing.py)
3. Tích hợp đặc trưng không gian Uber H3 Grid & 81 POI (src/04_spatial_features.py)
4. Xuất hệ thống 8 biểu đồ phân tích EDA 300 DPI (src/05_eda_visualization.py)
5. Kiểm tra VIF, huấn luyện 4 mô hình (Ridge, LGBM-A, XGBoost, LGBM-B), Spatial CV & SHAP (src/06_modeling.py)
"""

import os
import sys
import time
import argparse
import subprocess

# Tự động chuyển working directory về thư mục gốc DAP-11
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


def run_pipeline(step=None, from_step=1, dry_run=False, cafeland_only=False):
    start_total = time.time()
    print("=" * 70)
    print("BAT DAU CHAY PIPELINE DU AN CAFELAND PROPTECH AI")
    print("=" * 70)

    selected = [s for s in STEPS if (s[0] == step if step is not None else s[0] >= from_step)]

    for idx, title, script in selected:
        cmd = [sys.executable, script]
        if idx == 2 and cafeland_only:
            cmd.append("--cafeland-only")

        print(f"\n[{idx}/{len(STEPS)}] >>> {title} ({' '.join(cmd[1:])})")
        if dry_run:
            print("    [DRY-RUN] Bo qua thuc thi.")
            continue

        t0 = time.time()
        result = subprocess.run(cmd, capture_output=False)
        if result.returncode != 0:
            print(f"LOI tai {script} (Ma loi: {result.returncode})! Dung pipeline.")
            sys.exit(1)
        print(f"Hoan thanh trong {time.time() - t0:.2f} giay.")

    print("\n" + "=" * 70)
    if dry_run:
        print("DRY-RUN HOAN TAT (khong co file nao bi thay doi).")
    else:
        print(f"PIPELINE DA HOAN TAT THANH CONG TRONG {time.time() - start_total:.2f} GIAY!")
        print("De khoi chay ung dung Demo Web, hay chay lenh:")
        print("   streamlit run app.py")
    print("=" * 70)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Chạy Pipeline dự án DAP-11")
    parser.add_argument('--step', type=int, choices=[1, 2, 3, 4, 5], default=None, help='Chỉ chạy đúng 1 bước cụ thể')
    parser.add_argument('--from-step', type=int, choices=[1, 2, 3, 4, 5], default=1, help='Chạy từ bước N trở đi')
    parser.add_argument('--dry-run', action='store_true', help='In kế hoạch chạy, không thực thi')
    parser.add_argument('--cafeland-only', action='store_true', help='Chỉ tiền xử lý nguồn CafeLand')
    args = parser.parse_args()
    run_pipeline(step=args.step, from_step=args.from_step, dry_run=args.dry_run, cafeland_only=args.cafeland_only)
