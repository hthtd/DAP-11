# Hệ Thống Ước Tính Và Đánh Giá Giá Bất Động Sản TP.HCM (CafeLand Proptech AI)

[![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11-blue.svg)](https://www.python.org/)
[![Framework](https://img.shields.io/badge/Streamlit-1.53-red.svg)](https://streamlit.io/)
[![Spatial](https://img.shields.io/badge/Uber%20H3-Grid%20Res%208-brightgreen.svg)](https://h3geo.org/)
[![Explainability](https://img.shields.io/badge/SHAP-TreeSHAP-orange.svg)](https://shap.readthedocs.io/)

Đồ án môn học: **Lập Trình Phân Tích Dữ Liệu - Final Project**  
Chủ đề: **Định giá Bất động sản thông minh ứng dụng GIS Không gian vi mô (Uber H3 Grid Res 8), Hệ sinh thái 81 Điểm Tiện ích Đô thị (GeoPandas POI), Tọa độ chuẩn xác từ Google Maps, Spatial Cross-Validation và Diễn giải minh bạch bằng SHAP.**

---

## 1. Cấu Trúc Thư Mục Dự Án Chuẩn Hóa (Project Structure)

```text
DAP-11/
 run_pipeline.py                          # Script tổng điều phối toàn bộ 5 bước tự động
 app.py                                   # Ứng dụng Web tương tác Streamlit (Click-to-Pick & Dán Link CafeLand)
 requirements.txt                         # Danh sách thư viện Python phụ thuộc
 README.md                                # Hướng dẫn chi tiết & tài liệu dự án

  src/ (Mã nguồn quy trình xử lý chuẩn hóa có thứ tự logic)
    01_crawler.py                        # Script điều phối cào đa nguồn (CafeLand + Chợ Tốt)
    01_cafeland_crawler.py               # Module cào CafeLand & trích xuất tọa độ Google Maps (urlMapIframe)
    01_chotot_crawler.py                 # Module cào dữ liệu qua API Gateway Chợ Tốt / Nhà Tốt
    02_spatial_poi_builder.py            # [Bước 1] Xây dựng CSDL 81 POI địa lý TP.HCM (GeoJSON)
    03_preprocessing.py                  # [Bước 2] Tiền xử lý đa nguồn, lọc ngoại lai đơn giá & chuẩn hóa 18 cột
    04_spatial_features.py               # [Bước 3] Mã hóa Uber H3 Res 8, tính khoảng cách 81 POI (27 cột) & xuất Parquet/Excel
    05_eda_visualization.py              # [Bước 4] Xuất hệ thống 8 biểu đồ EDA chuẩn khoa học (300 DPI)
    06_modeling.py                       # [Bước 5] Kiểm tra VIF, so sánh 4 mô hình (Ridge, LGBM-A, XGBoost, LGBM-B), Spatial CV & TreeSHAP

  data/ (Dữ liệu phân theo từng giai đoạn đánh số tương ứng)
    QUY_TRINH_XU_LY_DU_LIEU.md           # Thuyết minh chi tiết đối chiếu Before/After
     raw/ (Dữ liệu thô nguyên bản - Bảo lưu 100% mọi trường text)
       01_raw_crawled_fulltext.csv      # Dữ liệu thô hợp nhất (13.839 tin: CafeLand + Chợ Tốt)
       01_raw_crawled_cafeland.csv      # Dữ liệu cào độc lập từ CafeLand (6.786 tin)
       01_raw_crawled_chotot.csv        # Dữ liệu cào độc lập từ Chợ Tốt (7.053 tin)
     spatial_poi/
       hcm_pois.geojson                 # CSDL 81 tiện ích (CBD, Ga Metro, BV, ĐH, TTTM, Công viên)
     processed/ (Dữ liệu đã làm sạch & tinh gọn khoa học)
        02_cleaned_structured_real_estate.csv    # Bảng dữ liệu sạch đa nguồn (11.201 dòng, 18 cột chuẩn)
        03_spatial_featured_real_estate.csv      # Bảng dữ liệu giàu đặc trưng không gian (11.201 dòng, 27 cột)
        03_spatial_featured_real_estate.parquet  # Bản Parquet tối ưu dung lượng (521.8 KB vs 2.625 KB CSV)
        04_train_spatial.csv                     # Tập Train (8.960 dòng - 80%, 27 cột)
        05_test_spatial.csv                      # Tập Test độc lập (2.241 dòng - 20%, 27 cột)
        du_lieu_bds_tphcm_sach_bang_bieu.xlsx    # Bảng Excel tiếng Việt trực quan, số liệu làm tròn dễ đọc

  models/ (Mô hình huấn luyện & siêu dữ liệu)
    model_ridge_linear.pkl               # Model 1: Ridge Regression (Log-Log Linear Pipeline + Lọc VIF < 10)
    model_a_baseline.pkl                 # Model 2 (A): LightGBM Baseline (Địa giới Quận / Huyện)
    model_xgboost_spatial.pkl            # Model 3: XGBoost Spatial (Họ Boosting đối chứng)
    model_b_spatial.pkl                  # Model 4 (B): LightGBM Spatial (Quận + H3 Grid + 81 POI - Đề xuất)
    shap_explainer.pkl                   # TreeSHAP Explainer
    feature_metadata.json                # Danh sách đặc trưng, Category Levels & cấu hình
    metrics_comparison.json              # Bảng chỉ số 4 mô hình (MAE, RMSE, R2, MAPE, Spatial CV & VIF)

  reports/ (Báo cáo & hình ảnh trực quan hóa chất lượng cao)
     final_report_summary.md              # Báo cáo khoa học tóm tắt theo chuẩn 5W1H
      figures/
         01_price_distribution.png        # Phân phối Giá bán & Phép biến đổi Log
         02_area_vs_price_scatter.png     # Tương quan Diện tích vs Giá
         03_district_price_boxplot.png    # Biến thiên giá theo từng Quận/Huyện
         04_property_type_distribution.png# Cơ cấu Loại hình & Pháp lý
         05_correlation_heatmap.png       # Ma trận tương quan đặc trưng
         06_h3_grid_spatial_density.png   # Mật độ phân bố không gian ô lưới H3
         07_distance_to_poi_distribution.png # Tác động khoảng cách POI đến Giá
         08_rooms_floors_price_bar.png    # Đơn giá theo Phòng ngủ & Số tầng
         09_model_error_comparison.png    # Đối chiếu phân phối sai số Model A vs B
         10_shap_summary_plot.png         # Diễn giải tầm quan trọng biến bằng SHAP
```

---

## 2. Đặc Tả Bộ Trường Dữ Liệu Tinh Gọn (Data Schema & Dictionary)

Hệ thống tuân thủ nghiêm ngặt nguyên tắc xử lý dữ liệu chuẩn công nghiệp (Data Engineering):
* **Tập dữ liệu thô (`data/raw/`)**: Giữ trọn vẹn $100\%$ các trường văn bản gốc (`body`, `subject`, `price_string`, URL, timestamp...) phục vụ khả năng truy nguyên nguồn gốc (Data Lineage).
* **Tập dữ liệu sạch (`data/processed/`)**: Được **tinh gọn triệt để**, lược bỏ các trường rườm rà/trống (như văn bản tiêu đề dài, tên đường rỗng, tem thời gian thừa), định dạng kiểu số nguyên chuẩn và làm tròn số thập phân hợp lý:

### Bảng Dữ Liệu Sạch Sau Tiền Xử Lý (`02_cleaned_structured_real_estate.csv` - 18 Cột)

| STT | Tên cột (Clean Column) | Kiểu dữ liệu | Ý nghĩa | Quy tắc chuẩn hóa |
| :---: | :--- | :---: | :--- | :--- |
| 1 | `list_id` | Chuỗi (string) | Mã định danh tin đăng | Tiền tố `cf_` (CafeLand) hoặc `ct_` (Chợ Tốt) |
| 2 | `source` | Phân loại (category) | Nguồn dữ liệu gốc | `cafeland.vn` hoặc `chotot.com` |
| 3 | `coord_source` | Chuỗi (string) | Nguồn tọa độ GPS | `cafeland_html_iframe`, `chotot_api_gps`, hoặc `cafeland_raw` |
| 4 | `price_billion` | Số thực (float) | **Biến mục tiêu**: Giá bán (Tỷ VNĐ) | Làm tròn 3 chữ số thập phân, lọc trong khoảng [0.3 - 150] tỷ |
| 5 | `area` | Số thực (float) | Diện tích công nhận ($m^2$) | Làm tròn 1 chữ số thập phân, lọc trong khoảng [12 - 1.500] $m^2$ |
| 6 | `price_million_per_m2` | Số thực (float) | Đơn giá ($Triệu/m^2$) | Kiểm tra chéo & lọc ngoại lai trong khoảng [15 - 500] triệu/$m^2$ |
| 7 | `property_type` | Phân loại (category) | Loại hình bất động sản | Chuẩn hóa 6 nhóm: Căn hộ, Nhà mặt phố, Biệt thự, Nhà ngõ/hẻm, Nhà riêng lẻ, Đất nền |
| 8 | `district` | Phân loại (category) | Quận / Huyện / TP | Chuẩn hóa tên 22 đơn vị hành chính TP.HCM |
| 9 | `ward_name` | Chuỗi (string) | Phường / Xã trực thuộc | Tên phường/xã hành chính |
| 10 | `rooms` | Số nguyên (int) | Số phòng ngủ | Ép kiểu nguyên [1 - 15], điền giá trị thiếu theo median loại hình |
| 11 | `toilets` | Số nguyên (int) | Số nhà vệ sinh / phòng tắm | Ép kiểu nguyên [1 - 15], điền giá trị thiếu theo median số phòng |
| 12 | `floors` | Số nguyên (int) | Số tầng / lầu | Ép kiểu nguyên [1 - 10], điền thiếu theo median loại hình |
| 13 | `legal_status` | Phân loại (category) | Tình trạng pháp lý | Sổ hồng/Sổ đỏ, HĐMB, Chưa công bố / Đang chờ sổ, Giấy tờ khác |
| 14 | `is_frontage` | Số nguyên (int) | Đặc trưng Mặt tiền | 1: Mặt tiền đường/phố, 0: Khác |
| 15 | `is_car_alley` | Số nguyên (int) | Đặc trưng Hẻm xe hơi | 1: Hẻm ô tô/xe hơi vào được, 0: Khác |
| 16 | `latitude` | Số thực (float) | Vĩ độ GPS | Lọc hợp lệ trong Bounding Box TP.HCM [10.30 - 11.20] |
| 17 | `longitude` | Số thực (float) | Kinh độ GPS | Lọc hợp lệ trong Bounding Box TP.HCM [106.30 - 107.10] |
| 18 | `split_group` | Chuỗi (string) | Phân chia tập dữ liệu | `Train (80%)` (8.960 mẫu) hoặc `Test (20%)` (2.241 mẫu) theo thời gian |

---

### Bảng Dữ Liệu Đặc Trưng Không Gian (`03_spatial_featured_real_estate.csv` - 27 Cột)
Bao gồm **18 cột sạch** ở trên và được bổ sung thêm **9 đặc trưng GIS không gian vi mô**:

| STT | Tên cột (Spatial Column) | Kiểu dữ liệu | Ý nghĩa | Quy tắc tính toán |
| :---: | :--- | :---: | :--- | :--- |
| 19 | `h3_index` | Chuỗi (hex) | Mã định danh ô lục giác Uber H3 | Resolution 8 (630 ô, đường kính ~460m, diện tích ~0.74 $km^2$) |
| 20 | `dist_cbd_km` | Số thực (float) | Khoảng cách tới CBD Quận 1 | Công thức Haversine tới Chợ Bến Thành (km, làm tròn 2 chữ số) |
| 21 | `dist_nearest_metro_km`| Số thực (float) | Khoảng cách tới Ga Metro Tuyến 1 | Khoảng cách ngắn nhất tới 14 ga tuyến Bến Thành - Suối Tiên |
| 22 | `dist_nearest_hospital_km`| Số thực (float) | Khoảng cách tới Bệnh viện lớn | Khoảng cách ngắn nhất tới 18 bệnh viện tuyến đầu |
| 23 | `dist_nearest_university_km`| Số thực (float) | Khoảng cách tới Trường Đại học | Khoảng cách ngắn nhất tới 19 trường đại học trọng điểm |
| 24 | `dist_nearest_shopping_km`| Số thực (float) | Khoảng cách tới TTTM lớn | Khoảng cách ngắn nhất tới 13 trung tâm thương mại lớn |
| 25 | `dist_nearest_park_km`| Số thực (float) | Khoảng cách tới Công viên đô thị | Khoảng cách ngắn nhất tới 9 công viên/cảnh quan lớn |
| 26 | `dist_airport_km` | Số thực (float) | Khoảng cách tới Sân bay TSN | Khoảng cách Haversine tới Sân bay Quốc tế Tân Sơn Nhất |
| 27 | `spatial_fold` | Số nguyên (int) | Nhóm kiểm thử không gian | 5 nhóm (Fold 0-4) phân cụm theo 630 ô H3 chống rò rỉ địa lý |

---

## 3. Hướng Dẫn Cài Đặt & Chạy Tự Động (One-Click Reproduction)

### Bước 1: Cài đặt thư viện phụ thuộc
```bash
pip install -r requirements.txt
```

### Bước 2: Làm giàu tọa độ Google Maps thực tế từ HTML CafeLand (Khuyên dùng)
Script bóc tách trực tiếp thẻ `urlMapIframe` của từng tin đăng CafeLand, lưu vào các cột `html_latitude`, `html_longitude`, `coord_source` (hỗ trợ chạy tiếp - resume nếu gián đoạn):
```bash
# Cập nhật tọa độ thực tế cho các tin đăng CafeLand
python src/01_cafeland_crawler.py --enrich 200    # Thử nghiệm 200 tin mẫu
python src/01_cafeland_crawler.py --enrich        # Cập nhật toàn bộ
```

### Bước 3: Chạy toàn bộ Pipeline tự động
Chạy **1 lệnh duy nhất** từ thư mục gốc để thực hiện trọn gói 5 bước tiền xử lý (đa nguồn CafeLand + Chợ Tốt, có lọc ngoại lai đơn giá), tính GIS 81 POI, vẽ biểu đồ, kiểm tra VIF và huấn luyện 4 mô hình:
```bash
python run_pipeline.py                            # Chạy toàn bộ 5 bước (đa nguồn CafeLand + Chợ Tốt)
python run_pipeline.py --dry-run                  # Xem trước kế hoạch chạy
python run_pipeline.py --step 5                   # Chỉ chạy riêng bước 5 (Modeling)
python run_pipeline.py --cafeland-only            # Tùy chọn chỉ dùng dữ liệu CafeLand
```

### Bước 4: Khởi chạy Demo Web Ứng Dụng Streamlit
```bash
streamlit run app.py
```

---

## 4. Bảng Kết Quả Đánh Giá & So Sánh 4 Mô Hình

Bộ dữ liệu sau làm sạch đa nguồn (**Chợ Tốt + CafeLand**) đạt quy mô **11.201 bản ghi sạch** (Train: 8.960, Test: 2.241) trên **630 ô lưới Uber H3 Resolution 8**:

| Mô hình | MAE (Tỷ VNĐ) | RMSE (Tỷ VNĐ) | $R^2$ (Test) | MAPE (%) | $R^2$ (Train) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **1. Ridge Regression (Tuyến tính Log-Log + VIF < 10)** | 3.574 | 8.882 | 0.5829 | 39.24% | 0.6007 |
| **2. LightGBM A (Baseline: Quận/Huyện)** | **3.046** | **8.239** | **0.6411** | **30.28%** | 0.8141 |
| **3. XGBoost Spatial (Họ Boosting đối chứng)** | 3.171 | 8.486 | 0.6193 | 30.85% | 0.8919 |
| **4. LightGBM B (Proposed: Quận + H3 + 81 POI)** | 3.134 | 8.471 | 0.6206 | **30.28%** | 0.8244 |

* **5-Fold Spatial Cross-Validation (Model B, chia theo 630 ô H3):** `MAE = 3.155 ± 0.302 Tỷ VNĐ` | `RMSE = 8.152 ± 0.445 Tỷ VNĐ` | **$R^2$ = 0.6813 ± 0.0221**.

---

## 5. Khai Báo Minh Bạch Sử Dụng Công Cụ AI (AI Usage Declaration)
Theo đúng chính sách liêm chính học thuật:
- **Công cụ hỗ trợ**: Google Gemini, Python Antigravity Agent.
- **Phạm vi hỗ trợ**:
  1. Hỗ trợ xây dựng bộ cào đa luồng song song CafeLand, bóc tách tọa độ Google Maps từ `urlMapIframe`.
  2. Hỗ trợ tra cứu cú pháp Uber H3 API v4, GeoPandas Haversine và SHAP Beeswarm Summary.
  3. Hỗ trợ chuẩn hóa định dạng dữ liệu UTF-8 CSV, export bảng tính Excel và tối ưu CSS giao diện Streamlit.
- **Cam kết liêm chính**: Toàn bộ thành viên nhóm nắm vững $100\%$ bản chất thuật toán, quy trình tiền xử lý, cơ chế Spatial Cross-Validation và sẵn sàng trả lời trực tiếp mọi câu hỏi vấn đáp của giảng viên.
