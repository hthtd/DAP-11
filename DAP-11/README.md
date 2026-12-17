# Hệ Thống Ước Tính Và Đánh Giá Giá Bất Động Sản TP.HCM

Đồ án môn học: Lập Trình Phân Tích Dữ Liệu (2101681) - Nhóm DAP-11  
Đề tài: Xây dựng mô hình ước tính tổng giá rao bán bất động sản tại TP.HCM trên 100% dữ liệu có tọa độ GPS thực tế, kết hợp lưới không gian Uber H3 (Resolution 8), 81 điểm tiện ích đô thị (POI), kiểm định chéo không gian (Spatial Cross-Validation), diễn giải đặc trưng bằng TreeSHAP và ứng dụng web Streamlit.

## 1. Cấu trúc thư mục dự án

```text
DAP-11/
  run_pipeline.py                            # Điều phối chạy tuần tự 5 bước (02 đến 06)
  app.py                                     # Ứng dụng web Streamlit (3 tab)
  requirements.txt                           # Danh sách thư viện Python
  README.md                                  # Tài liệu hướng dẫn dự án

  src/
    01_crawler.py                            # Gọi hai crawler và gộp dữ liệu thô
    01_cafeland_crawler.py                   # Cào tin CafeLand và lấy tọa độ HTML (--enrich)
    01_chotot_crawler.py                     # Cào tin từ API Chợ Tốt / Nhà Tốt
    02_spatial_poi_builder.py                # Bước 1: Tạo GeoJSON 81 điểm POI
    03_preprocessing.py                      # Bước 2: Lọc GPS thực, lọc trùng, chia Train/Test
    04_spatial_features.py                   # Bước 3: Tạo đặc trưng H3, POI, spatial fold
    05_eda_visualization.py                  # Bước 4: Xuất 8 biểu đồ EDA (300 DPI)
    06_modeling.py                           # Bước 5: Tính VIF, huấn luyện 4 mô hình, SHAP

  data/
    QUY_TRINH_XU_LY_DU_LIEU.md               # Mô tả chi tiết quy trình tiền xử lý
    raw/
      01_raw_crawled_cafeland.csv            # 6.786 dòng, 32 cột (đã có cột html_latitude/longitude)
      01_raw_crawled_chotot.csv              # 7.053 dòng, 26 cột
      01_raw_crawled_fulltext.csv            # 13.839 dòng, 26 cột (gộp cột chung)
    spatial_poi/
      hcm_pois.geojson                       # 81 điểm POI (WGS84 / EPSG:4326)
    processed/
      02_cleaned_structured_real_estate.csv  # 7.298 dòng, 18 cột (1.347.0 KB)
      03_spatial_featured_real_estate.csv    # 7.298 dòng, 27 cột (1.728.1 KB)
      03_spatial_featured_real_estate.parquet# 7.298 dòng, 27 cột (332.5 KB)
      04_train_spatial.csv                   # 5.838 dòng, 27 cột (80%)
      05_test_spatial.csv                    # 1.460 dòng, 27 cột (20%)
      du_lieu_bds_tphcm_sach_bang_bieu.xlsx  # 7.298 dòng, 27 cột (952.0 KB)

  models/
    model_ridge_linear.pkl                   # Ridge Regression (Log-Log + VIF < 10)
    model_a_baseline.pkl                     # LightGBM A (Baseline cấp Quận/Huyện)
    model_xgboost_spatial.pkl                # XGBoost Spatial
    model_b_spatial.pkl                      # LightGBM B (Quận + H3 + 81 POI)
    shap_explainer.pkl                       # TreeSHAP Explainer cho Model B
    feature_metadata.json                    # Danh sách đặc trưng và category levels
    metrics_comparison.json                  # Kết quả MAE, RMSE, R2, MAPE, CV và VIF

  reports/
    final_report_summary.md                  # Tóm tắt kết quả đồ án
    figures/                                 # 11 ảnh (00 kiến trúc, 01-08 EDA, 09-10 mô hình)
```

## 2. Mô tả bộ dữ liệu

- Dữ liệu thô (`data/raw/`): lưu nguyên bản tiêu đề, mô tả, giá gốc, URL và thời gian đăng để đối chiếu nguồn gốc (13.839 bản ghi).
- Dữ liệu sạch (`data/processed/`): **chỉ giữ lại các bản ghi có tọa độ GPS thực tế** (`chotot_api_gps` và `cafeland_html_iframe`), loại bỏ toàn bộ bản ghi không ghim bản đồ (`cafeland_centroid_fallback`), lọc trùng lặp và ngoại lai, chuẩn hóa thành **7.298 bản ghi sạch, 27 cột** (vượt yêu cầu tối thiểu 5.000 dòng).

### Bảng dữ liệu sau tiền xử lý (`02_cleaned_structured_real_estate.csv` - 18 cột)

| STT | Tên cột | Kiểu dữ liệu | Ý nghĩa | Quy tắc xử lý |
| :---: | :--- | :---: | :--- | :--- |
| 1 | `list_id` | string | Mã định danh tin đăng | Tiền tố `cf_` (CafeLand) hoặc `ct_` (Chợ Tốt) |
| 2 | `source` | category | Nguồn dữ liệu | `chotot.com` (6.195) hoặc `cafeland.vn` (1.103) |
| 3 | `coord_source` | string | Nguồn tọa độ (100% GPS thực) | `chotot_api_gps` (6.195) hoặc `cafeland_html_iframe` (1.103) |
| 4 | `price_billion` | float | Biến mục tiêu: giá bán (tỷ VNĐ) | Làm tròn 3 chữ số thập phân, lọc [0.3 - 150] tỷ |
| 5 | `area` | float | Diện tích (m²) | Làm tròn 1 chữ số thập phân, lọc [12 - 1.500] m² |
| 6 | `price_million_per_m2` | float | Đơn giá (triệu/m²) | Tính từ giá/diện tích, lọc [15 - 500] triệu/m² |
| 7 | `property_type` | category | Loại hình BĐS | 6 nhóm: Căn hộ, Nhà ngõ/hẻm, Nhà ở riêng lẻ, Nhà mặt tiền/phố, Đất nền, Biệt thự |
| 8 | `district` | category | Quận / Huyện / TP | Chuẩn hóa 22 đơn vị hành chính TP.HCM |
| 9 | `ward_name` | string | Phường / Xã | Chuẩn hóa chuỗi, điền `Không xác định` nếu trống |
| 10 | `rooms` | int | Số phòng ngủ | Giới hạn [1 - 15], điền thiếu bằng median theo `property_type` (trên Train) |
| 11 | `toilets` | int | Số nhà vệ sinh | Giới hạn [1 - 15], điền thiếu bằng median theo `rooms` (trên Train) |
| 12 | `floors` | int | Số tầng | Giới hạn [1 - 10], điền thiếu bằng median theo `property_type` (trên Train) |
| 13 | `legal_status` | category | Tình trạng pháp lý | Sổ hồng/Sổ đỏ, HĐMB, Chưa công bố / Đang chờ sổ, Giấy tờ khác |
| 14 | `is_frontage` | int | Mặt tiền đường | 1 nếu có từ khóa mặt tiền/mặt phố/shophouse, 0 nếu không |
| 15 | `is_car_alley` | int | Hẻm xe hơi | 1 nếu có từ khóa hxh/hẻm xe hơi/hẻm ô tô, 0 nếu không |
| 16 | `latitude` | float | Vĩ độ GPS thực | Lọc trong phạm vi TP.HCM [10.30 - 11.20] |
| 17 | `longitude` | float | Kinh độ GPS thực | Lọc trong phạm vi TP.HCM [106.30 - 107.10] |
| 18 | `split_group` | string | Nhóm tập dữ liệu | `Train (80%)` (5.838) hoặc `Test (20%)` (1.460) theo thời gian |

### 9 cột đặc trưng không gian bổ sung (`03_spatial_featured_real_estate.csv` - 27 cột)

| STT | Tên cột | Kiểu dữ liệu | Ý nghĩa | Cách tính |
| :---: | :--- | :---: | :--- | :--- |
| 19 | `h3_index` | string (hex) | Mã ô lục giác Uber H3 | Resolution 8 (700 ô toàn tập, ~0.74 km²/ô) |
| 20 | `dist_cbd_km` | float | Khoảng cách tới CBD Quận 1 | Haversine tới Chợ Bến Thành (10.7725, 106.6980), đơn vị km |
| 21 | `dist_nearest_metro_km` | float | Khoảng cách tới ga Metro gần nhất | Min Haversine tới 14 ga Metro Tuyến 1 |
| 22 | `dist_nearest_hospital_km` | float | Khoảng cách tới bệnh viện gần nhất | Min Haversine tới 18 bệnh viện |
| 23 | `dist_nearest_university_km` | float | Khoảng cách tới đại học gần nhất | Min Haversine tới 19 trường đại học |
| 24 | `dist_nearest_shopping_km` | float | Khoảng cách tới TTTM gần nhất | Min Haversine tới 13 trung tâm thương mại |
| 25 | `dist_nearest_park_km` | float | Khoảng cách tới công viên gần nhất | Min Haversine tới 9 công viên |
| 26 | `dist_airport_km` | float | Khoảng cách tới sân bay | Haversine tới Sân bay Tân Sơn Nhất |
| 27 | `spatial_fold` | int | Nhóm kiểm định không gian | 5 fold (0-4) chia bằng `GroupKFold` theo `h3_index` |

## 3. Hướng dẫn cài đặt và chạy

Cài đặt thư viện:
```bash
pip install -r requirements.txt
```

(Tùy chọn) Cập nhật bổ sung tọa độ Google Maps từ HTML cho các tin CafeLand chưa có tọa độ:
```bash
python src/01_cafeland_crawler.py --enrich 200
python src/01_cafeland_crawler.py --enrich
```

Chạy pipeline 5 bước:
```bash
python run_pipeline.py --dry-run
python run_pipeline.py
python run_pipeline.py --step 5
python run_pipeline.py --cafeland-only
```

Khởi chạy ứng dụng web Streamlit:
```bash
streamlit run app.py
```

## 4. Kết quả đánh giá 4 mô hình

Đánh giá trên tập Test độc lập gồm **1.460 bản ghi** (sau khi huấn luyện trên **5.838 bản ghi** Train, 100% có GPS thực):

| Mô hình | MAE (Tỷ VNĐ) | RMSE (Tỷ VNĐ) | R² (Test) | MAPE (%) | R² (Train) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 1. Ridge Regression (Log-Log + VIF < 10) | 2.059 | 5.774 | 0.5625 | 32.49% | 0.6035 |
| 2. LightGBM A (Baseline: Quận/Huyện) | 1.847 | 5.879 | 0.5465 | 25.44% | 0.8471 |
| 3. XGBoost Spatial (Boosting đối chứng) | 1.635 | 5.032 | 0.6677 | 23.06% | 0.9160 |
| 4. LightGBM B (Đề xuất: Quận + H3 + 81 POI) | 1.637 | 4.842 | 0.6924 | 22.99% | 0.8694 |

- So với `LightGBM A` baseline, `LightGBM B` giảm **11.38% MAE**, giảm **17.64% RMSE**, tăng **+0.1459 R²** (`+26.69%`) và giảm MAPE từ `25.44%` xuống **`22.99%`**.
- So với `XGBoost Spatial`, `LightGBM B` tốt hơn trên RMSE (`4.842` vs `5.032`), R² (`0.6924` vs `0.6677`), MAPE (`22.99%` vs `23.06%`) và có độ chênh Train-Test thấp hơn (`+0.177` vs `+0.248`).
- **5-Fold Spatial Cross-Validation** cho `LightGBM B` (trên tập Train gồm 5.838 mẫu / 658 ô H3): `MAE = 1.737 ± 0.207 tỷ VNĐ`, `RMSE = 4.795 ± 0.989 tỷ VNĐ`, `R² = 0.6843 ± 0.0692`.

## 5. Khai báo sử dụng công cụ AI và cam kết liêm chính học thuật

Thực hiện theo mục 3.2/IV đề cương học phần Lập Trình Phân Tích Dữ Liệu (2101681), Nhóm DAP-11 khai báo chi tiết phạm vi sử dụng công cụ AI như sau:

- **Công cụ đã sử dụng:** ChatGPT (OpenAI), Google Gemini (và trợ lý dòng lệnh Antigravity).
- **Mục đích và phạm vi tham khảo theo từng giai đoạn:**
  1. **Thu thập dữ liệu (`src/01_*.py`):** Tra cứu cú pháp `requests.Session`, `ThreadPoolExecutor` và gợi ý biểu thức chính quy (Regex) trích xuất giá bán, diện tích, tọa độ `urlMapIframe` từ HTML CafeLand.
  2. **Tiền xử lý và đặc trưng không gian (`src/03_preprocessing.py`, `src/04_spatial_features.py`):** Tra cứu cách dùng `GroupKFold`, sự khác biệt API giữa `h3` v3 (`geo_to_h3`) và v4 (`latlng_to_cell`), và công thức Haversine vector hóa bằng NumPy.
  3. **Trực quan hóa và mô hình hóa (`src/05_eda_visualization.py`, `src/06_modeling.py`):** Tham khảo cú pháp Matplotlib/Seaborn, cấu hình `ColumnTransformer` + `Pipeline` trong scikit-learn, cách xử lý `CategoricalDtype` cho LightGBM/XGBoost và `shap.TreeExplainer`.
  4. **Giao diện và tài liệu (`app.py`, `README.md`, báo cáo):** Tra cứu các thành phần Streamlit (`st.cache_resource`, `st.tabs`, `st.form`, `st.column_config.LinkColumn`), rà soát lỗi chính tả, kiểm tra chéo số liệu giữa code và văn bản báo cáo.
- **Phần nhóm tự quyết định, thực hiện và kiểm chứng:**
  - Xác định bài toán, chọn nguồn dữ liệu (CafeLand và Chợ Tốt), trực tiếp chạy thu thập dữ liệu và kiểm tra thủ công các tọa độ POI/ghim mặc định của CafeLand.
  - Quyết định lọc bỏ toàn bộ bản ghi thiếu GPS thực (`cafeland_centroid_fallback`), chọn ngưỡng lọc ngoại lai, quy tắc khử trùng lặp đa tầng, cách chia Train/Test theo thời gian và ngưỡng lọc `VIF < 10`.
  - Lựa chọn 4 mô hình đối sánh, chạy thực nghiệm, đọc và đối chiếu kết quả `metrics_comparison.json`, tự phân tích ưu/nhược điểm.
  - Kiểm thử trực tiếp toàn bộ ứng dụng Streamlit, chỉnh sửa lại mã nguồn và loại bỏ các gợi ý không phù hợp từ AI.
- **Cam kết:** Cả 3 thành viên (Trần Đình Nguyên, Ngô Phước Thiên, Nguyễn Hải Đăng) đều hiểu rõ toàn bộ quy trình, mã nguồn, ý nghĩa chỉ số và sẵn sàng trả lời vấn đáp trực tiếp trước giảng viên.
