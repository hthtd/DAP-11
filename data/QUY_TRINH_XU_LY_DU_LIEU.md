# Quy Trình Tiền Xử Lý Dữ Liệu

Tài liệu mô tả các bước chuyển đổi dữ liệu bất động sản TP.HCM từ dạng thô (`data/raw/`) sang bảng dữ liệu sạch **100% có tọa độ GPS thực tế** và bổ sung đặc trưng không gian (`data/processed/`).

## 1. Sơ đồ quy trình

```mermaid
flowchart TD
    A1["01_raw_crawled_cafeland.csv (6.786 dòng, 32 cột)"] --> B
    A2["01_raw_crawled_chotot.csv (7.053 dòng, 26 cột)"] --> B

    B["Bước 1: Tiền xử lý (03_preprocessing.py)<br/>- Gộp 2 nguồn, ưu tiên tọa độ HTML (CafeLand) và GPS API (Chợ Tốt)<br/>- Khử trùng list_id (-39) -> 13.800<br/>- Lọc giữ bản ghi có GPS thực (-4.895) -> 8.905<br/>- Lọc Bounding Box TP.HCM (-10) -> 8.895<br/>- Lọc giá [0.3 - 150 tỷ] (-195) và diện tích [12 - 1.500 m2] (-509) -> 8.191<br/>- Lọc đơn giá [15 - 500 tr/m2] (-325) -> 7.866<br/>- Khử trùng tiêu đề/đăng lại (-23) và trùng nội dung/chéo sàn (-545) -> 7.298<br/>- Tách is_frontage, is_car_alley; chia Train/Test 80/20 theo thời gian<br/>- Điền thiếu rooms/toilets/floors bằng median tập Train"]

    B --> C["02_cleaned_structured_real_estate.csv<br/>(7.298 dòng, 18 cột - 100% GPS thực)"]

    C --> D["Bước 2: Đặc trưng không gian (04_spatial_features.py)<br/>- Mã hóa Uber H3 Res 8 (700 ô)<br/>- Tính khoảng cách Haversine tới CBD và 6 nhóm POI (từ bộ 81 POI)<br/>- Chia 5 spatial fold bằng GroupKFold theo h3_index<br/>- Lưu CSV, Parquet và Excel"]

    D --> E["03_spatial_featured_real_estate.csv / .parquet<br/>(7.298 dòng, 27 cột)"]
    E --> F["04_train_spatial.csv (5.838 dòng, 80%)<br/>05_test_spatial.csv (1.460 dòng, 20%)"]
```

## 2. Minh họa trước và sau xử lý

| Trường thông tin | Dữ liệu thô | Sau xử lý (`03_spatial_featured_real_estate.csv`) | Cách xử lý |
| :--- | :--- | :--- | :--- |
| Tiêu đề / Mô tả | `Bán nhà HXH Nguyễn Hữu Thọ Q7, 4 tầng, sổ hồng riêng!` | Không lưu trong bảng sạch (giữ ở file raw) | Trích xuất đặc trưng bằng Regex rồi bỏ cột văn bản dài |
| Giá niêm yết | `8500000000` | `8.5` (`price_billion`) | Chia cho 10^9, làm tròn 3 chữ số |
| Diện tích | `64.0` | `64.0` (`area`) | Ép kiểu float, lọc trong [12 - 1.500] m² |
| Đơn giá | Chưa chuẩn hóa | `132.81` (`price_million_per_m2`) | Tính `(price_billion * 1000) / area`, lọc [15 - 500] |
| Loại hình BĐS | `category_id: 1020`, có chữ `HXH` | `Nhà ngõ / Hẻm` (`property_type`) | Ánh xạ qua `clean_property_type()` |
| Pháp lý | `property_legal_document: 1` | `Sổ hồng / Sổ đỏ` (`legal_status`) | Ánh xạ qua `LEGAL_MAP` |
| Vị trí hành chính | `area_name: "Quận 7"` | `district: "Quận 7"` | Chuẩn hóa 22 đơn vị hành chính qua `DISTRICT_FIX` |
| Mặt tiền / Hẻm xe hơi | Nằm trong văn bản mô tả | `is_frontage: 0`, `is_car_alley: 1` | Khớp từ khóa Regex |
| Tọa độ GPS | `10.7412, 106.7028` | `10.7412, 106.7028` | Chỉ giữ GPS thực (`chotot_api_gps` / `cafeland_html_iframe`), lọc trong TP.HCM |
| Ô lưới H3 | Chưa có | `8830e1ca27fffff` (`h3_index`) | Mã hóa Uber H3 Resolution 8 |
| Khoảng cách POI | Chưa có | `dist_cbd_km`, `dist_nearest_metro_km`, ... | Haversine vectorized bằng NumPy (km) |

## 3. Danh mục các file dữ liệu

| Tập tin | Số dòng | Số cột | Dung lượng | Ghi chú |
| :--- | :---: | :---: | :---: | :--- |
| `data/raw/01_raw_crawled_cafeland.csv` | 6.786 | 32 | 4.963.5 KB | Dữ liệu thô CafeLand (đã có 3 cột tọa độ HTML) |
| `data/raw/01_raw_crawled_chotot.csv` | 7.053 | 26 | 6.013.3 KB | Dữ liệu thô Chợ Tốt qua API (có GPS thực) |
| `data/raw/01_raw_crawled_fulltext.csv` | 13.839 | 26 | 10.047.7 KB | File gộp cột chung của hai nguồn |
| `data/processed/02_cleaned_structured_real_estate.csv` | 7.298 | 18 | 1.347.0 KB | Dữ liệu sạch 100% GPS thực (Chợ Tốt: 6.195; CafeLand: 1.103) |
| `data/processed/03_spatial_featured_real_estate.csv` | 7.298 | 27 | 1.728.1 KB | Bổ sung 700 ô H3, 7 cột POI và `spatial_fold` |
| `data/processed/03_spatial_featured_real_estate.parquet` | 7.298 | 27 | 332.5 KB | Nhỏ hơn ~5.20 lần so với CSV |
| `data/processed/du_lieu_bds_tphcm_sach_bang_bieu.xlsx` | 7.298 | 27 | 952.0 KB | Tiêu đề cột tiếng Việt phục vụ kiểm tra bảng |
| `data/processed/04_train_spatial.csv` | 5.838 | 27 | 1.386.9 KB | Tập huấn luyện (80% theo thời gian) |
| `data/processed/05_test_spatial.csv` | 1.460 | 27 | 341.5 KB | Tập kiểm thử (20% theo thời gian) |

## 4. Khả năng tái lập

Chạy lần lượt các script trong `src/` (hoặc qua `python run_pipeline.py`) để tái tạo toàn bộ các file trên từ `data/raw/`.
