# Tóm Tắt Báo Cáo Đồ Án Cuối Kỳ (Nhóm DAP-11)

Đề tài: Hệ thống ước tính và đánh giá giá bất động sản TP.HCM (100% tọa độ GPS thực tế).

## 1. Tổng quan bài toán (5W1H)

1. **What:** Xây dựng mô hình dự báo trực tiếp tổng giá rao bán (`price_billion`, kết hợp biến đổi `log1p`) thay vì chỉ dùng đơn giá trung bình theo quận/huyện.
2. **Why:** Giá BĐS phụ thuộc phi tuyến vào vị trí vi mô và khoảng cách tới hạ tầng, tiện ích. So sánh mô hình tuyến tính (Ridge Regression với `VIF < 10`) và phi tuyến (LightGBM, XGBoost) kèm 5-Fold Spatial Cross-Validation giúp đánh giá đúng khả năng tổng quát hóa địa lý.
3. **Who:** Người mua nhà, nhà đầu tư cá nhân muốn tham khảo mức giá hợp lý và đội ngũ phát triển nền tảng BĐS.
4. **Where:** 22 đơn vị hành chính thuộc TP.HCM (Quận, Huyện và TP. Thủ Đức).
5. **When & How:** Thu thập 13.839 tin thô từ CafeLand và Chợ Tốt, lọc giữ 100% bản ghi có GPS thực và làm sạch còn **7.298 bản ghi**, chia Train (80% - **5.838**) và Test (20% - **1.460**) theo thời gian đăng tin, huấn luyện 4 mô hình, diễn giải bằng TreeSHAP và triển khai giao diện Streamlit (`app.py`).

## 2. Dữ liệu và tiền xử lý

- **Nguồn thô:** 13.839 bản ghi gồm CafeLand (6.786 dòng, 32 cột) và Chợ Tốt (7.053 dòng, 26 cột).
- **Các bước lọc:**
  - Khử trùng `list_id`: loại 39 dòng -> còn 13.800.
  - Lọc giữ bản ghi có GPS thực (loại `cafeland_centroid_fallback`): loại 4.895 dòng -> còn 8.905.
  - Lọc tọa độ TP.HCM (`[10.30 - 11.20]`, `[106.30 - 107.10]`): loại 10 dòng -> còn 8.895.
  - Lọc tổng giá `[0.3 - 150 tỷ]` (loại 195) và diện tích `[12 - 1.500 m²]` (loại 509) -> còn 8.191.
  - Lọc đơn giá `[15 - 500 triệu/m²]`: loại 325 dòng -> còn 7.866.
  - Khử trùng tiêu đề/đăng lại: loại 23 dòng -> còn 7.843.
  - Khử trùng nội dung/chéo sàn (ưu tiên giữ GPS thực): loại 545 dòng -> **7.298 bản ghi sạch** (`chotot.com`: **6.195**; `cafeland.vn`: **1.103**).
- **Độ phủ tọa độ GPS thực:** **7.298 / 7.298 mẫu (100%)**, gồm `6.195` `chotot_api_gps` và `1.103` `cafeland_html_iframe`.
- **Đặc trưng không gian (27 cột):** **700 ô lục giác Uber H3 Resolution 8** (~0.74 km²/ô) và khoảng cách Haversine tới Chợ Bến Thành (CBD Quận 1) cùng 6 nhóm tiện ích trong bộ 81 POI (4 CBD, 14 ga Metro Tuyến 1, 18 bệnh viện, 19 đại học, 13 TTTM, 9 công viên, 3 trạm trung chuyển, 1 sân bay).
- **Dung lượng lưu trữ:** Parquet `332.5 KB` (nhỏ hơn ~5.20 lần CSV), Excel `952.0 KB`, CSV `1.728.1 KB`.

## 3. Kết quả khám phá dữ liệu (EDA)

1. **Phân phối giá:** Trung vị **4.00 tỷ VNĐ**, trung bình **5.84 tỷ VNĐ** (độ lệch chuẩn `8.66`, min `0.30`, max `150.00` tỷ). Biến đổi `log1p(price_billion)` giúp phân phối gần chuẩn hơn và ổn định sai số.
2. **Diện tích & đơn giá:** Diện tích trung vị **60.0 m²** (TB `69.64 m²`, max `1.300 m²`). Đơn giá trung vị **69.13 triệu/m²** (TB `84.26 triệu/m²`). Tỷ lệ mặt tiền (`is_frontage`) là **20.3%**, hẻm xe hơi (`is_car_alley`) là **17.1%**.
3. **Cơ cấu loại hình:** Căn hộ/Chung cư **43.2%**, Nhà ngõ/hẻm **23.3%**, Nhà ở riêng lẻ **16.6%**, Nhà mặt tiền/phố **14.4%**, Đất nền **1.4%**, Biệt thự/Villa **1.2%**.
4. **Pháp lý:** Chưa công bố / Đang chờ sổ **69.4%**, Sổ hồng / Sổ đỏ **28.4%**, HĐMB **1.7%**, Giấy tờ khác **0.4%**.
5. **Khoảng cách POI trung bình:** CBD Quận 1 **8.78 km** (min `0.07`, max `64.44` km), sân bay **8.78 km**, Metro **7.48 km**, đại học **4.57 km**, công viên **4.52 km**, bệnh viện **3.98 km**, TTTM **3.71 km**.
6. **Đa cộng tuyến (VIF trên tập Train):** 4 biến POI nội đô có `VIF > 10` (`dist_nearest_university_km`: 23.08, `dist_nearest_park_km`: 18.93, `dist_nearest_hospital_km`: 15.23, `dist_nearest_shopping_km`: 10.61). Các biến ổn định (`VIF < 10`, được giữ trong Ridge) gồm `dist_nearest_metro_km` (9.62), `dist_cbd_km` (7.10), `dist_airport_km` (2.47), `toilets` (2.25), `rooms` (2.18), `floors` (1.16), `area` (1.07).

## 4. Kết quả huấn luyện và so sánh 4 mô hình

Đánh giá trên tập Test độc lập (**1.460 bản ghi**):

| Mô hình | MAE (Tỷ) | RMSE (Tỷ) | R² (Test) | MAPE (%) | R² (Train) | Nhận xét |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| 1. Ridge Regression | 2.059 | 5.774 | 0.5625 | 32.49% | 0.6035 | Chênh Train-Test thấp (+0.041), nhưng bias cao do mô hình tuyến tính |
| 2. LightGBM A (Baseline) | 1.847 | 5.879 | 0.5465 | 25.44% | 0.8471 | Không phân biệt được vị trí vi mô trong cùng quận |
| 3. XGBoost Spatial | 1.635 | 5.032 | 0.6677 | 23.06% | 0.9160 | Cải thiện rõ so với Model A nhưng chênh Train-Test lớn nhất (+0.248) |
| 4. LightGBM B (Đề xuất) | 1.637 | 4.842 | 0.6924 | 22.99% | 0.8694 | Tốt nhất trên RMSE, R² Test và MAPE; giảm 11.38% MAE so với Model A |

- **5-Fold Spatial Cross-Validation (LightGBM B, trên tập Train 5.838 mẫu / 658 ô H3):**
  - MAE: `1.737 ± 0.207 tỷ VNĐ`
  - RMSE: `4.795 ± 0.989 tỷ VNĐ`
  - R²: `0.6843 ± 0.0692`

## 5. Diễn giải đặc trưng bằng TreeSHAP

- `area` đóng góp lớn nhất vào khung giá dự đoán.
- `dist_cbd_km`, `district` và `h3_index` phân tầng giá giữa khu vực trung tâm và vùng ven.
- `is_frontage`, `is_car_alley`, `property_type`, `floors`, `rooms` điều chỉnh mức giá theo đặc tính tài sản.

## 6. Hạn chế và hướng phát triển

- **Hạn chế:**
  1. Dữ liệu là giá rao bán (asking price), có thể chênh lệch 5-10% so với giá giao dịch thực tế.
  2. Do lọc bỏ các tin CafeLand không có GPS thực (`4.895` dòng thô), tỷ trọng tập sạch nghiêng về Chợ Tốt (`6.195` so với `1.103` CafeLand).
  3. Khoảng cách Haversine tính theo đường chim bay, chưa tính lộ trình giao thông thực tế.
- **Hướng phát triển:**
  1. Bổ sung geocoding theo địa chỉ đường/phường (Nominatim/Goong API) để khôi phục nhóm tin CafeLand thiếu GPS.
  2. Thay khoảng cách đường chim bay bằng thời gian/quãng đường di chuyển qua OSRM Routing và trích xuất thêm bề rộng mặt tiền, chiều rộng hẻm.
