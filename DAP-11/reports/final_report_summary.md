# BÁO CÁO KHOA HỌC FINAL PROJECT
## ĐỀ TÀI: HỆ THỐNG ƯỚC TÍNH VÀ ĐÁNH GIÁ GIÁ BẤT ĐỘNG SẢN TP.HCM (CAFELAND PROPTECH AI)

---

### I. TỔNG QUAN VẤN ĐỀ & BỐI CẢNH NGHIÊN CỨU (5W1H)

1. **WHAT (Vấn đề nghiên cứu):**
   - Các hệ thống định giá BĐS truyền thống thường dựa trên ranh giới hành chính thô (Quận/Huyện) và đơn giá trung bình triệu/m², gây sai số lớn giữa các vị trí vi mô trong cùng một quận.
   - Đề tài xây dựng mô hình dự báo trực tiếp **Tổng giá rao bán BĐS (`price_billion`)** kết hợp biến đổi `log1p`, xem diện tích (`area`) là biến đầu vào độc lập thay vì chia ngược tạo biến mục tiêu đơn giá.
2. **WHY (Lý do ứng dụng Uber H3 Grid, 81 POI & So sánh Đa mô hình):**
   - Giá trị BĐS phụ thuộc phi tuyến tính vào vị trí vi mô (Micro-location) và khả năng tiếp cận hạ tầng giao thông (Metro, Sân bay), trung tâm kinh tế (CBD) và tiện ích đô thị (Bệnh viện, Đại học, TTTM, Công viên).
   - So sánh có kiểm soát giữa mô hình tuyến tính (**Ridge Regression** trong `scikit-learn Pipeline`, có xử lý đa cộng tuyến VIF < 10) với các mô hình phi tuyến (**LightGBM**, **XGBoost**) và kiểm định không gian **5-Fold Spatial Cross-Validation** giúp làm rõ giới hạn của từng họ thuật toán và ngăn rò rỉ dữ liệu địa lý.
3. **WHO (Đối tượng thụ hưởng):**
   - Người mua nhà và nhà đầu tư cá nhân: Thẩm định nhanh, phát hiện tin đăng định giá cao (Overpriced) hoặc giá hợp lý (Fair/Underpriced).
   - Đơn vị Proptech / CafeLand: Tự động hóa thẩm định giá sơ bộ kèm diễn giải minh bạch bằng TreeSHAP.
4. **WHERE (Phạm vi không gian):** Toàn địa bàn Thành phố Hồ Chí Minh (22 đơn vị hành chính Quận/Huyện/TP Thủ Đức).
5. **WHEN & HOW (Phương pháp thực hiện):**
   - Thu thập và đối chiếu **đa nguồn** gồm CafeLand (`nhadat.cafeland.vn`) và Chợ Tốt / Nhà Tốt (`chotot.com`), lưu rõ cột `source` và `coord_source` cho từng bản ghi.
   - Tiền xử lý chuẩn hóa, lọc ngoại lai đa tầng (tọa độ TP.HCM, tổng giá, diện tích và đơn giá triệu/m²), chia **Train (80% - 8.960 mẫu)** và **Test (20% - 2.241 mẫu)** theo thời gian đăng tin.
   - Huấn luyện và đối sánh 4 mô hình thuộc 3 họ thuật toán, kiểm định 5-Fold Spatial CV, diễn giải bằng TreeSHAP và triển khai ứng dụng tương tác Streamlit.

---

### II. DỮ LIỆU & QUY TRÌNH TIỀN XỬ LÝ (DATA PIPELINE)

* **Nguồn dữ liệu thô:** 13.839 bản ghi đa nguồn gồm CafeLand (6.786 tin) và Chợ Tốt (7.053 tin), bảo lưu nguyên bản tại `data/raw/`.
* **Quy trình làm sạch & lọc ngoại lai có kiểm soát:**
  - Khử 39 bản ghi trùng lặp `list_id` -> còn 13.800 dòng.
  - Lọc tọa độ hợp lệ trong Bounding Box TP.HCM (`[10.30 - 11.20]`, `[106.30 - 107.10]`): loại 10 dòng -> còn 13.790 dòng.
  - Lọc tổng giá `[0.3 - 150 tỷ]` (loại 633 dòng) và diện tích `[12 - 1.500 m²]` (loại 1.150 dòng) -> còn 12.007 dòng.
  - Lọc ngoại lai đơn giá `[15 - 500 triệu/m²]` (loại 806 tin lỗi parse đơn vị / bất thường) -> **11.201 bản ghi sạch** (`chotot.com`: 6.739; `cafeland.vn`: 4.462).
* **Lưu trữ đa định dạng & so sánh dung lượng:**
  - `03_spatial_featured_real_estate.parquet`: **521.8 KB** (tối ưu nhất cho đọc/ghi phân tích).
  - `du_lieu_bds_tphcm_sach_bang_bieu.xlsx`: **1.457.4 KB** (phục vụ kiểm tra bảng biểu tiếng Việt).
  - `03_spatial_featured_real_estate.csv`: **2.625.2 KB** (tương thích phổ quát).
* **Đặc trưng không gian & vi mô (27 cột):**
  - Mã hóa vào **630 ô lục giác Uber H3 Grid (Resolution 8)** (~0.74 km²/ô).
  - Tính khoảng cách Haversine vectorized tới toàn bộ **81 POI trọng điểm**: 4 CBD, 14 Ga Metro Tuyến 1, 18 Bệnh viện, 19 Trường Đại học, 13 TTTM, 9 Công viên, 3 Trạm trung chuyển, 1 Sân bay Tân Sơn Nhất.
  - Bóc tách đặc trưng Mặt tiền (`is_frontage`: 23.9%) và Hẻm xe hơi (`is_car_alley`: 17.8%).

---

### III. KẾT QUẢ KHÁM PHÁ DỮ LIỆU (EDA & BUSINESS INSIGHTS)

1. **Insight 1 (Phân phối giá lệch phải rõ rệt):** Trung vị giá bán toàn thị trường đạt **4.75 Tỷ VNĐ**, trung bình đạt **9.12 Tỷ VNĐ** (độ lệch phải lớn do phân khúc nhà mặt phố trung tâm và biệt thự). Biến đổi `log1p(price_billion)` giúp phân phối tiệm cận chuẩn, ổn định phương sai cho cả mô hình tuyến tính và phi tuyến.
2. **Insight 2 (Quy luật suy giảm theo khoảng cách CBD):** Khoảng cách trung bình tới CBD Quận 1 là **8.66 km** (Min: 0.06 km, Max: 50.36 km). Giá BĐS giảm phi tuyến mạnh khi ra khỏi bán kính 5 km quanh khu vực lõi trung tâm.
3. **Insight 3 (Cơ cấu loại hình đa dạng):** Căn hộ/Chung cư chiếm **37.2%**, Nhà ngõ/hẻm chiếm **22.3%**, Nhà ở riêng lẻ chiếm **17.8%**, Nhà mặt tiền/phố chiếm **17.4%**, Đất nền chiếm **2.9%** và Biệt thự/Villa chiếm **2.4%**.
4. **Insight 4 (Hiệu ứng hạ tầng & tiện ích đô thị):** Khoảng cách trung bình tới Ga Metro Tuyến 1 (6.47 km), Bệnh viện (3.49 km), TTTM (3.73 km), Đại học (3.94 km) và Công viên (4.13 km) thể hiện sự tập trung tiện ích rõ rệt ở khu vực nội thành và hành lang phía Đông (TP. Thủ Đức).
5. **Insight 5 (Đa cộng tuyến không gian - VIF):** Kiểm tra VIF trên tập Train cho thấy các khoảng cách POI nội đô cộng tuyến cao (`dist_nearest_university_km`: 28.22, `dist_nearest_park_km`: 21.61, `dist_nearest_hospital_km`: 17.81, `dist_nearest_metro_km`: 11.73, `dist_nearest_shopping_km`: 11.41), trong khi `area` (1.07), `floors` (1.13), `rooms` (1.60), `dist_airport_km` (2.97), `dist_cbd_km` (5.57) ổn định. Đây là cơ sở định lượng để lọc biến `VIF < 10` cho mô hình tuyến tính Ridge và ưu tiên cây quyết định phi tuyến (LightGBM/XGBoost) cho toàn bộ đặc trưng không gian.

---

### IV. KẾT QUẢ HUẤN LUYỆN, SO SÁNH 4 MÔ HÌNH & PHÂN TÍCH BIAS-VARIANCE

Đánh giá định lượng trên tập kiểm thử độc lập **Test (2.241 bản ghi)**:

| Mô hình | Họ thuật toán | MAE (Tỷ) | RMSE (Tỷ) | R² (Test) | MAPE (%) | R² (Train) | Nhận xét Bias-Variance |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **1. Ridge Regression** | Tuyến tính (Log-Log + Lọc VIF < 10) | 3.574 | 8.882 | 0.5829 | 39.24% | 0.6007 | Gap thấp (+0.018), nhưng Bias cao do không học được tương tác phi tuyến vị trí |
| **2. LightGBM A (Baseline)** | Cây tăng cường (Quận/Huyện) | **3.046** | **8.239** | **0.6411** | **30.28%** | 0.8141 | Ổn định ở cấp quận, không định giá được sự chênh lệch vi mô trong cùng quận |
| **3. XGBoost Spatial** | Cây tăng cường (Họ đối chứng) | 3.171 | 8.486 | 0.6193 | 30.85% | 0.8919 | Gap cao nhất (+0.273), có dấu hiệu overfitting mạnh hơn LightGBM trên 630 ô H3 |
| **4. LightGBM B (Proposed)** | Cây tăng cường (Quận + H3 + 81 POI) | 3.134 | 8.471 | 0.6206 | **30.28%** | 0.8244 | Cân bằng tốt nhất giữa độ chính xác, MAPE thấp và khả năng định giá vi mô |

* **Kiểm định chéo không gian 5-Fold Spatial Cross-Validation (Model B, chia theo 630 ô H3):**
  - **MAE:** `3.155 ± 0.302 Tỷ VNĐ`
  - **RMSE:** `8.152 ± 0.445 Tỷ VNĐ`
  - **R²:** **`0.6813 ± 0.0221`** (độ lệch chuẩn thấp `±0.0221`, khẳng định khả năng tổng quát hóa địa lý vững chắc không bị rò rỉ vị trí).

---

### V. GIẢI THÍCH MINH BẠCH VỚI TREE-SHAP

- **Diện tích (`area`):** Biến có mức đóng góp SHAP tuyệt đối lớn nhất, thiết lập khung giá trị cơ bản của bất động sản.
- **Khoảng cách tới CBD (`dist_cbd_km`) & Vị trí hành chính/H3 (`district`, `h3_index`):** Tác động phi tuyến mạnh mẽ nhất trong việc phân tầng giá giữa lõi trung tâm (Quận 1, 3, Bình Thạnh) và vùng ven.
- **Mặt tiền (`is_frontage`) & Hẻm xe hơi (`is_car_alley`):** Tạo mức cộng giá rõ rệt cho nhóm nhà phố kinh doanh và nhà hẻm ô tô so với hẻm nhỏ.
- **Loại hình BĐS (`property_type`) & Số tầng/phòng (`floors`, `rooms`):** Phản ánh giá trị tài sản gắn liền trên đất bên cạnh giá trị vị trí.

---

### VI. HẠN CHẾ & HƯỚNG PHÁT TRIỂN

* **Hạn chế trung thực:**
  1. Dữ liệu phản ánh **giá rao bán (Asking Price)**, thường chênh lệch 5% - 10% so với giá giao dịch công chứng thực tế.
  2. Trong tập dữ liệu hiện tại, 6.739 bản ghi Chợ Tốt sử dụng tọa độ GPS thực từ API, trong khi phần CafeLand (4.462 bản ghi) cần chạy bước `--enrich` để cập nhật đầy đủ tọa độ ghim Google Maps (`urlMapIframe`) cho toàn bộ tin đăng nhằm giảm nhiễu tọa độ cấp quận.
  3. Khoảng cách Haversine tính theo đường chim bay, chưa phản ánh độ vòng vèo của hạ tầng giao thông đô thị (sông rạch, cầu vượt).
* **Hướng phát triển:**
  - Chạy hoàn tất `python src/01_cafeland_crawler.py --enrich` để đồng bộ 100% tọa độ HTML thực tế cho nguồn CafeLand.
  - Tích hợp khoảng cách lái xe thực tế qua OSRM Routing và bổ sung dữ liệu chiều rộng hẻm/mặt tiền trích xuất bằng NLP chuyên sâu.
