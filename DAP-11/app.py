"""
Ứng dụng Web Dự Đoán & Phân Tích Giá Bất Động Sản TP.HCM (Streamlit)
Đồ án cuối kỳ Lập Trình Phân Tích Dữ Liệu - Nhóm DAP-11
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import h3

os.chdir(os.path.dirname(os.path.abspath(__file__)))
st.set_page_config(
    page_title="Dự Đoán Giá BĐS TP.HCM - Nhóm DAP-11",
    layout="wide",
)

# Tọa độ trung tâm 22 đơn vị hành chính TP.HCM
DISTRICT_CENTROIDS = {
    'Quận 1': (10.7769, 106.7009), 'Quận 3': (10.7844, 106.6845),
    'Quận 4': (10.7578, 106.7013), 'Quận 5': (10.7540, 106.6634),
    'Quận 6': (10.7465, 106.6353), 'Quận 7': (10.7340, 106.7218),
    'Quận 8': (10.7241, 106.6286), 'Quận 10': (10.7716, 106.6674),
    'Quận 11': (10.7629, 106.6500), 'Quận 12': (10.8672, 106.6412),
    'Quận Bình Thạnh': (10.8106, 106.7091), 'Quận Gò Vấp': (10.8387, 106.6653),
    'Quận Phú Nhuận': (10.7992, 106.6803), 'Quận Tân Bình': (10.8015, 106.6526),
    'Quận Tân Phú': (10.7901, 106.6281), 'Quận Bình Tân': (10.7654, 106.6039),
    'Thành phố Thủ Đức': (10.8494, 106.7716), 'Huyện Bình Chánh': (10.6875, 106.5939),
    'Huyện Củ Chi': (11.0067, 106.5132), 'Huyện Hóc Môn': (10.8841, 106.5916),
    'Huyện Nhà Bè': (10.6953, 106.7287), 'Huyện Cần Giờ': (10.4114, 106.9546),
}

PROPERTY_TYPES = [
    "Nhà mặt tiền / Phố",
    "Nhà ngõ / Hẻm",
    "Căn hộ / Chung cư",
    "Biệt thự / Villa",
    "Đất nền / Đất thổ cư",
    "Nhà ở riêng lẻ",
]

LEGAL_OPTIONS = [
    "Sổ hồng / Sổ đỏ",
    "Hợp đồng mua bán (HĐMB)",
    "Chưa công bố / Đang chờ sổ",
    "Giấy tờ khác / Viết tay",
]


@st.cache_resource
def load_resources():
    model_a = joblib.load('models/model_a_baseline.pkl')
    model_b = joblib.load('models/model_b_spatial.pkl')
    metrics = json.load(open('models/metrics_comparison.json', encoding='utf-8'))
    meta = json.load(open('models/feature_metadata.json', encoding='utf-8'))
    df = pd.read_csv('data/processed/03_spatial_featured_real_estate.csv', low_memory=False)

    # Đọc tiêu đề và đường dẫn gốc của tin rao để gắn link gợi ý
    url_map = {}
    title_map = {}
    if os.path.exists('data/raw/01_raw_crawled_cafeland.csv'):
        cf_raw = pd.read_csv('data/raw/01_raw_crawled_cafeland.csv', usecols=['list_id', 'subject', 'url'], low_memory=False)
        for _, r in cf_raw.dropna(subset=['list_id']).iterrows():
            lid = str(r['list_id'])
            if pd.notna(r['url']):
                url_map[lid] = str(r['url'])
            if pd.notna(r['subject']):
                title_map[lid] = str(r['subject'])
    if os.path.exists('data/raw/01_raw_crawled_chotot.csv'):
        ct_raw = pd.read_csv('data/raw/01_raw_crawled_chotot.csv', usecols=['list_id', 'subject'], low_memory=False)
        for _, r in ct_raw.dropna(subset=['list_id']).iterrows():
            raw_id = str(int(r['list_id'])) if isinstance(r['list_id'], float) else str(r['list_id'])
            lid = 'ct_' + raw_id
            url_map[lid] = f"https://www.nhatot.com/{raw_id}.htm"
            if pd.notna(r['subject']):
                title_map[lid] = str(r['subject'])

    df['title'] = df['list_id'].astype(str).map(title_map).fillna('Tin đăng BĐS')
    # Chỉ gắn link mở trực tiếp cho các tin CafeLand đã xác thực còn hoạt động (tránh link 404 khi demo)
    is_live_cf = df['coord_source'] == 'cafeland_html_iframe'
    df['listing_url'] = np.where(is_live_cf, df['list_id'].astype(str).map(url_map).fillna(''), '')

    pois = []
    geo = json.load(open('data/spatial_poi/hcm_pois.geojson', encoding='utf-8'))
    for f in geo.get('features', []):
        lon, lat = f['geometry']['coordinates']
        pois.append({'name': f['properties']['name'], 'type': f['properties']['type'], 'lat': lat, 'lon': lon})
    return model_a, model_b, metrics, meta, pois, df


def haversine(lat1, lon1, lat2, lon2):
    dlat = np.radians(lat2 - lat1)
    dlon = np.radians(lon2 - lon1)
    a = np.sin(dlat / 2) ** 2 + np.cos(np.radians(lat1)) * np.cos(np.radians(lat2)) * np.sin(dlon / 2) ** 2
    return float(6371.0 * 2 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0))))


def nearest_poi_distances(lat, lon, pois):
    nearest = {k: {'name': k, 'dist': 999.0} for k in ['CBD', 'Metro', 'Hospital', 'University', 'Shopping', 'Park', 'Airport']}
    nearest['CBD'] = {'name': 'CBD Quận 1 (Chợ Bến Thành)', 'dist': round(haversine(lat, lon, 10.7725, 106.6980), 2)}
    for p in pois:
        t = p['type']
        if t in nearest and t != 'CBD':
            d = haversine(lat, lon, p['lat'], p['lon'])
            if d < nearest[t]['dist']:
                nearest[t] = {'name': p['name'], 'dist': round(d, 2)}
    return nearest


def predict_models(model_a, model_b, meta, row_dict):
    cats = meta.get('category_levels', {})

    def prep_df(cols):
        d = pd.DataFrame([{c: row_dict[c] for c in cols}])
        for c in ['property_type', 'legal_status', 'district', 'h3_index']:
            if c in d.columns and c in cats:
                d[c] = d[c].astype(pd.CategoricalDtype(categories=cats[c]))
        return d

    pred_a = float(np.expm1(model_a.predict(prep_df(meta['features_a']))[0]))
    pred_b = float(np.expm1(model_b.predict(prep_df(meta['features_b']))[0]))
    return pred_a, pred_b


# ----------------- TẢI DỮ LIỆU & TIÊU ĐỀ -----------------
model_a, model_b, metrics, meta, pois, df_market = load_resources()
sp_cv = metrics.get('spatial_cv_model_b', {})

st.title("Hệ Thống Dự Đoán & Phân Tích Giá Bất Động Sản TP.HCM")
st.caption("Đồ án cuối kỳ Học phần Lập Trình Phân Tích Dữ Liệu | Nhóm DAP-11")

k1, k2, k3, k4 = st.columns(4)
k1.metric("Dữ liệu sạch đa nguồn", f"{len(df_market):,} tin")
k2.metric("Phạm vi hành chính", f"{df_market['district'].nunique()} Quận/Huyện")
k3.metric("Lưới không gian Uber H3", f"{df_market['h3_index'].nunique()} ô (81 POI)")
k4.metric("5-Fold Spatial CV (R²)", f"{sp_cv.get('r2_mean', 0.6924):.4f}")

st.divider()

# ----------------- 3 TAB CHÍNH -----------------
tab1, tab2, tab3 = st.tabs([
    "1. Dự Đoán Giá BĐS",
    "2. Khám Phá Thị Trường & EDA",
    "3. So Sánh 4 Mô Hình & Dữ Liệu",
])

# ================= TAB 1: DỰ ĐOÁN GIÁ =================
with tab1:
    st.subheader("Chọn vị trí và nhập thông số bất động sản")

    # Chọn Quận/Huyện -> tự lọc danh sách Phường/Xã thực tế thuộc Quận đó
    loc_c1, loc_c2 = st.columns(2)
    district = loc_c1.selectbox("Quận / Huyện", list(DISTRICT_CENTROIDS.keys()), index=16)
    dist_sub = df_market[df_market['district'] == district]
    ward_counts = dist_sub[dist_sub['ward_name'] != 'Không xác định']['ward_name'].value_counts()
    ward_options = ["Toàn " + district] + ward_counts.index.tolist()
    ward = loc_c2.selectbox("Phường / Xã (chọn chi tiết để định vị chính xác hơn)", ward_options)

    with st.form("valuation_form", border=True):
        r1c1, r1c2, r1c3 = st.columns(3)
        prop_type = r1c1.selectbox("Loại hình BĐS", PROPERTY_TYPES, index=0)
        legal_status = r1c2.selectbox("Tình trạng pháp lý", LEGAL_OPTIONS, index=0)
        area = r1c3.number_input("Diện tích (m²)", min_value=12.0, max_value=1500.0, value=85.0, step=5.0)

        r2c1, r2c2, r2c3, r2c4 = st.columns(4)
        rooms = r2c1.number_input("Số phòng ngủ", min_value=1, max_value=15, value=3, step=1)
        toilets = r2c2.number_input("Số WC", min_value=1, max_value=15, value=2, step=1)
        floors = r2c3.number_input("Số tầng", min_value=1, max_value=10, value=3, step=1)
        asking_price = r2c4.number_input("Giá rao bán (Tỷ, 0 = bỏ qua)", min_value=0.0, max_value=150.0, value=10.0, step=0.5)

        r3c1, r3c2 = st.columns(2)
        is_frontage = int(r3c1.checkbox("Mặt tiền đường", value=True))
        is_car_alley = int(r3c2.checkbox("Hẻm xe hơi", value=False))

        st.form_submit_button("Tính Giá Dự Đoán & Gợi Ý Tin Đăng", type="primary", width="stretch")

    # Xác định tọa độ (ưu tiên tọa độ trung vị thực tế của Phường/Xã đã chọn)
    if ward != "Toàn " + district:
        ward_sub = dist_sub[dist_sub['ward_name'] == ward]
        real_gps = ward_sub[ward_sub['coord_source'] != 'cafeland_centroid_fallback']
        coord_pool = real_gps if len(real_gps) > 0 else ward_sub
        lat = float(coord_pool['latitude'].median())
        lon = float(coord_pool['longitude'].median())
        loc_label = f"{ward}, {district}"
    else:
        lat, lon = DISTRICT_CENTROIDS[district]
        loc_label = district

    if hasattr(h3, 'latlng_to_cell'):
        h3_hex = h3.latlng_to_cell(lat, lon, 8)
    else:
        h3_hex = h3.geo_to_h3(lat, lon, 8)
    nearest = nearest_poi_distances(lat, lon, pois)

    row_input = {
        'area': float(area), 'rooms': float(rooms), 'toilets': float(toilets), 'floors': float(floors),
        'property_type': prop_type, 'legal_status': legal_status, 'district': district,
        'is_frontage': is_frontage, 'is_car_alley': is_car_alley, 'h3_index': h3_hex,
        'dist_cbd_km': nearest['CBD']['dist'], 'dist_nearest_metro_km': nearest['Metro']['dist'],
        'dist_nearest_hospital_km': nearest['Hospital']['dist'], 'dist_nearest_university_km': nearest['University']['dist'],
        'dist_nearest_shopping_km': nearest['Shopping']['dist'], 'dist_nearest_park_km': nearest['Park']['dist'],
        'dist_airport_km': nearest['Airport']['dist'], 'latitude': lat, 'longitude': lon,
    }
    pred_a, pred_b = predict_models(model_a, model_b, meta, row_input)

    same_type_sub = dist_sub[dist_sub['property_type'] == prop_type]
    ref_sub = same_type_sub if len(same_type_sub) >= 3 else dist_sub
    ref_median = float(ref_sub['price_billion'].median()) if len(ref_sub) > 0 else 0.0
    ref_label = f"Trung vị {prop_type} tại {district}" if len(same_type_sub) >= 3 else f"Trung vị chung tại {district}"

    st.subheader(f"Kết quả định giá tại {loc_label}")
    m1, m2, m3 = st.columns(3)
    m1.metric("Giá dự đoán (Model B - H3 & 81 POI)", f"{pred_b:.2f} Tỷ", f"{pred_b * 1000 / area:.1f} Tr/m²")
    m2.metric("Giá đối chứng (Model A - Quận/Huyện)", f"{pred_a:.2f} Tỷ", f"Chênh {pred_b - pred_a:+.2f} Tỷ")
    m3.metric(ref_label, f"{ref_median:.2f} Tỷ", f"{len(ref_sub):,} tin cùng phân khúc")
    st.caption(f"Vị trí định giá: {loc_label} | Tọa độ: `{lat:.5f}, {lon:.5f}` | Ô Uber H3: `{h3_hex}`")

    if asking_price > 0 and pred_b > 0:
        diff_pct = (asking_price - pred_b) / pred_b * 100
        if abs(diff_pct) <= 7:
            st.success(f"Đánh giá giá rao: Hợp lý (chênh {diff_pct:+.1f}% so với mức dự đoán {pred_b:.2f} Tỷ).")
        elif diff_pct > 7:
            st.warning(f"Đánh giá giá rao: Cao hơn thị trường {diff_pct:+.1f}% (nên thương lượng về vùng {pred_b:.2f} Tỷ).")
        else:
            st.info(f"Đánh giá giá rao: Tốt hơn thị trường {abs(diff_pct):.1f}% (thấp hơn dự đoán {pred_b - asking_price:.2f} Tỷ).")

    # Gợi ý 5 tin rao thực tế gần vị trí & phù hợp nhất (ưu tiên tin CafeLand còn sống để bấm mở được ngay)
    st.markdown(f"**5 tin rao thực tế gần {loc_label} & phù hợp nhất ({prop_type}):**")
    live_same = ref_sub[ref_sub['listing_url'] != '']
    live_dist = dist_sub[dist_sub['listing_url'] != '']
    if len(live_same) >= 3:
        comp = live_same.copy()
    elif len(live_dist) >= 3:
        comp = live_dist.copy()
    else:
        comp = ref_sub.copy()

    dlat = np.radians(comp['latitude'].values - lat)
    dlon = np.radians(comp['longitude'].values - lon)
    a_hav = np.sin(dlat / 2) ** 2 + np.cos(np.radians(lat)) * np.cos(np.radians(comp['latitude'].values)) * np.sin(dlon / 2) ** 2
    comp['dist_km'] = np.round(6371.0 * 2 * np.arcsin(np.sqrt(np.clip(a_hav, 0.0, 1.0))), 2)
    comp['_has_link'] = (comp['listing_url'] != '').astype(int)
    comp['_same_type'] = (comp['property_type'] == prop_type).astype(int)
    comp['_same_ward'] = (comp['ward_name'] == ward).astype(int)
    comp['_score'] = comp['dist_km'] + (comp['area'] - area).abs() / 25.0 + (comp['price_billion'] - pred_b).abs() / 3.0
    comp_top = comp.sort_values(
        ['_has_link', '_same_type', '_same_ward', '_score'],
        ascending=[False, False, False, True],
    ).head(5)[['title', 'ward_name', 'area', 'price_billion', 'dist_km', 'source', 'listing_url']]
    comp_top.columns = ['Tiêu đề tin rao', 'Phường/Xã', 'DT (m²)', 'Giá (Tỷ)', 'Cách (km)', 'Nguồn', 'Link bài rao']
    st.dataframe(
        comp_top,
        width="stretch",
        hide_index=True,
        column_config={
            "Link bài rao": st.column_config.LinkColumn("Link bài rao", display_text="Mở tin gốc"),
        },
    )
    st.caption("Ghi chú: Dữ liệu huấn luyện là tập lịch sử tại thời điểm thu thập; mục gợi ý ưu tiên hiển thị các tin CafeLand đã xác thực còn hoạt động để tránh lỗi 404.")

    with st.expander("Xem khoảng cách tới 7 nhóm tiện ích POI gần nhất"):
        poi_table = pd.DataFrame([
            {"Tiện ích": k, "Điểm gần nhất": v['name'], "Cự ly (km)": v['dist']}
            for k, v in nearest.items()
        ])
        st.dataframe(poi_table, width="stretch", hide_index=True)

# ================= TAB 2: KHÁM PHÁ THỊ TRƯỜNG & EDA =================
with tab2:
    st.subheader("Thống kê nhanh theo khu vực")
    dist_opts = ["Toàn TP.HCM"] + sorted(df_market['district'].unique().tolist())
    sel_area = st.selectbox("Chọn khu vực phân tích:", dist_opts)
    sub_df = df_market if sel_area == "Toàn TP.HCM" else df_market[df_market['district'] == sel_area]

    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Số lượng tin sạch", f"{len(sub_df):,}")
    s2.metric("Trung vị giá bán", f"{sub_df['price_billion'].median():.2f} Tỷ")
    s3.metric("Đơn giá trung bình", f"{sub_df['price_million_per_m2'].mean():.1f} Tr/m²")
    s4.metric("Diện tích trung vị", f"{sub_df['area'].median():.0f} m²")

    st.markdown(f"**Trung vị giá bán (Tỷ VNĐ) theo Loại hình BĐS tại {sel_area}:**")
    by_type = (
        sub_df.groupby('property_type')['price_billion']
        .median()
        .round(2)
        .sort_values(ascending=True)
        .reset_index()
    )
    by_type.columns = ['Loại hình BĐS', 'Trung vị giá (Tỷ VNĐ)']
    st.bar_chart(
        by_type,
        x='Loại hình BĐS',
        y='Trung vị giá (Tỷ VNĐ)',
        horizontal=True,
        width="stretch",
    )

    st.divider()
    st.subheader("Hệ thống 8 biểu đồ phân tích khám phá (EDA - 300 DPI)")
    eda_charts = {
        "1. Phân phối Giá bán & Biến đổi Log1p": "reports/figures/01_price_distribution.png",
        "2. Diện tích vs Tổng giá theo Loại hình": "reports/figures/02_area_vs_price_scatter.png",
        "3. Phân bố Giá theo 22 Quận/Huyện": "reports/figures/03_district_price_boxplot.png",
        "4. Cơ cấu Loại hình & Pháp lý": "reports/figures/04_property_type_distribution.png",
        "5. Ma trận Tương quan Pearson (Heatmap)": "reports/figures/05_correlation_heatmap.png",
        "6. Mật độ Không gian TP.HCM (Uber H3)": "reports/figures/06_h3_grid_spatial_density.png",
        "7. Khoảng cách POI vs Giá bán": "reports/figures/07_distance_to_poi_distribution.png",
        "8. Trung vị Giá theo Phòng ngủ & Số tầng": "reports/figures/08_rooms_floors_price_bar.png",
    }
    chart_choice = st.selectbox("Chọn biểu đồ cần xem:", list(eda_charts.keys()))
    if os.path.exists(eda_charts[chart_choice]):
        st.image(eda_charts[chart_choice], width="stretch")

# ================= TAB 3: SO SÁNH 4 MÔ HÌNH & DỮ LIỆU =================
with tab3:
    st.subheader("Bảng so sánh 4 mô hình thuộc 3 họ thuật toán (Tập Test: 2.083 BĐS)")
    rows = []
    for label, key in [
        ("1. Ridge Regression (Tuyến tính Log-Log + VIF < 10)", "ridge_linear"),
        ("2. LightGBM A (Baseline: Quận/Huyện)", "model_a"),
        ("3. XGBoost Spatial (Boosting đối chứng)", "xgboost_spatial"),
        ("4. LightGBM B (Đề xuất: Quận + H3 + 81 POI)", "model_b"),
    ]:
        mv = metrics.get(key, {})
        rows.append({
            "Mô hình": label,
            "MAE (Tỷ)": round(mv.get('mae', 0), 3),
            "RMSE (Tỷ)": round(mv.get('rmse', 0), 3),
            "R² (Test)": round(mv.get('r2', 0), 4),
            "MAPE (%)": f"{mv.get('mape', 0):.2f}%",
            "R² (Train)": round(mv.get('train_r2', 0), 4),
        })
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    if sp_cv:
        st.info(
            f"5-Fold Spatial CV (Model B - GroupKFold theo 732 ô H3): "
            f"MAE = {sp_cv['mae_mean']:.3f} ± {sp_cv['mae_std']:.3f} Tỷ | "
            f"RMSE = {sp_cv['rmse_mean']:.3f} ± {sp_cv['rmse_std']:.3f} Tỷ | "
            f"R² = {sp_cv['r2_mean']:.4f} ± {sp_cv['r2_std']:.4f}"
        )

    c_left, c_right = st.columns(2)
    with c_left:
        if os.path.exists('reports/figures/09_model_error_comparison.png'):
            st.image('reports/figures/09_model_error_comparison.png', caption="So sánh sai số 4 mô hình", width="stretch")
    with c_right:
        if os.path.exists('reports/figures/10_shap_summary_plot.png'):
            st.image('reports/figures/10_shap_summary_plot.png', caption="Diễn giải đặc trưng bằng TreeSHAP", width="stretch")

    st.divider()
    with st.expander("Tra cứu & lọc trực tiếp tập dữ liệu sạch (10.413 BĐS)"):
        f1, f2 = st.columns(2)
        sel_dists = f1.multiselect("Lọc theo Quận/Huyện:", sorted(df_market['district'].unique()))
        sel_types = f2.multiselect("Lọc theo Loại hình:", sorted(df_market['property_type'].unique()))
        view = df_market.copy()
        if sel_dists:
            view = view[view['district'].isin(sel_dists)]
        if sel_types:
            view = view[view['property_type'].isin(sel_types)]
        st.caption(f"Hiển thị {min(100, len(view))} / {len(view):,} bản ghi phù hợp")
        show_cols = [
            'source', 'district', 'ward_name', 'property_type', 'area',
            'rooms', 'toilets', 'floors', 'legal_status', 'price_billion', 'price_million_per_m2',
        ]
        view_vn = view[show_cols].head(100).copy()
        view_vn.columns = [
            'Nguồn', 'Quận/Huyện', 'Phường/Xã', 'Loại hình', 'Diện tích (m²)',
            'PN', 'WC', 'Tầng', 'Pháp lý', 'Giá (Tỷ)', 'Đơn giá (Tr/m²)',
        ]
        st.dataframe(view_vn, width="stretch", hide_index=True)
