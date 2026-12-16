"""
Module 04: Tạo đặc trưng không gian (Uber H3 Grid Res 8 + Khoảng cách 81 POI + 5 Spatial Folds)
Lưu dữ liệu đa định dạng: CSV, Parquet và Excel (so sánh dung lượng lưu trữ).
"""

import os
import sys
import numpy as np
import pandas as pd
import geopandas as gpd
import h3
from sklearn.model_selection import GroupKFold

os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.stdout.reconfigure(encoding='utf-8')


def haversine_km(lat1, lon1, lat2, lon2):
    """Tính khoảng cách đường chim bay Haversine (km) vectorized bằng NumPy."""
    dlat = np.radians(lat2 - lat1)
    dlon = np.radians(lon2 - lon1)
    a = np.sin(dlat / 2.0) ** 2 + np.cos(np.radians(lat1)) * np.cos(np.radians(lat2)) * np.sin(dlon / 2.0) ** 2
    return 6371.0 * 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def min_dist_to_group(lats, lons, gdf_sub):
    dists = [haversine_km(lats, lons, pt.y, pt.x) for pt in gdf_sub.geometry]
    return np.min(dists, axis=0).round(2)


def get_h3_cell(lat, lon, res=8):
    """Chuyển đổi tọa độ (lat, lon) sang mã ô lục giác Uber H3."""
    if hasattr(h3, 'latlng_to_cell'):
        return h3.latlng_to_cell(lat, lon, res)
    return h3.geo_to_h3(lat, lon, res)


def compute_spatial_features():
    df = pd.read_csv('data/processed/02_cleaned_structured_real_estate.csv', low_memory=False)
    pois = gpd.read_file('data/spatial_poi/hcm_pois.geojson')

    lats = df['latitude'].values
    lons = df['longitude'].values

    # 1. Mã hóa ô lục giác Uber H3 (Res 8 ~ 0.74 km2/ô)
    h3_list = []
    for la, lo in zip(lats, lons):
        h3_list.append(get_h3_cell(la, lo, 8))
    df['h3_index'] = h3_list

    # 2. Tính khoảng cách tới CBD Q1 và 6 nhóm tiện ích trọng điểm trong 81 POI
    cbd = pois[pois['type'] == 'CBD'].iloc[0].geometry
    df['dist_cbd_km'] = haversine_km(lats, lons, cbd.y, cbd.x).round(2)

    poi_cols = {
        'Metro': 'dist_nearest_metro_km',
        'Hospital': 'dist_nearest_hospital_km',
        'University': 'dist_nearest_university_km',
        'Shopping': 'dist_nearest_shopping_km',
        'Park': 'dist_nearest_park_km',
        'Airport': 'dist_airport_km',
    }
    for poi_type, col_name in poi_cols.items():
        df[col_name] = min_dist_to_group(lats, lons, pois[pois['type'] == poi_type])

    # 3. Chia 5 Spatial CV Folds theo nhóm ô H3 bằng GroupKFold (tránh rò rỉ vị trí)
    gkf = GroupKFold(n_splits=5)
    df['spatial_fold'] = -1
    for fold_id, (_, val_idx) in enumerate(gkf.split(df, groups=df['h3_index'])):
        df.iloc[val_idx, df.columns.get_loc('spatial_fold')] = fold_id

    unique_h3 = df['h3_index'].unique()

    cols = [
        'list_id', 'source', 'coord_source', 'price_billion', 'area', 'price_million_per_m2',
        'property_type', 'district', 'ward_name', 'rooms', 'toilets', 'floors', 'legal_status',
        'is_frontage', 'is_car_alley', 'latitude', 'longitude', 'h3_index',
        'dist_cbd_km', 'dist_nearest_metro_km', 'dist_nearest_hospital_km',
        'dist_nearest_university_km', 'dist_nearest_shopping_km',
        'dist_nearest_park_km', 'dist_airport_km', 'spatial_fold', 'split_group',
    ]
    spatial_df = df[cols].copy()

    # 4. Lưu đa định dạng (CSV, Parquet, Excel) & tách file Train/Test
    csv_path = 'data/processed/03_spatial_featured_real_estate.csv'
    pq_path = 'data/processed/03_spatial_featured_real_estate.parquet'
    xlsx_path = 'data/processed/du_lieu_bds_tphcm_sach_bang_bieu.xlsx'

    spatial_df.to_csv(csv_path, index=False, encoding='utf-8-sig')
    spatial_df.to_parquet(pq_path, index=False)

    is_train = spatial_df['split_group'].str.startswith('Train')
    spatial_df[is_train].to_csv('data/processed/04_train_spatial.csv', index=False, encoding='utf-8-sig')
    spatial_df[~is_train].to_csv('data/processed/05_test_spatial.csv', index=False, encoding='utf-8-sig')

    vn_names = {
        'list_id': 'Ma_Tin', 'source': 'Nguon_Du_Lieu', 'coord_source': 'Nguon_Toa_Do',
        'price_billion': 'Gia_Ty_VND', 'area': 'Dien_Tich_m2', 'price_million_per_m2': 'Gia_Trieu_m2',
        'property_type': 'Loai_BDS', 'district': 'Quan_Huyen', 'ward_name': 'Phuong_Xa',
        'rooms': 'So_Phong_Ngu', 'toilets': 'So_Toilet', 'floors': 'So_Tang',
        'legal_status': 'Phap_Ly', 'is_frontage': 'Mat_Tien', 'is_car_alley': 'Hem_Xe_Hoi',
        'latitude': 'Vi_Do', 'longitude': 'Kinh_Do', 'h3_index': 'Ma_Uber_H3',
        'dist_cbd_km': 'KC_CBD_Q1_km', 'dist_nearest_metro_km': 'KC_Ga_Metro_km',
        'dist_nearest_hospital_km': 'KC_Benh_Vien_km', 'dist_nearest_university_km': 'KC_Dai_Hoc_km',
        'dist_nearest_shopping_km': 'KC_TTTM_km', 'dist_nearest_park_km': 'KC_Cong_Vien_km',
        'dist_airport_km': 'KC_San_Bay_km', 'spatial_fold': 'Fold_Kiem_Thu', 'split_group': 'Tap_Du_Lieu',
    }
    spatial_df.rename(columns=vn_names).to_excel(xlsx_path, index=False)

    print(f"[*] Đã tạo đặc trưng không gian: {len(spatial_df):,} mẫu, {len(unique_h3)} ô H3, {len(spatial_df.columns)} cột")
    print(f"    Dung lượng: Parquet ({os.path.getsize(pq_path)/1024:.1f} KB) | Excel ({os.path.getsize(xlsx_path)/1024:.1f} KB) | CSV ({os.path.getsize(csv_path)/1024:.1f} KB)")
    return spatial_df


if __name__ == '__main__':
    compute_spatial_features()
