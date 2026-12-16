"""
Module 03: Tiền xử lý dữ liệu BĐS TP.HCM (CafeLand + Chợ Tốt)
- Ưu tiên tọa độ HTML (html_latitude/html_longitude) cho CafeLand nếu đã enrich.
- Lọc tọa độ TP.HCM, lọc ngoại lai giá/diện tích/đơn giá, bóc tách mặt tiền & hẻm xe hơi.
- Chia Train (80%) / Test (20%) theo thời gian, sau đó mới điền thiếu bằng median của tập Train.
"""

import os
import re
import sys
import argparse
import numpy as np
import pandas as pd

os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.stdout.reconfigure(encoding='utf-8')

LEGAL_MAP = {
    1: 'Sổ hồng / Sổ đỏ',
    2: 'Hợp đồng mua bán (HĐMB)',
    3: 'Chưa công bố / Đang chờ sổ',
    4: 'Giấy tờ khác / Viết tay',
}

DISTRICT_FIX = {
    'nan': 'Thành phố Thủ Đức', '': 'Thành phố Thủ Đức',
    'Quận Thủ Đức': 'Thành phố Thủ Đức', 'Quận 2': 'Thành phố Thủ Đức',
    'Quận 9': 'Thành phố Thủ Đức', 'TP. Thủ Đức': 'Thành phố Thủ Đức',
    'Thủ Đức': 'Thành phố Thủ Đức', 'Bình Chánh': 'Huyện Bình Chánh',
    'Nhà Bè': 'Huyện Nhà Bè', 'Hóc Môn': 'Huyện Hóc Môn',
    'Củ Chi': 'Huyện Củ Chi', 'Cần Giờ': 'Huyện Cần Giờ',
}


def clean_property_type(row):
    cat_id = row.get('category_id')
    cat_name = str(row.get('category_name', '')).lower()
    text = f"{row.get('subject', '')} {row.get('body', '')}".lower()
    if cat_id == 1010 or 'chung cư' in cat_name or 'căn hộ' in text:
        return 'Căn hộ / Chung cư'
    if cat_id == 1040 or 'đất' in cat_name or 'đất nền' in text or 'lô đất' in text:
        return 'Đất nền / Đất thổ cư'
    if 'biệt thự' in text or 'villa' in text:
        return 'Biệt thự / Villa'
    if 'mặt tiền' in text or 'mt đường' in text:
        return 'Nhà mặt tiền / Phố'
    if 'hẻm' in text or 'ngõ' in text or 'hxh' in text:
        return 'Nhà ngõ / Hẻm'
    return 'Nhà ở riêng lẻ'


def normalize_ward(name):
    """Chuẩn hóa tên Phường/Xã để đối chiếu trùng lặp giữa CafeLand và Chợ Tốt."""
    s = str(name).lower().strip()
    s = re.sub(r'\([^)]*\)', '', s)
    s = re.sub(r'^(phường|xã|thị trấn|p\.|p\s+)\s*', '', s)
    return re.sub(r'\s+', ' ', s).strip()


def load_raw_data(cafeland_only=False):
    cf = pd.read_csv('data/raw/01_raw_crawled_cafeland.csv', low_memory=False)
    cf['source'] = 'cafeland.vn'
    cf['list_id'] = cf['list_id'].astype(str)
    if {'html_latitude', 'html_longitude'}.issubset(cf.columns):
        has_html = cf['html_latitude'].notna() & cf['html_longitude'].notna()
        cf.loc[has_html, 'latitude'] = pd.to_numeric(cf.loc[has_html, 'html_latitude'], errors='coerce')
        cf.loc[has_html, 'longitude'] = pd.to_numeric(cf.loc[has_html, 'html_longitude'], errors='coerce')
        cf['coord_source'] = np.where(has_html, 'cafeland_html_iframe', 'cafeland_centroid_fallback')
    else:
        cf['coord_source'] = 'cafeland_centroid_fallback'

    frames = [cf]
    ct_path = 'data/raw/01_raw_crawled_chotot.csv'
    if not cafeland_only and os.path.exists(ct_path):
        ct = pd.read_csv(ct_path, low_memory=False)
        ct['source'] = 'chotot.com'
        ct['list_id'] = 'ct_' + ct['list_id'].astype(str)
        ct['coord_source'] = 'chotot_api_gps'
        frames.append(ct)

    return pd.concat(frames, ignore_index=True, sort=False)


def preprocess_real_estate_data(cafeland_only=False):
    df = load_raw_data(cafeland_only=cafeland_only)
    print(f"[*] Dữ liệu thô ban đầu: {len(df):,} dòng")

    # 1. Khử trùng lặp theo list_id và lọc tọa độ TP.HCM
    n0 = len(df)
    # Ưu tiên giữ bản ghi có tọa độ GPS thực khi khử trùng lặp
    coord_priority = {'chotot_api_gps': 0, 'cafeland_html_iframe': 1, 'cafeland_centroid_fallback': 2}
    df['_coord_rank'] = df['coord_source'].map(coord_priority).fillna(3)
    df = df.sort_values('_coord_rank', kind='stable').copy()

    df = df.drop_duplicates(subset=['list_id'], keep='first').copy()
    n_after_id = len(df)
    df['latitude'] = pd.to_numeric(df['latitude'], errors='coerce')
    df['longitude'] = pd.to_numeric(df['longitude'], errors='coerce')
    df = df[df['latitude'].between(10.30, 11.20) & df['longitude'].between(106.30, 107.10)].copy()
    n_after_bbox = len(df)

    # 2. Lọc ngoại lai theo giá (0.3-150 tỷ), diện tích (12-1500 m2), đơn giá (15-500 tr/m2)
    df['price_billion'] = pd.to_numeric(df['price'], errors='coerce') / 1e9
    df['area'] = pd.to_numeric(df['size'], errors='coerce')
    df = df[df['price_billion'].between(0.3, 150.0) & df['area'].between(12.0, 1500.0)].copy()
    n_after_pa = len(df)
    df['price_million_per_m2'] = (df['price_billion'] * 1000.0) / df['area']
    df = df[df['price_million_per_m2'].between(15.0, 500.0)].copy()
    n_after_unit = len(df)

    # 3. Bóc tách đặc trưng văn bản & chuẩn hóa danh mục
    subj_text = df['subject'].fillna('').astype(str)
    body_text = df['body'].fillna('').astype(str)
    if 'url' in df.columns:
        url_text = df['url'].fillna('').astype(str)
    else:
        url_text = ''
    text_all = (subj_text + ' ' + body_text + ' ' + url_text).str.lower()
    df['is_frontage'] = text_all.str.contains(r'mặt tiền|mat tien|mt đường|mtkd|mặt phố|shophouse', regex=True).astype(int)
    df['is_car_alley'] = text_all.str.contains(r'hxh|hẻm xe hơi|hem xe hoi|hẻm ô tô|hem o to|xe hơi vào|xe tải|hẻm 5m|hẻm 6m', regex=True).astype(int)

    df['property_type'] = df.apply(clean_property_type, axis=1)
    df['legal_status'] = pd.to_numeric(df['property_legal_document'], errors='coerce').map(LEGAL_MAP).fillna('Chưa công bố / Đang chờ sổ')
    df['district'] = df['area_name'].astype(str).str.strip().replace(DISTRICT_FIX)
    df['ward_name'] = df['ward_name'].fillna('Không xác định').astype(str).str.strip().replace({'': 'Không xác định', 'nan': 'Không xác định'})

    for col in ['rooms', 'toilets', 'floors']:
        df[col] = pd.to_numeric(df[col], errors='coerce')

    # 4. Làm tròn số học & khử trùng lặp nội dung (đăng lại cùng sàn + trùng chéo 2 sàn)
    df['price_billion'] = df['price_billion'].round(3)
    df['area'] = df['area'].round(1)
    df['price_million_per_m2'] = df['price_million_per_m2'].round(2)
    df['latitude'] = df['latitude'].round(6)
    df['longitude'] = df['longitude'].round(6)

    df['_subj_norm'] = df['subject'].fillna('').astype(str).str.lower().str.replace(r'\s+', ' ', regex=True).str.strip()
    df['_ward_norm'] = df['ward_name'].map(normalize_ward)
    df = df.drop_duplicates(subset=['_subj_norm', 'price_billion', 'area'], keep='first').copy()
    n_after_repost = len(df)
    df = df.drop_duplicates(subset=['district', '_ward_norm', 'property_type', 'area', 'price_billion'], keep='first').copy()
    n_after_content = len(df)
    df = df.drop(columns=['_coord_rank', '_subj_norm', '_ward_norm'])

    print(f"    [Loc] list_id: -{n0 - n_after_id} -> {n_after_id:,} | bbox: -{n_after_id - n_after_bbox} -> {n_after_bbox:,} | "
          f"gia/dt: -{n_after_bbox - n_after_pa} -> {n_after_pa:,} | don gia: -{n_after_pa - n_after_unit} -> {n_after_unit:,} | "
          f"trung tieu de: -{n_after_unit - n_after_repost} -> {n_after_repost:,} | "
          f"trung noi dung/cheo san: -{n_after_repost - n_after_content} -> {n_after_content:,}")

    # 5. Chia Train (80%) / Test (20%) theo thời gian cho từng nguồn
    df['datetime'] = pd.to_datetime(df['list_time'], unit='ms', errors='coerce')
    df['datetime'] = df['datetime'].fillna(df['datetime'].median())

    train_parts, test_parts = [], []
    for _, grp in df.groupby('source', sort=False):
        grp = grp.sort_values('datetime').reset_index(drop=True)
        cut = int(len(grp) * 0.8)
        tr, te = grp.iloc[:cut].copy(), grp.iloc[cut:].copy()
        tr['split_group'], te['split_group'] = 'Train (80%)', 'Test (20%)'
        train_parts.append(tr)
        test_parts.append(te)

    train_df = pd.concat(train_parts, ignore_index=True)
    test_df = pd.concat(test_parts, ignore_index=True)

    # 6. Điền thiếu bằng median học CHỈ trên tập Train (chống Data Leakage)
    imputers = [
        ('rooms', 'property_type', 1, 15, 2.0),
        ('toilets', 'rooms', 1, 15, 2.0),
        ('floors', 'property_type', 1, 10, 1.0),
    ]
    for col, grp_col, lo, hi, default_val in imputers:
        grp_med = train_df.groupby(grp_col)[col].median()
        global_med = float(train_df[col].median()) if train_df[col].notna().any() else default_val
        for part in (train_df, test_df):
            part[col] = part[col].fillna(part[grp_col].map(grp_med)).fillna(global_med).clip(lo, hi).round().astype(int)

    combined = pd.concat([train_df, test_df], ignore_index=True)
    for col in combined.select_dtypes(include='object').columns:
        combined[col] = combined[col].astype(str).str.replace(r'[\r\n]+', ' ', regex=True).str.strip()

    clean_cols = [
        'list_id', 'source', 'coord_source', 'price_billion', 'area', 'price_million_per_m2',
        'property_type', 'district', 'ward_name', 'rooms', 'toilets', 'floors',
        'legal_status', 'is_frontage', 'is_car_alley', 'latitude', 'longitude', 'split_group',
    ]
    out_df = combined[clean_cols]
    os.makedirs('data/processed', exist_ok=True)
    out_path = 'data/processed/02_cleaned_structured_real_estate.csv'
    out_df.to_csv(out_path, index=False, encoding='utf-8-sig')

    print(f"[*] Tiền xử lý xong: {len(out_df):,} mẫu sạch (Train: {len(train_df):,} | Test: {len(test_df):,}) -> {out_path}")
    print(f"    Nguồn: {out_df['source'].value_counts().to_dict()}")
    return out_df


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--cafeland-only', action='store_true')
    preprocess_real_estate_data(cafeland_only=parser.parse_args().cafeland_only)
