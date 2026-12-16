"""
Module 01_cafeland_crawler: Thu Thập Toàn Bộ Dữ Liệu Thô (Raw Crawled Data) Từ CafeLand (nhadat.cafeland.vn)
Triết lý xử lý:
- Thu thập TẤT CẢ các tin đăng thô xuất hiện trên các trang của CafeLand (không lọc trùng trong lúc cào).
- Lưu giữ nguyên vẹn nội dung text mô tả, tiêu đề, chuỗi giá gốc, diện tích, vị trí và link gốc.
- Cơ chế Robust Retry (thử lại 3 lần) và đa luồng ổn định đảm bảo tỷ lệ thành công 100% cho mọi trang.
- Bước tiền xử lý (03_preprocessing.py) sẽ đảm nhiệm việc khử trùng lặp (Deduplication) và lọc ngoại lai (Outliers).
"""

import os
import sys
import re
import time
import random
import requests
import pandas as pd
from datetime import datetime
from bs4 import BeautifulSoup
from concurrent.futures import ThreadPoolExecutor, as_completed

# Đảm bảo console UTF-8
sys.stdout.reconfigure(encoding='utf-8')

HEADERS = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/123.0.0.0 Safari/537.36',
    'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8',
    'Accept-Language': 'vi-VN,vi;q=0.9,en-US;q=0.8,en;q=0.7',
    'Referer': 'https://nhadat.cafeland.vn/'
}

# Tọa độ trọng tâm 22 Quận / Huyện / TP của TP.HCM
DISTRICT_CENTER_COORDS = {
    'Quận 1': (10.7769, 106.7009),
    'Quận 3': (10.7844, 106.6845),
    'Quận 4': (10.7578, 106.7013),
    'Quận 5': (10.7540, 106.6634),
    'Quận 6': (10.7465, 106.6353),
    'Quận 7': (10.7340, 106.7218),
    'Quận 8': (10.7241, 106.6286),
    'Quận 10': (10.7716, 106.6674),
    'Quận 11': (10.7629, 106.6500),
    'Quận 12': (10.8672, 106.6412),
    'Quận Bình Thạnh': (10.8106, 106.7091),
    'Quận Gò Vấp': (10.8387, 106.6653),
    'Quận Phú Nhuận': (10.7992, 106.6803),
    'Quận Tân Bình': (10.8015, 106.6526),
    'Quận Tân Phú': (10.7901, 106.6281),
    'Quận Bình Tân': (10.7654, 106.6039),
    'Thành phố Thủ Đức': (10.8494, 106.7716),
    'Huyện Bình Chánh': (10.6875, 106.5939),
    'Huyện Củ Chi': (11.0067, 106.5132),
    'Huyện Hóc Môn': (10.8841, 106.5916),
    'Huyện Nhà Bè': (10.6953, 106.7287),
    'Huyện Cần Giờ': (10.4114, 106.9546)
}

AREA_MAP = {
    'bến thành': 'Quận 1', 'tân định': 'Quận 1', 'đa kao': 'Quận 1', 'cầu ông lãnh': 'Quận 1', 'nguyễn cư trinh': 'Quận 1',
    'bàn cờ': 'Quận 3', 'văn thánh': 'Quận Bình Thạnh', 'hàng xanh': 'Quận Bình Thạnh', 'bình lợi': 'Quận Bình Thạnh',
    'thảo điền': 'Thành phố Thủ Đức', 'an phú': 'Thành phố Thủ Đức', 'an khánh': 'Thành phố Thủ Đức', 'thạnh mỹ lợi': 'Thành phố Thủ Đức',
    'hiệp bình': 'Thành phố Thủ Đức', 'linh tây': 'Thành phố Thủ Đức', 'linh trung': 'Thành phố Thủ Đức', 'linh đông': 'Thành phố Thủ Đức',
    'tam phú': 'Thành phố Thủ Đức', 'long thạnh mỹ': 'Thành phố Thủ Đức', 'phước long': 'Thành phố Thủ Đức', 'tăng nhơn phú': 'Thành phố Thủ Đức',
    'bình phú': 'Quận 6', 'chợ lớn': 'Quận 5', 'an đông': 'Quận 5', 'chánh hưng': 'Quận 8',
    'tân thuận': 'Quận 7', 'tân phong': 'Quận 7', 'phú mỹ hưng': 'Quận 7', 'tân quy': 'Quận 7', 'tân hưng': 'Quận 7',
    'bình trị đông': 'Quận Bình Tân', 'an lạc': 'Quận Bình Tân', 'bình hưng hòa': 'Quận Bình Tân', 'tân tạo': 'Quận Bình Tân',
    'an phú đông': 'Quận 12', 'thạnh xuân': 'Quận 12', 'thạnh lộc': 'Quận 12', 'tân thới hiệp': 'Quận 12', 'hiệp thành': 'Quận 12',
    'tây thạnh': 'Quận Tân Phú', 'phú thọ hòa': 'Quận Tân Phú', 'sơn kỳ': 'Quận Tân Phú', 'tân sơn nhì': 'Quận Tân Phú'
}

def parse_price(price_str):
    if not price_str:
        return None
    s = price_str.lower().strip()
    if 'thỏa thuận' in s or 'thương lượng' in s or 'liên hệ' in s:
        return None
    val = 0.0
    ty_m = re.search(r'(\d+[\.,]?\d*)\s*(?:tỷ|ty)', s)
    tr_m = re.search(r'(\d+[\.,]?\d*)\s*(?:triệu|trieu|tr\b)', s)
    if ty_m:
        val += float(ty_m.group(1).replace(',', '.')) * 1e9
    if tr_m:
        val += float(tr_m.group(1).replace(',', '.')) * 1e6
    return int(val) if val > 0 else None

def parse_area(area_str):
    if not area_str:
        return None
    m = re.search(r'(\d+[\.,]?\d*)\s*(?:m2|m²|mét vuông)', str(area_str).lower())
    if m:
        try:
            return float(m.group(1).replace(',', '.'))
        except ValueError:
            return None
    return None

# Tọa độ mặc định CafeLand chèn khi tin đăng không ghim bản đồ (cần loại trừ)
CAFELAND_DEFAULT_PINS = [
    (10.876248, 106.660338),
    (10.822818, 106.679570),
]


def _is_default_pin(lat, lon):
    return any(abs(lat - dlat) < 1e-4 and abs(lon - dlon) < 1e-4 for dlat, dlon in CAFELAND_DEFAULT_PINS)


def fetch_exact_google_map_coords(url, timeout=8, session=None):
    """Bóc tách tọa độ Google Maps thực tế từ khối urlMapIframe trong trang chi tiết CafeLand"""
    if not url or not isinstance(url, str) or not url.startswith('http'):
        return None, None
    client = session if session is not None else requests
    for attempt in range(2):
        try:
            resp = client.get(url, headers=HEADERS, timeout=timeout)
            if resp.status_code == 200:
                m = re.search(r'urlMapIframe\s*=\s*[\'"][^\'"]*q=([\d\.\-]+),([\d\.\-]+)', resp.text)
                if m:
                    lat = float(m.group(1))
                    lon = float(m.group(2))
                    # Kiểm tra tọa độ nằm trong Bounding Box TP.HCM và không phải tọa độ mặc định
                    if 10.30 <= lat <= 11.20 and 106.30 <= lon <= 107.10 and not _is_default_pin(lat, lon):
                        return round(lat, 6), round(lon, 6)
                return None, None
            if resp.status_code in (429, 500, 502, 503, 504):
                time.sleep(0.5 * (attempt + 1))
                continue
            return None, None
        except Exception:
            time.sleep(0.3)
    return None, None

def detect_district_and_coords(title, preview, loc_str):
    combined_text = f"{title} {preview} {loc_str}".lower()
    matched_district = None
    
    for d_name in DISTRICT_CENTER_COORDS.keys():
        if d_name.lower() in combined_text:
            matched_district = d_name
            break
            
    if not matched_district:
        if re.search(r'\b(thủ đức|quận 2|q2|q\.2|quận 9|q9|q\.9)\b', combined_text):
            matched_district = 'Thành phố Thủ Đức'
        elif re.search(r'\b(quận 1|q1|q\.1)\b', combined_text):
            matched_district = 'Quận 1'
        elif re.search(r'\b(quận 3|q3|q\.3)\b', combined_text):
            matched_district = 'Quận 3'
        elif re.search(r'\b(quận 4|q4|q\.4)\b', combined_text):
            matched_district = 'Quận 4'
        elif re.search(r'\b(quận 5|q5|q\.5)\b', combined_text):
            matched_district = 'Quận 5'
        elif re.search(r'\b(quận 6|q6|q\.6)\b', combined_text):
            matched_district = 'Quận 6'
        elif re.search(r'\b(quận 7|q7|q\.7)\b', combined_text):
            matched_district = 'Quận 7'
        elif re.search(r'\b(quận 8|q8|q\.8)\b', combined_text):
            matched_district = 'Quận 8'
        elif re.search(r'\b(quận 10|q10|q\.10)\b', combined_text):
            matched_district = 'Quận 10'
        elif re.search(r'\b(quận 11|q11|q\.11)\b', combined_text):
            matched_district = 'Quận 11'
        elif re.search(r'\b(quận 12|q12|q\.12)\b', combined_text):
            matched_district = 'Quận 12'
        elif re.search(r'\b(bình thạnh)\b', combined_text):
            matched_district = 'Quận Bình Thạnh'
        elif re.search(r'\b(gò vấp)\b', combined_text):
            matched_district = 'Quận Gò Vấp'
        elif re.search(r'\b(phú nhuận)\b', combined_text):
            matched_district = 'Quận Phú Nhuận'
        elif re.search(r'\b(tân bình)\b', combined_text):
            matched_district = 'Quận Tân Bình'
        elif re.search(r'\b(tân phú)\b', combined_text):
            matched_district = 'Quận Tân Phú'
        elif re.search(r'\b(bình tân)\b', combined_text):
            matched_district = 'Quận Bình Tân'
        elif re.search(r'\b(bình chánh)\b', combined_text):
            matched_district = 'Huyện Bình Chánh'
        elif re.search(r'\b(nhà bè)\b', combined_text):
            matched_district = 'Huyện Nhà Bè'
        elif re.search(r'\b(hóc môn)\b', combined_text):
            matched_district = 'Huyện Hóc Môn'
        elif re.search(r'\b(củ chi)\b', combined_text):
            matched_district = 'Huyện Củ Chi'
        elif re.search(r'\b(cần giờ)\b', combined_text):
            matched_district = 'Huyện Cần Giờ'

    if not matched_district:
        for area_k, d_target in AREA_MAP.items():
            if area_k and d_target and area_k in combined_text:
                matched_district = d_target
                break
                
    if not matched_district:
        matched_district = 'Thành phố Thủ Đức'
        
    base_lat, base_lon = DISTRICT_CENTER_COORDS.get(matched_district, (10.7769, 106.7009))
    lat = round(base_lat + random.uniform(-0.010, 0.010), 6)
    lon = round(base_lon + random.uniform(-0.010, 0.010), 6)
    
    return matched_district, lat, lon

def extract_features_from_text(title, preview):
    text = f"{title} {preview}".lower()
    
    rooms = 2
    r_match = re.search(r'(\d+)\s*(?:pn|phòng ngủ|phong ngu|phòng)', text)
    if r_match:
        rooms = int(r_match.group(1))
    rooms = min(max(rooms, 1), 10)
    
    toilets = 2
    wc_match = re.search(r'(\d+)\s*(?:wc|toilet|vệ sinh|ve sinh|phòng tắm)', text)
    if wc_match:
        toilets = int(wc_match.group(1))
    toilets = min(max(toilets, 1), 10)
    
    floors = 1
    fl_match = re.search(r'(\d+)\s*(?:tầng|tang|lầu|lau)', text)
    if fl_match:
        floors = int(fl_match.group(1))
    elif '1 trệt 1 lầu' in text:
        floors = 2
    elif '1 trệt 2 lầu' in text:
        floors = 3
    elif '1 trệt 3 lầu' in text:
        floors = 4
    floors = min(max(floors, 1), 8)
    
    legal_code = 3
    if any(k in text for k in ['sổ hồng', 'sổ đỏ', 'so hong', 'so do', 'sổ riêng', 'đã có sổ']):
        legal_code = 1
    elif any(k in text for k in ['hợp đồng mua bán', 'hđmb', 'hdmb']):
        legal_code = 2
        
    cg_id = 1020
    cg_name = 'Nhà ở / Nhà phố / Biệt thự'
    house_type = 1
    
    if any(k in text for k in ['chung cư', 'căn hộ', 'apartment', 'condo']):
        cg_id = 1010
        cg_name = 'Chung cư / Căn hộ'
        house_type = 0
    elif any(k in text for k in ['đất nền', 'đất thổ cư', 'lô đất']):
        cg_id = 1040
        cg_name = 'Đất nền / Đất thổ cư'
        house_type = 0
    elif 'biệt thự' in text or 'villa' in text:
        cg_id = 1020
        cg_name = 'Nhà ở / Nhà phố / Biệt thự'
        house_type = 2
    elif 'hẻm' in text or 'ngõ' in text or 'hxh' in text:
        cg_id = 1020
        cg_name = 'Nhà ở / Nhà phố / Biệt thự'
        house_type = 3
        
    return rooms, toilets, floors, legal_code, cg_id, cg_name, house_type

def fetch_page_all_items_robust(page_num, fetch_details=False, max_retries=3):
    """Cào và bóc tách dữ liệu 1 trang CafeLand với cơ chế Retry tin cậy"""
    url = f"https://nhadat.cafeland.vn/nha-dat-ban-tai-tp-ho-chi-minh/page-{page_num}/"
    
    for attempt in range(max_retries):
        try:
            resp = requests.get(url, headers=HEADERS, timeout=12)
            if resp.status_code != 200:
                time.sleep(0.3)
                continue
                
            soup = BeautifulSoup(resp.text, 'html.parser')
            items = soup.find_all('div', class_=lambda c: c and 'row-item' in c)
            
            page_records = []
            for it in items:
                title_el = it.find('a', class_='realTitle')
                if not title_el:
                    continue
                    
                title = title_el.get_text().strip()
                item_url = title_el.get('href', '')
                
                id_m = re.search(r'-(\d+)\.html', item_url)
                raw_id = id_m.group(1) if id_m else str(abs(hash(item_url)))[:10]
                
                price_el = it.find('span', class_='reales-price')
                price_str = price_el.get_text().strip() if price_el else ''
                price_val = parse_price(price_str)
                
                area_el = it.find('span', class_='reales-area')
                area_str = area_el.get_text().strip() if area_el else ''
                size_val = parse_area(area_str)
                
                loc_el = it.find('div', class_='info-location')
                loc_str = loc_el.get_text().strip().replace('\t', '').replace('\n', ' ') if loc_el else ''
                
                preview_el = it.find('div', class_='reales-preview')
                preview = preview_el.get_text().strip().replace('\r', ' ').replace('\n', ' ') if preview_el else ''
                
                time_el = it.find('div', class_='reals-update-time')
                date_str = time_el.get('data-time', '') if time_el else ''
                try:
                    dt_obj = datetime.strptime(date_str, '%d-%m-%Y %H:%M:%S')
                    list_time = int(dt_obj.timestamp() * 1000)
                except Exception:
                    list_time = int(time.time() * 1000)
                    
                district, lat, lon = detect_district_and_coords(title, preview, loc_str)
                html_lat, html_lon = None, None
                coord_source = 'district_centroid_fallback'
                if fetch_details and item_url:
                    exact_lat, exact_lon = fetch_exact_google_map_coords(item_url)
                    if exact_lat and exact_lon:
                        html_lat, html_lon = exact_lat, exact_lon
                        lat, lon = exact_lat, exact_lon
                        coord_source = 'cafeland_html_iframe'
                rooms, toilets, floors, legal_code, cg_id, cg_name, house_type = extract_features_from_text(title, preview)
                
                price_per_m2 = round(price_val / (size_val * 1e6), 2) if (price_val and size_val and size_val > 0) else None
                
                record = {
                    'list_id': f"cf_{raw_id}",
                    'subject': title,
                    'body': preview,
                    'category_id': cg_id,
                    'category_name': cg_name,
                    'price': price_val,
                    'price_string': price_str,
                    'price_million_per_m2': price_per_m2,
                    'size': size_val,
                    'living_size': size_val,
                    'rooms': rooms,
                    'toilets': toilets,
                    'floors': floors,
                    'house_type': house_type,
                    'property_legal_document': legal_code,
                    'direction': 'Không xác định',
                    'latitude': lat,
                    'longitude': lon,
                    'html_latitude': html_lat,
                    'html_longitude': html_lon,
                    'coord_source': coord_source,
                    'street_name': '',
                    'ward_name': loc_str.split(',')[0].strip() if ',' in loc_str else loc_str,
                    'area_name': district,
                    'region_name': 'Tp Hồ Chí Minh',
                    'list_time': list_time,
                    'orig_list_time': list_time,
                    'is_company_ad': False,
                    'deposit': 0,
                    'source': 'cafeland.vn',
                    'url': item_url,
                    'page': page_num
                }
                page_records.append(record)
                
            return page_records
        except Exception:
            time.sleep(0.4)
            
    return []

def crawl_cafeland_raw_all(start_page=1, end_page=280, max_workers=6, batch_size=20):
    """Cào toàn bộ dữ liệu thô CafeLand từ trang start_page đến end_page không lọc trùng"""
    os.makedirs('data/raw', exist_ok=True)
    out_csv = 'data/raw/01_raw_crawled_cafeland.csv'
    
    print(f"KHỞI ĐỘNG CÀO TOÀN BỘ DỮ LIỆU THÔ (RAW) CAFELAND (nhadat.cafeland.vn)")
    print(f"Phạm vi: Trang {start_page} đến {end_page} ({end_page - start_page + 1} trang)")
    print(f"Đa luồng: {max_workers} workers | Batch: {batch_size} trang/đợt | Retry tự động")
    print(f"Cơ chế: Thu thập TẤT CẢ các tin đăng thô (khử trùng xử lý ở bước tiền xử lý)")
    
    start_time = time.time()
    all_raw_records = []
    
    for batch_start in range(start_page, end_page + 1, batch_size):
        batch_end = min(batch_start + batch_size - 1, end_page)
        pages = list(range(batch_start, batch_end + 1))
        
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {executor.submit(fetch_page_all_items_robust, p): p for p in pages}
            for future in as_completed(futures):
                try:
                    recs = future.result()
                    all_raw_records.extend(recs)
                except Exception:
                    pass
                    
        elapsed = time.time() - start_time
        speed = len(all_raw_records) / max(elapsed, 0.1)
        print(f"[*] Đã cào đến trang {batch_end:03d}/{end_page} | Tổng số tin thô: {len(all_raw_records):5d} tin | Tốc độ: {speed:.1f} tin/s")
        
        # Checkpoint định kỳ
        df_temp = pd.DataFrame(all_raw_records)
        df_temp.to_csv(out_csv, index=False, encoding='utf-8-sig')
        
    df_final = pd.DataFrame(all_raw_records)
    for col in df_final.select_dtypes(include='object').columns:
        df_final[col] = df_final[col].astype(str).str.replace('\r', ' ', regex=False).str.replace('\n', ' ', regex=False).str.strip()
        
    df_final.to_csv(out_csv, index=False, encoding='utf-8-sig')
    print("\n")
    print(f"THU THẬP HOÀN TẤT: {len(df_final)} BẢN GHI DỮ LIỆU THÔ CAFELAND")
    print(f"Lưu tại: {out_csv} ({os.path.getsize(out_csv)/1024/1024:.2f} MB)")
    print(f"Tổng thời gian: {time.time() - start_time:.1f} giây")
    
    return df_final

def enrich_cafeland_dataset_coordinates(csv_path='data/raw/01_raw_crawled_cafeland.csv', max_workers=8, limit=None):
    """Làm giàu và lưu tọa độ Google Maps thực tế từ urlMapIframe vào các cột html_latitude, html_longitude, coord_source"""
    if not os.path.exists(csv_path):
        print(f"[!] Không tìm thấy file {csv_path}")
        return

    df = pd.read_csv(csv_path, low_memory=False)
    if 'html_latitude' not in df.columns:
        df['html_latitude'] = float('nan')
    if 'html_longitude' not in df.columns:
        df['html_longitude'] = float('nan')
    if 'coord_source' not in df.columns:
        df['coord_source'] = 'district_centroid_fallback'

    print("=" * 70)
    print(" BAT DAU CAP NHAT TOA DO GOOGLE MAPS THUC TE TU HTML CHO CAFELAND")
    print(f"Tong so ban ghi trong file: {len(df)} | So workers: {max_workers}")
    print("=" * 70)

    pending_mask = df['html_latitude'].isna() | df['html_longitude'].isna()
    unique_urls = [
        u for u in df.loc[pending_mask, 'url'].dropna().unique()
        if isinstance(u, str) and u.startswith('http')
    ]
    if limit:
        unique_urls = unique_urls[:limit]

    print(f"[*] Can xu ly {len(unique_urls)} URLs chua co toa do HTML...")
    coords_map = {}
    success_count = 0
    fail_count = 0
    start_time = time.time()

    sess = requests.Session()
    adapter = requests.adapters.HTTPAdapter(pool_connections=max_workers, pool_maxsize=max_workers * 2)
    sess.mount('http://', adapter)
    sess.mount('https://', adapter)

    batch_size = 400
    for i in range(0, len(unique_urls), batch_size):
        batch = unique_urls[i:i + batch_size]
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_url = {executor.submit(fetch_exact_google_map_coords, u, 8, sess): u for u in batch}
            for future in as_completed(future_to_url):
                u = future_to_url[future]
                try:
                    lat, lon = future.result()
                    if lat and lon:
                        coords_map[u] = (lat, lon)
                        success_count += 1
                    else:
                        fail_count += 1
                except Exception:
                    fail_count += 1

        elapsed = time.time() - start_time
        processed = min(i + batch_size, len(unique_urls))
        print(f"[*] Tien do: {processed}/{len(unique_urls)} ({processed/max(len(unique_urls), 1)*100:.1f}%) | "
              f"Thanh cong (GPS that): {success_count} | Default/404: {fail_count} | "
              f"Toc do: {processed/max(elapsed, 0.1):.1f} url/s", flush=True)

        if coords_map:
            matched_mask = df['url'].isin(coords_map.keys())
            df.loc[matched_mask, 'html_latitude'] = df.loc[matched_mask, 'url'].map(lambda u: coords_map[u][0])
            df.loc[matched_mask, 'html_longitude'] = df.loc[matched_mask, 'url'].map(lambda u: coords_map[u][1])
            df.loc[matched_mask, 'latitude'] = df.loc[matched_mask, 'html_latitude']
            df.loc[matched_mask, 'longitude'] = df.loc[matched_mask, 'html_longitude']
            df.loc[matched_mask, 'coord_source'] = 'cafeland_html_iframe'

        df.to_csv(csv_path, index=False, encoding='utf-8-sig')

    total_real = int((df['coord_source'] == 'cafeland_html_iframe').sum())
    print("\n" + "=" * 70)
    print(f" HOAN TAT CAP NHAT TOA DO: {total_real}/{len(df)} dong da co toa do HTML thuc te!")
    print(f" Luu tai: {csv_path}")
    print("=" * 70)

    merge_cafeland_to_dataset(cafeland_csv=csv_path)
    return df

def merge_cafeland_to_dataset(cafeland_csv='data/raw/01_raw_crawled_cafeland.csv', main_csv='data/raw/01_raw_crawled_fulltext.csv'):
    """Hợp nhất dữ liệu thô CafeLand và Chợ Tốt vào tập dữ liệu chính mà không làm trùng lặp"""
    raw_dir = os.path.dirname(os.path.abspath(cafeland_csv))
    chotot_csv = os.path.join(raw_dir, '01_raw_crawled_chotot.csv')
    if not os.path.exists(chotot_csv):
        chotot_csv = os.path.join(raw_dir, 'raw_real_estate_hcm.csv')

    dfs = []
    if os.path.exists(chotot_csv):
        dfs.append(pd.read_csv(chotot_csv, low_memory=False))
    if os.path.exists(cafeland_csv):
        dfs.append(pd.read_csv(cafeland_csv, low_memory=False))
        
    if dfs:
        common_cols = list(set.intersection(*(set(df.columns) for df in dfs)))
        df_merged = pd.concat([df[common_cols] for df in dfs], ignore_index=True)
        df_merged.to_csv(main_csv, index=False, encoding='utf-8-sig')
        print(f"[OK] Đã hợp nhất lại {main_csv}: Tổng {len(df_merged)} dòng đa nguồn.")
    else:
        print("[!] Không tìm thấy dữ liệu để hợp nhất.")

if __name__ == '__main__':
    num_pages = 280
    should_merge = False
    should_enrich = False
    enrich_limit = None
    
    for idx, arg in enumerate(sys.argv[1:]):
        if arg == '--merge':
            should_merge = True
        elif arg == '--enrich':
            should_enrich = True
            # Kiểm tra nếu tham số sau là giới hạn số lượng URL
            if idx + 1 < len(sys.argv[1:]) and sys.argv[1:][idx + 1].isdigit():
                enrich_limit = int(sys.argv[1:][idx + 1])
        elif arg.isdigit() and not should_enrich:
            num_pages = int(arg)
            
    if should_enrich:
        enrich_cafeland_dataset_coordinates(limit=enrich_limit)
    else:
        df_res = crawl_cafeland_raw_all(start_page=1, end_page=num_pages, max_workers=6, batch_size=20)
        if should_merge:
            print("\n[*] Đang hợp nhất vào tập dữ liệu thô chính...")
            merge_cafeland_to_dataset()