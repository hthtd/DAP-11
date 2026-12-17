# 01_crawler.py - Điều phối thu thập và gộp dữ liệu BĐS thô từ CafeLand và Chợ Tốt.

import os
import sys
import subprocess
import pandas as pd

sys.stdout.reconfigure(encoding='utf-8')

# Gọi lần lượt hai script crawler con rồi gộp các cột chung của hai file CSV vào 01_raw_crawled_fulltext.csv.
def run_multi_source_crawlers(target_cafeland=7000, target_chotot=7000):
    script_dir = os.path.dirname(os.path.abspath(__file__))
    base_dir = os.path.dirname(script_dir)
    raw_dir = os.path.join(base_dir, 'data', 'raw')
    os.makedirs(raw_dir, exist_ok=True)
    
    print("Bắt đầu thu thập dữ liệu đa nguồn (CafeLand và Chợ Tốt).")
    
    cf_script = os.path.join(script_dir, '01_cafeland_crawler.py')
    ct_script = os.path.join(script_dir, '01_chotot_crawler.py')
    
    print(f"\n[1/2] Thu thập từ CafeLand (mục tiêu: {target_cafeland} tin)...")
    subprocess.run([sys.executable, cf_script, str(target_cafeland)], check=False)
    
    print(f"\n[2/2] Thu thập từ Chợ Tốt (mục tiêu: {target_chotot} tin)...")
    subprocess.run([sys.executable, ct_script], check=False)
    
    cf_csv = os.path.join(raw_dir, '01_raw_crawled_cafeland.csv')
    ct_csv = os.path.join(raw_dir, '01_raw_crawled_chotot.csv')
    if not os.path.exists(ct_csv):
        ct_csv = os.path.join(raw_dir, 'raw_real_estate_hcm.csv')
        
    merged_csv = os.path.join(raw_dir, '01_raw_crawled_fulltext.csv')
    
    dfs = []
    if os.path.exists(cf_csv):
        dfs.append(pd.read_csv(cf_csv))
    if os.path.exists(ct_csv):
        dfs.append(pd.read_csv(ct_csv))
        
    if dfs:
        common_cols = list(set.intersection(*(set(df.columns) for df in dfs)))
        df_merged = pd.concat([df[common_cols] for df in dfs], ignore_index=True)
        df_merged.to_csv(merged_csv, index=False, encoding='utf-8-sig')
        print(f"\nHợp nhất hoàn tất: {len(df_merged)} bản ghi -> {merged_csv}")
    else:
        print("Không tìm thấy dữ liệu nguồn để hợp nhất.")

if __name__ == '__main__':
    run_multi_source_crawlers()
