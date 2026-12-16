"""
Module 05: Khám phá & Trực quan hóa Dữ liệu (EDA) - Xuất 8 biểu đồ chuẩn 300 DPI.
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.stdout.reconfigure(encoding='utf-8')
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'Segoe UI']
plt.rcParams['axes.unicode_minus'] = False
sns.set_theme(style="whitegrid", font_scale=1.05, palette="deep")


def save_fig(fig, name):
    path = f'reports/figures/{name}'
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"[+] {path}")


def generate_eda_visualizations():
    df = pd.read_csv('data/processed/03_spatial_featured_real_estate.csv', low_memory=False)
    os.makedirs('reports/figures', exist_ok=True)
    print(f"[*] Bắt đầu xuất 8 biểu đồ EDA ({len(df):,} mẫu)...")

    # 1. Phân phối giá bán & biến đổi log(1 + Giá)
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    sns.histplot(df[df['price_billion'] <= 35]['price_billion'], kde=True, ax=axes[0], color='#1f77b4', bins=35)
    axes[0].axvline(df['price_billion'].median(), color='#e74c3c', ls='--', lw=2, label=f"Trung vị: {df['price_billion'].median():.2f} Tỷ")
    axes[0].axvline(df['price_billion'].mean(), color='#f39c12', ls=':', lw=2, label=f"Trung bình: {df['price_billion'].mean():.2f} Tỷ")
    axes[0].set(title='Phân phối Giá BĐS Phổ Biến (<= 35 Tỷ)', xlabel='Tổng Giá Bán (Tỷ VNĐ)', ylabel='Số Lượng Tin Đăng')
    axes[0].legend()

    sns.histplot(np.log1p(df['price_billion']), kde=True, ax=axes[1], color='#2ca02c', bins=35)
    axes[1].set(title='Phân phối Chuẩn Hóa log(1 + Giá)', xlabel='log(1 + Giá Tỷ VNĐ)', ylabel='Số Lượng Tin Đăng')
    save_fig(fig, '01_price_distribution.png')

    # 2. Tương quan Diện tích vs Tổng giá theo Loại hình
    fig, ax = plt.subplots(figsize=(14, 7.5))
    sub = df[(df['area'].between(15, 300)) & (df['price_billion'] <= 40)]
    sns.scatterplot(data=sub, x='area', y='price_billion', hue='property_type', alpha=0.6, s=45, ax=ax)
    sns.regplot(data=sub, x='area', y='price_billion', scatter=False, ax=ax, color='#2c3e50', line_kws={'ls': '--', 'lw': 2})
    ax.set(title='Tương Quan Diện Tích (m²) và Tổng Giá Bán (Tỷ VNĐ)', xlabel='Diện Tích (m²)', ylabel='Tổng Giá Bán (Tỷ VNĐ)')
    ax.legend(title='Loại Hình BĐS', bbox_to_anchor=(1.02, 1), loc='upper left')
    save_fig(fig, '02_area_vs_price_scatter.png')

    # 3. Boxplot Giá theo Quận/Huyện (sắp theo trung vị)
    fig, ax = plt.subplots(figsize=(15, 10))
    meds = df.groupby('district')['price_billion'].median().sort_values(ascending=False)
    sns.boxplot(
        data=df[df['price_billion'] <= 30], y='district', x='price_billion', hue='district',
        order=meds.index, palette=sns.color_palette("mako_r", len(meds)), ax=ax, showfliers=False, legend=False
    )
    for i, (dist, val) in enumerate(meds.items()):
        ax.text(val + 0.3, i, f'{val:.1f} Tỷ', va='center', fontsize=9.5, fontweight='bold')
    ax.set(title='Phân Bố Giá BĐS Theo Quận / Huyện TP.HCM', xlabel='Tổng Giá Bán (Tỷ VNĐ)', ylabel='Quận / Huyện')
    save_fig(fig, '03_district_price_boxplot.png')

    # 4. Cơ cấu Loại hình BĐS & Pháp lý
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    for ax, col, title, color in [
        (axes[0], 'property_type', 'Cơ Cấu Theo Loại Hình BĐS', '#3498db'),
        (axes[1], 'legal_status', 'Cơ Cấu Theo Tình Trạng Pháp Lý', '#e67e22'),
    ]:
        cnt = df[col].value_counts()
        bars = ax.barh(cnt.index, cnt.values, color=color, edgecolor='black', alpha=0.85)
        for b in bars:
            w = b.get_width()
            ax.text(w + 40, b.get_y() + b.get_height() / 2, f'{int(w):,} ({w/len(df)*100:.1f}%)', va='center', fontsize=9.5, fontweight='bold')
        ax.set(title=title, xlabel='Số Lượng Tin Đăng')
        ax.set_xlim(0, cnt.max() * 1.28)
    save_fig(fig, '04_property_type_distribution.png')

    # 5. Ma trận Tương quan (Heatmap)
    fig, ax = plt.subplots(figsize=(12, 9))
    num_cols = ['price_billion', 'area', 'rooms', 'toilets', 'floors', 'dist_cbd_km', 'dist_nearest_metro_km', 'dist_nearest_hospital_km', 'dist_nearest_university_km']
    labels = ['Tổng Giá (Tỷ)', 'Diện Tích (m²)', 'Phòng Ngủ', 'Số WC', 'Số Tầng', 'Cách CBD Q1', 'Cách Metro', 'Cách Bệnh Viện', 'Cách ĐH']
    corr_df = df[num_cols].copy()
    corr_df.columns = labels
    corr = corr_df.corr()
    sns.heatmap(corr, mask=np.triu(np.ones_like(corr, dtype=bool)), annot=True, fmt='.2f', cmap='coolwarm', vmin=-0.8, vmax=0.8, square=True, ax=ax)
    ax.set_title('Ma Trận Tương Quan Tuyến Tính Đa Biến (Pearson r)', fontweight='bold')
    save_fig(fig, '05_correlation_heatmap.png')

    # 6. Mật độ không gian TP.HCM (Hexbin)
    fig, ax = plt.subplots(figsize=(12, 9))
    m_df = df[df['latitude'].between(10.60, 10.95) & df['longitude'].between(106.50, 106.90)]
    hb = ax.hexbin(m_df['longitude'], m_df['latitude'], gridsize=45, cmap='YlOrRd', mincnt=1, bins='log', edgecolors='gray', linewidths=0.2)
    fig.colorbar(hb, ax=ax, fraction=0.046, pad=0.04, label='Số lượng BĐS (Log10)')
    ax.set(title='Bản Đồ Mật Độ Không Gian BĐS TP.HCM', xlabel='Kinh Độ (Longitude)', ylabel='Vĩ Độ (Latitude)')
    ax.set_aspect('equal', adjustable='box')
    save_fig(fig, '06_h3_grid_spatial_density.png')

    # 7. Khoảng cách 4 nhóm POI chính vs Giá bán
    fig, axes = plt.subplots(2, 2, figsize=(15, 11))
    poi_df = df[df['price_billion'] <= 30]
    specs = [
        (axes[0, 0], 'dist_cbd_km', '1. Khoảng Cách Tới CBD Quận 1 (km)', '#e74c3c'),
        (axes[0, 1], 'dist_nearest_metro_km', '2. Khoảng Cách Tới Ga Metro (km)', '#2980b9'),
        (axes[1, 0], 'dist_nearest_hospital_km', '3. Khoảng Cách Tới Bệnh Viện (km)', '#27ae60'),
        (axes[1, 1], 'dist_nearest_university_km', '4. Khoảng Cách Tới Trường ĐH (km)', '#8e44ad'),
    ]
    for ax, col, title, color in specs:
        sns.scatterplot(data=poi_df, x=col, y='price_billion', alpha=0.3, color=color, s=25, ax=ax)
        sns.regplot(data=poi_df, x=col, y='price_billion', scatter=False, color='#2c3e50', line_kws={'lw': 2}, ax=ax)
        ax.set(title=title, xlabel='Khoảng Cách (km)', ylabel='Giá Bán (Tỷ VNĐ)')
    save_fig(fig, '07_distance_to_poi_distribution.png')

    # 8. Trung vị giá theo Số phòng ngủ & Số tầng
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    for ax, col, hi, title, xlabel, color in [
        (axes[0], 'rooms', 8, 'Trung Vị Giá Theo Số Phòng Ngủ', 'Số Phòng Ngủ', '#3498db'),
        (axes[1], 'floors', 6, 'Trung Vị Giá Theo Số Tầng Nhà', 'Số Tầng', '#9b59b6'),
    ]:
        agg = df[df[col].between(1, hi)].groupby(col)['price_billion'].median()
        bars = ax.bar([str(int(k)) for k in agg.index], agg.values, color=color, edgecolor='black', alpha=0.85, width=0.55)
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.15, f'{b.get_height():.1f} Tỷ', ha='center', fontsize=9.5, fontweight='bold')
        ax.set(title=title, xlabel=xlabel, ylabel='Trung Vị Giá (Tỷ VNĐ)')
        ax.set_ylim(0, agg.max() * 1.18)
    save_fig(fig, '08_rooms_floors_price_bar.png')

    print("[*] Hoàn tất 8 biểu đồ EDA.")


if __name__ == '__main__':
    generate_eda_visualizations()
