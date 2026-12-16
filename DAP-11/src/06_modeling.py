"""
Module 06: Kiểm tra Đa cộng tuyến (VIF), Huấn luyện & So sánh 4 Mô hình, Spatial CV & TreeSHAP
1. Ridge Regression (Tuyến tính Log-Log + Scikit-Learn Pipeline + Lọc VIF < 10)
2. LightGBM A (Baseline: Thuộc tính cơ bản + Quận/Huyện)
3. XGBoost Spatial (Họ Boosting đối chứng với đặc trưng không gian)
4. LightGBM B (Đề xuất: Quận/Huyện + Uber H3 Grid + 81 POI + Mặt tiền/Hẻm)
"""

import os
import sys
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, mean_absolute_percentage_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import lightgbm as lgb
import xgboost as xgb
import shap

os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.stdout.reconfigure(encoding='utf-8')
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'Segoe UI']
plt.rcParams['axes.unicode_minus'] = False


def compute_vif(df_num):
    """Tính hệ số phóng đại phương sai VIF = 1 / (1 - R2) cho từng biến số."""
    X = df_num.dropna().astype(float)
    vif = {}
    for col in X.columns:
        others = X.drop(columns=[col]).values
        r2 = LinearRegression().fit(others, X[col].values).score(others, X[col].values)
        vif[col] = round(float(1.0 / max(1.0 - r2, 1e-6)), 2)
    return vif


def eval_metrics(y_true, y_pred):
    return {
        'mae': float(mean_absolute_error(y_true, y_pred)),
        'rmse': float(np.sqrt(mean_squared_error(y_true, y_pred))),
        'r2': float(r2_score(y_true, y_pred)),
        'mape': float(mean_absolute_percentage_error(y_true, y_pred) * 100.0),
    }


def train_and_evaluate_models():
    df = pd.read_csv('data/processed/03_spatial_featured_real_estate.csv', low_memory=False)
    os.makedirs('models', exist_ok=True)
    os.makedirs('reports/figures', exist_ok=True)

    is_train = df['split_group'].astype(str).str.startswith('Train')
    train_df = df[is_train].copy().reset_index(drop=True)
    test_df = df[~is_train].copy().reset_index(drop=True)
    print(f"[*] Huấn luyện 4 mô hình | Train: {len(train_df):,} | Test: {len(test_df):,}")

    # 1. Kiểm tra đa cộng tuyến (VIF) trên tập Train
    poi_cols = [
        'dist_cbd_km', 'dist_nearest_metro_km', 'dist_nearest_hospital_km',
        'dist_nearest_university_km', 'dist_nearest_shopping_km',
        'dist_nearest_park_km', 'dist_airport_km',
    ]
    vif_cols = ['area', 'rooms', 'toilets', 'floors'] + poi_cols
    vif_scores = compute_vif(train_df[vif_cols])
    print("--- Kiểm tra VIF ---")
    for k, v in sorted(vif_scores.items(), key=lambda x: x[1], reverse=True):
        print(f"    {k:<28s}: VIF = {v:6.2f}")

    # 2. Khai báo đặc trưng & đồng bộ CategoricalDtype từ tập Train
    features_a = ['area', 'rooms', 'toilets', 'floors', 'property_type', 'legal_status', 'district']
    features_b = features_a + ['is_frontage', 'is_car_alley', 'h3_index'] + poi_cols + ['latitude', 'longitude']
    cat_cols = ['property_type', 'legal_status', 'district', 'h3_index']

    category_levels = {}
    for col in cat_cols:
        cats = sorted(train_df[col].astype(str).unique().tolist())
        category_levels[col] = cats
        dtype = pd.CategoricalDtype(categories=cats)
        train_df[col] = train_df[col].astype(str).astype(dtype)
        test_df[col] = test_df[col].astype(str).astype(dtype)

    y_train = train_df['price_billion'].values
    y_test = test_df['price_billion'].values
    y_train_log = np.log1p(y_train)

    # 3. Model 1: Ridge Regression (Log-Log + lọc biến VIF < 10 + Sklearn Pipeline)
    low_vif_poi = [c for c in poi_cols if vif_scores[c] < 10.0]
    ridge_num = ['log_area', 'rooms', 'toilets', 'floors', 'is_frontage', 'is_car_alley'] + low_vif_poi
    ridge_cat = ['property_type', 'legal_status', 'district']
    ridge_features = ridge_num + ridge_cat

    def make_ridge_df(src):
        base_cols = ['rooms', 'toilets', 'floors', 'is_frontage', 'is_car_alley'] + low_vif_poi + ridge_cat
        d = src[base_cols].copy()
        d['log_area'] = np.log1p(src['area'].values)
        for c in ridge_cat:
            d[c] = d[c].astype(str)
        return d[ridge_features]

    X_tr_r = make_ridge_df(train_df)
    X_te_r = make_ridge_df(test_df)
    model_ridge = Pipeline([
        ('prep', ColumnTransformer([
            ('num', StandardScaler(), ridge_num),
            ('cat', OneHotEncoder(handle_unknown='ignore'), ridge_cat),
        ])),
        ('reg', Ridge(alpha=10.0, random_state=42)),
    ])
    model_ridge.fit(X_tr_r, y_train_log)
    pred_ridge_test = np.expm1(np.clip(model_ridge.predict(X_te_r), 0, 5.2))
    pred_ridge_train = np.expm1(np.clip(model_ridge.predict(X_tr_r), 0, 5.2))
    m_ridge = eval_metrics(y_test, pred_ridge_test)
    m_ridge['train_r2'] = float(r2_score(y_train, pred_ridge_train))

    # 4. Model A: LightGBM Baseline (Quận/Huyện)
    model_a = lgb.LGBMRegressor(
        n_estimators=350, learning_rate=0.04, num_leaves=31, min_child_samples=20,
        subsample=0.8, colsample_bytree=0.8, reg_alpha=0.5, reg_lambda=1.0, random_state=42, verbose=-1
    )
    model_a.fit(train_df[features_a], y_train_log)
    pred_a_test = np.expm1(model_a.predict(test_df[features_a]))
    pred_a_train = np.expm1(model_a.predict(train_df[features_a]))
    m_a = eval_metrics(y_test, pred_a_test)
    m_a['train_r2'] = float(r2_score(y_train, pred_a_train))

    # 5. Model 3: XGBoost Spatial
    X_tr_b = train_df[features_b]
    X_te_b = test_df[features_b]
    model_xgb = xgb.XGBRegressor(
        n_estimators=400, learning_rate=0.04, max_depth=6, min_child_weight=10,
        subsample=0.8, colsample_bytree=0.8, reg_alpha=0.5, reg_lambda=2.0,
        enable_categorical=True, tree_method='hist', random_state=42, n_jobs=-1
    )
    model_xgb.fit(X_tr_b, y_train_log)
    pred_xgb_test = np.expm1(model_xgb.predict(X_te_b))
    pred_xgb_train = np.expm1(model_xgb.predict(X_tr_b))
    m_xgb = eval_metrics(y_test, pred_xgb_test)
    m_xgb['train_r2'] = float(r2_score(y_train, pred_xgb_train))

    # 6. Model B: LightGBM Spatial (Proposed)
    lgb_b_params = {
        'n_estimators': 450,
        'learning_rate': 0.03,
        'num_leaves': 31,
        'min_child_samples': 30,
        'subsample': 0.8,
        'colsample_bytree': 0.7,
        'reg_alpha': 1.0,
        'reg_lambda': 5.0,
        'cat_smooth': 50.0,
        'min_data_per_group': 50,
        'random_state': 42,
        'verbose': -1,
    }
    model_b = lgb.LGBMRegressor(**lgb_b_params)
    model_b.fit(X_tr_b, y_train_log)
    y_pred_b = np.expm1(model_b.predict(X_te_b))
    pred_b_train = np.expm1(model_b.predict(X_tr_b))
    m_b = eval_metrics(y_test, y_pred_b)
    m_b['train_r2'] = float(r2_score(y_train, pred_b_train))

    # 7. Kiểm định chéo không gian 5-Fold Spatial CV theo đúng cột spatial_fold
    cv_maes, cv_rmses, cv_r2s = [], [], []
    for fid in sorted(train_df['spatial_fold'].unique()):
        va = (train_df['spatial_fold'] == fid).values
        fm = lgb.LGBMRegressor(**lgb_b_params).fit(X_tr_b.iloc[~va], y_train_log[~va])
        vp = np.expm1(fm.predict(X_tr_b.iloc[va]))
        cv_maes.append(mean_absolute_error(y_train[va], vp))
        cv_rmses.append(np.sqrt(mean_squared_error(y_train[va], vp)))
        cv_r2s.append(r2_score(y_train[va], vp))

    # 8. Lưu mô hình & metadata
    joblib.dump(model_ridge, 'models/model_ridge_linear.pkl')
    joblib.dump(model_a, 'models/model_a_baseline.pkl')
    joblib.dump(model_xgb, 'models/model_xgboost_spatial.pkl')
    joblib.dump(model_b, 'models/model_b_spatial.pkl')

    with open('models/feature_metadata.json', 'w', encoding='utf-8') as f:
        json.dump({
            'features_a': features_a, 'features_b': features_b,
            'ridge_features': ridge_features, 'categorical_cols': cat_cols,
            'category_levels': category_levels,
        }, f, ensure_ascii=False, indent=2)

    imp_mae = (m_a['mae'] - m_b['mae']) / m_a['mae'] * 100.0
    imp_rmse = (m_a['rmse'] - m_b['rmse']) / m_a['rmse'] * 100.0
    imp_r2 = (m_b['r2'] - m_a['r2']) / max(abs(m_a['r2']), 1e-6) * 100.0

    with open('models/metrics_comparison.json', 'w', encoding='utf-8') as f:
        json.dump({
            'ridge_linear': m_ridge, 'model_a': m_a, 'xgboost_spatial': m_xgb, 'model_b': m_b,
            'spatial_cv_model_b': {
                'mae_mean': float(np.mean(cv_maes)), 'mae_std': float(np.std(cv_maes)),
                'rmse_mean': float(np.mean(cv_rmses)), 'rmse_std': float(np.std(cv_rmses)),
                'r2_mean': float(np.mean(cv_r2s)), 'r2_std': float(np.std(cv_r2s)),
            },
            'improvement_pct': {'mae_reduction_pct': imp_mae, 'rmse_reduction_pct': imp_rmse, 'r2_increase_pct': imp_r2},
            'vif_scores': vif_scores,
        }, f, ensure_ascii=False, indent=2)

    # 9. Biểu đồ 9: So sánh 4 mô hình & Thực tế vs Dự đoán
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.5))
    names = ['Ridge\n(Tuyến tính)', 'LightGBM A\n(Quận/Huyện)', 'XGBoost\n(Spatial)', 'LightGBM B\n(H3 + 81 POI)']
    maes = [m_ridge['mae'], m_a['mae'], m_xgb['mae'], m_b['mae']]
    rmses = [m_ridge['rmse'], m_a['rmse'], m_xgb['rmse'], m_b['rmse']]
    x = np.arange(len(names))
    b1 = axes[0].bar(x - 0.18, maes, 0.36, label='MAE', color='#e74c3c', edgecolor='black', alpha=0.85)
    b2 = axes[0].bar(x + 0.18, rmses, 0.36, label='RMSE', color='#2980b9', edgecolor='black', alpha=0.85)
    for b in list(b1) + list(b2):
        axes[0].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.15, f'{b.get_height():.2f}', ha='center', fontsize=9.5, fontweight='bold')
    axes[0].set(title='So Sánh Sai Số 4 Mô Hình (Tỷ VNĐ)', ylabel='Sai Số (Tỷ VNĐ)', xticks=x, xticklabels=names, ylim=(0, max(rmses) * 1.2))
    axes[0].legend()

    mask = (y_test <= 35) & (y_pred_b <= 35)
    axes[1].scatter(y_test[mask], y_pred_b[mask], alpha=0.4, color='#27ae60', s=28, label='Model B')
    axes[1].plot([0, 35], [0, 35], color='#c0392b', ls='--', lw=2, label='y = x')
    axes[1].set(title=f'Giá Thực Tế vs Dự Đoán Model B (R² = {m_b["r2"]:.4f})', xlabel='Thực Tế (Tỷ)', ylabel='Dự Đoán (Tỷ)', xlim=(0, 35), ylim=(0, 35))
    axes[1].legend()
    fig.tight_layout()
    fig.savefig('reports/figures/09_model_error_comparison.png', dpi=300, bbox_inches='tight')
    plt.close(fig)

    # 10. Biểu đồ 10: Giải thích bằng TreeSHAP
    sample_shap = X_te_b.sample(min(300, len(X_te_b)), random_state=42)
    explainer = shap.TreeExplainer(model_b)
    joblib.dump(explainer, 'models/shap_explainer.pkl')
    plt.figure(figsize=(13, 7.5))
    shap.summary_plot(explainer.shap_values(sample_shap), sample_shap, max_display=12, show=False)
    plt.title('Độ Đóng Góp Của Các Đặc Trưng (TreeSHAP Summary)', fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig('reports/figures/10_shap_summary_plot.png', dpi=300, bbox_inches='tight')
    plt.close()

    print("\n[*] TỔNG KẾT 4 MÔ HÌNH (TEST):")
    for label, m in [('Ridge (Tuyến tính)', m_ridge), ('LightGBM A (Quận)', m_a), ('XGBoost (Spatial)', m_xgb), ('LightGBM B (H3+POI)', m_b)]:
        print(f"    - {label:<20s}: MAE={m['mae']:.3f} | RMSE={m['rmse']:.3f} | R2={m['r2']:.4f} | MAPE={m['mape']:.1f}% | Train R2={m['train_r2']:.4f}")
    print(f"    - 5-Fold Spatial CV  : MAE={np.mean(cv_maes):.3f} ± {np.std(cv_maes):.3f} | R2={np.mean(cv_r2s):.4f} ± {np.std(cv_r2s):.4f}")


if __name__ == '__main__':
    train_and_evaluate_models()
