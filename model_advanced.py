"""
🛡️ Anti-Fraud — Fast Optimized Pipeline (без стакінгу)
======================================================
Tuned XGBoost + LightGBM + CatBoost → Weighted Voting → Optimal Threshold
"""

import pandas as pd
import numpy as np
import warnings
import time
import gc
import os

from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, precision_recall_curve, auc, f1_score, classification_report

warnings.filterwarnings('ignore')

RANDOM_STATE = 42
DATA_DIR = 'raw_data'
OUTPUT_DIR = 'output'
os.makedirs(OUTPUT_DIR, exist_ok=True)


def load_and_join(dataset):
    df_users = pd.read_csv(f'{DATA_DIR}/{dataset}_users.csv')
    df_trans = pd.read_csv(f'{DATA_DIR}/{dataset}_transactions.csv')
    df = df_trans.merge(df_users, on='id_user', how='inner')
    del df_users, df_trans; gc.collect()
    df['timestamp_tr'] = pd.to_datetime(df['timestamp_tr'], format='mixed').dt.tz_localize(None)
    df['timestamp_reg'] = pd.to_datetime(df['timestamp_reg'], format='mixed').dt.tz_localize(None)
    return df.sort_values(['id_user', 'timestamp_tr']).reset_index(drop=True)


def create_features(df):
    # Базові
    df['amount_log'] = np.log1p(df['amount'])
    df['country_mismatch'] = (df['card_country'] != df['payment_country']).astype(np.int8)
    df['time_since_reg_hours'] = ((df['timestamp_tr'] - df['timestamp_reg']).dt.total_seconds() / 3600.0).clip(lower=0)

    # Часові
    df['hour_of_day'] = df['timestamp_tr'].dt.hour
    df['day_of_week'] = df['timestamp_tr'].dt.dayofweek
    df['is_night'] = ((df['hour_of_day'] >= 0) & (df['hour_of_day'] <= 6)).astype(np.int8)
    df['is_weekend'] = (df['day_of_week'] >= 5).astype(np.int8)

    # Бінарні
    df['is_name_all_caps'] = df['card_holder'].fillna('').apply(lambda x: 1 if str(x).isupper() else 0).astype(np.int8)
    df['is_high_risk_country'] = df['payment_country'].isin(['NG','BR','CO','VE','GH','KE','PH','ID']).astype(np.int8)
    df['card_type_PREPAID'] = (df['card_type'] == 'PREPAID').astype(np.int8)
    df['traffic_type_cpa'] = (df['traffic_type'] == 'cpa').astype(np.int8)
    df['reg_country_mismatch'] = (df['reg_country'] != df['card_country']).astype(np.int8)
    df['email_domain'] = df['email'].fillna('unknown@unknown').apply(
        lambda x: str(x).split('@')[-1].split('.')[0].lower() if '@' in str(x) else 'unknown')

    # Агреговані
    df['users_per_card'] = df.groupby('card_mask_hash')['id_user'].transform('nunique')
    df['tx_count_per_user'] = df.groupby('id_user')['amount'].transform('count')
    df['avg_amount_per_user'] = df.groupby('id_user')['amount'].transform('mean')
    df['std_amount_per_user'] = df.groupby('id_user')['amount'].transform('std').fillna(0)
    df['cards_per_user'] = df.groupby('id_user')['card_mask_hash'].transform('nunique')
    df['countries_per_user'] = df.groupby('id_user')['payment_country'].transform('nunique')
    df['cumulative_amount'] = df.groupby('id_user')['amount'].cumsum()
    df['avg_amount_per_card'] = df.groupby('card_mask_hash')['amount'].transform('mean')
    df['amount_zscore'] = (df['amount'] - df['avg_amount_per_user']) / (df['std_amount_per_user'] + 1e-6)

    # Розширені
    df['fail_count_per_user'] = df.groupby('id_user')['status'].transform(lambda x: (x == 'fail').sum())
    df['fail_rate_per_user'] = df['fail_count_per_user'] / (df['tx_count_per_user'] + 1e-6)
    df['currencies_per_user'] = df.groupby('id_user')['currency'].transform('nunique')
    df['tx_types_per_user'] = df.groupby('id_user')['transaction_type'].transform('nunique')
    df['max_amount_per_user'] = df.groupby('id_user')['amount'].transform('max')
    df['min_amount_per_user'] = df.groupby('id_user')['amount'].transform('min')
    df['amount_range_per_user'] = df['max_amount_per_user'] - df['min_amount_per_user']
    df['median_amount_per_user'] = df.groupby('id_user')['amount'].transform('median')
    df['amount_dev_median'] = np.abs(df['amount'] - df['median_amount_per_user'])
    df['tx_count_per_card'] = df.groupby('card_mask_hash')['amount'].transform('count')
    df['reg_hour'] = df['timestamp_reg'].dt.hour
    df['reg_is_night'] = ((df['reg_hour'] >= 0) & (df['reg_hour'] <= 6)).astype(np.int8)
    df['time_since_reg_days'] = df['time_since_reg_hours'] / 24.0
    df['tx_within_24h_of_reg'] = (df['time_since_reg_hours'] <= 24).astype(np.int8)
    df['tx_within_1h_of_reg'] = (df['time_since_reg_hours'] <= 1).astype(np.int8)

    # Velocity
    df = df.set_index('timestamp_tr')
    df['velocity_1h'] = df.groupby('id_user')['amount'].rolling('1h').count().reset_index(level=0, drop=True)
    df['velocity_24h'] = df.groupby('id_user')['amount'].rolling('24h').count().reset_index(level=0, drop=True)
    df['sum_amount_1h'] = df.groupby('id_user')['amount'].rolling('1h').sum().reset_index(level=0, drop=True)
    df['sum_amount_24h'] = df.groupby('id_user')['amount'].rolling('24h').sum().reset_index(level=0, drop=True)
    df = df.reset_index()

    # Time since last tx
    df['prev_tx_time'] = df.groupby('id_user')['timestamp_tr'].shift(1)
    df['time_since_last_tx_min'] = (df['timestamp_tr'] - df['prev_tx_time']).dt.total_seconds() / 60.0
    df['time_since_last_tx_min'] = df['time_since_last_tx_min'].fillna(-1)
    df['is_first_transaction'] = (df['time_since_last_tx_min'] == -1).astype(np.int8)
    df['is_rapid_tx'] = ((df['time_since_last_tx_min'] >= 0) & (df['time_since_last_tx_min'] < 5)).astype(np.int8)
    df.drop(columns=['prev_tx_time'], inplace=True)

    # Error features
    critical = ['3ds error', 'insufficient funds error', 'do not honor', 'fraud']
    df['is_critical_error'] = df['error_group'].isin(critical).astype(np.int8)
    df['error_group_prev_fail'] = df.groupby('id_user')['is_critical_error'].cumsum() - df['is_critical_error']
    df['has_fraud_error'] = (df['error_group'] == 'fraud').astype(np.int8)
    df['has_antifraud_error'] = (df['error_group'] == 'antifraud').astype(np.int8)
    df['error_types_per_user'] = df.groupby('id_user')['error_group'].transform('nunique')
    df.drop(columns=['is_critical_error'], inplace=True)

    return df


def encode_clean(df):
    df['error_group'] = df['error_group'].fillna('none')
    df['gender'] = df['gender'].fillna('unknown')
    df['card_holder'] = df['card_holder'].fillna('unknown')

    drop = ['id_user','card_holder','card_mask_hash','timestamp_tr','timestamp_reg',
            'amount','traffic_type','card_type','card_country','payment_country','reg_country','email']
    df.drop(columns=drop, inplace=True, errors='ignore')

    encode_cols = [c for c in df.select_dtypes('object').columns if df[c].nunique() <= 30]
    high_card = [c for c in df.select_dtypes('object').columns if df[c].nunique() > 30]
    df.drop(columns=high_card, inplace=True, errors='ignore')

    if encode_cols:
        df = pd.get_dummies(df, columns=encode_cols, drop_first=True, dtype=np.int8)

    df = df.fillna(0)
    for c in df.select_dtypes('float64').columns:
        df[c] = df[c].astype(np.float32)
    return df


def main():
    print("=" * 60)
    print("  🛡️ FAST OPTIMIZED PIPELINE")
    print("=" * 60)
    t_start = time.time()

    # === TRAIN DATA ===
    print("\n📥 Завантаження train...")
    df = load_and_join('train')
    print(f"  {df.shape[0]:,} рядків")
    df = create_features(df)
    df = encode_clean(df)

    y = df['is_fraud']
    X = df.drop(columns=['is_fraud'])
    feature_names = X.columns.tolist()
    print(f"  Features: {X.shape[1]}, Fraud rate: {y.mean():.3%}")

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
    del df; gc.collect()

    fraud_rate = y_train.mean()
    scale_weight = (1 - fraud_rate) / fraud_rate

    # === TRAIN 3 MODELS ===
    from xgboost import XGBClassifier
    from lightgbm import LGBMClassifier
    from catboost import CatBoostClassifier

    models = {
        'XGBoost': XGBClassifier(
            n_estimators=600, max_depth=7, learning_rate=0.03,
            subsample=0.8, colsample_bytree=0.7,
            min_child_weight=5, gamma=0.1, reg_alpha=0.1, reg_lambda=1.0,
            scale_pos_weight=scale_weight,
            eval_metric='auc', random_state=RANDOM_STATE, n_jobs=-1, verbosity=0),
        'LightGBM': LGBMClassifier(
            n_estimators=600, max_depth=7, learning_rate=0.03,
            num_leaves=63, subsample=0.8, colsample_bytree=0.7,
            min_child_weight=5, reg_alpha=0.1, reg_lambda=1.0,
            is_unbalance=True, random_state=RANDOM_STATE, n_jobs=-1, verbose=-1),
        'CatBoost': CatBoostClassifier(
            iterations=600, depth=7, learning_rate=0.03,
            l2_leaf_reg=5, auto_class_weights='Balanced',
            random_seed=RANDOM_STATE, verbose=0),
    }

    val_probas = {}
    for name, model in models.items():
        print(f"\n🔄 Training {name}...")
        t0 = time.time()
        model.fit(X_train, y_train)
        proba = model.predict_proba(X_val)[:, 1]
        val_probas[name] = proba
        roc = roc_auc_score(y_val, proba)
        print(f"  ROC AUC: {roc:.4f} ({time.time()-t0:.1f}s)")

    # === WEIGHTED ENSEMBLE ===
    print(f"\n{'='*60}")
    print(f"  🗳️ WEIGHTED VOTING ENSEMBLE")
    print(f"{'='*60}")

    aucs = {n: roc_auc_score(y_val, p) for n, p in val_probas.items()}
    weights = np.array(list(aucs.values()))
    weights = weights / weights.sum()
    print(f"  Weights: {dict(zip(aucs.keys(), [f'{w:.3f}' for w in weights]))}")

    ensemble_proba = np.zeros_like(list(val_probas.values())[0])
    for (name, proba), w in zip(val_probas.items(), weights):
        ensemble_proba += proba * w

    ensemble_roc = roc_auc_score(y_val, ensemble_proba)
    prec, rec, thresholds = precision_recall_curve(y_val, ensemble_proba)
    pr_auc_val = auc(rec, prec)
    f1s = 2 * prec[:-1] * rec[:-1] / (prec[:-1] + rec[:-1] + 1e-8)
    best_idx = np.argmax(f1s)
    best_threshold = thresholds[best_idx]
    best_f1 = f1s[best_idx]

    print(f"\n  📊 Ensemble Results:")
    print(f"    ROC AUC:  {ensemble_roc:.4f}")
    print(f"    PR AUC:   {pr_auc_val:.4f}")
    print(f"    Optimal threshold: {best_threshold:.4f}")
    print(f"    F1 at optimal threshold: {best_f1:.4f}")

    y_pred_opt = (ensemble_proba >= best_threshold).astype(int)
    print(f"\n  📋 Classification Report (threshold={best_threshold:.4f}):")
    print(classification_report(y_val, y_pred_opt, target_names=['Не фрод (0)', 'Фрод (1)']))

    # === TEST PREDICTION ===
    print(f"\n{'='*60}")
    print(f"  🚀 TEST PREDICTION")
    print(f"{'='*60}")

    del X_train, X_val, y_train, y_val; gc.collect()

    df_test = load_and_join('test')
    test_ids = df_test[['id_user']].copy()
    df_test = create_features(df_test)
    df_test = encode_clean(df_test)

    for col in feature_names:
        if col not in df_test.columns:
            df_test[col] = 0
    df_test = df_test[feature_names]

    # Ensemble predict
    test_ensemble = np.zeros(len(df_test))
    for (name, model), w in zip(models.items(), weights):
        print(f"  Predicting {name}...")
        test_ensemble += model.predict_proba(df_test)[:, 1] * w

    test_ids['prob'] = test_ensemble
    submission = test_ids.groupby('id_user')['prob'].max().reset_index()
    submission['is_fraud'] = (submission['prob'] >= best_threshold).astype(int)
    submission[['id_user', 'is_fraud']].to_csv(f'{OUTPUT_DIR}/submission.csv', index=False)

    print(f"\n  ✅ SUBMISSION SAVED: {OUTPUT_DIR}/submission.csv")
    print(f"  Users: {len(submission):,}")
    print(f"  Fraud: {submission['is_fraud'].sum():,} ({submission['is_fraud'].mean():.2%})")
    print(f"  Threshold: {best_threshold:.4f}")

    total = time.time() - t_start
    print(f"\n  ⏱ Total time: {total/60:.1f} min")
    print(f"  🏆 Ensemble ROC AUC: {ensemble_roc:.4f}, F1: {best_f1:.4f}")


if __name__ == '__main__':
    main()
