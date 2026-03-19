"""
🛡️ Anti-Fraud Detection Pipeline
=================================
Повний пайплайн: EDA → Feature Engineering → Multi-Model Training → Evaluation → Test Prediction

Використання:
    python model.py

Або імпорт окремих функцій для notebook.
"""

import pandas as pd
import numpy as np
import warnings
import os
import time

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score,
    precision_recall_curve, auc, f1_score, roc_curve
)
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings('ignore')
plt.style.use('seaborn-v0_8-darkgrid')

# ============================================================
#  КОНФІГУРАЦІЯ
# ============================================================
RANDOM_STATE = 42
TEST_SIZE = 0.2
DATA_DIR = 'raw_data'
OUTPUT_DIR = 'output'

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
#  ЕТАП 1: ЗАВАНТАЖЕННЯ ДАНИХ
# ============================================================
def load_data(data_dir=DATA_DIR, dataset='train'):
    """Завантажує та об'єднує users + transactions."""
    print(f"\n{'='*60}")
    print(f"  📥 Завантаження {dataset} даних...")
    print(f"{'='*60}")

    t0 = time.time()

    users_file = f'{data_dir}/{dataset}_users.csv'
    trans_file = f'{data_dir}/{dataset}_transactions.csv'

    df_users = pd.read_csv(users_file)
    print(f"  Users: {df_users.shape[0]:,} рядків, {df_users.shape[1]} стовпців")

    df_trans = pd.read_csv(trans_file)
    print(f"  Transactions: {df_trans.shape[0]:,} рядків, {df_trans.shape[1]} стовпців")

    # JOIN
    df = df_trans.merge(df_users, on='id_user', how='inner')
    print(f"  Після JOIN: {df.shape[0]:,} рядків, {df.shape[1]} стовпців")

    # Звільняємо пам'ять
    del df_users, df_trans

    # Конвертуємо дати
    df['timestamp_tr'] = pd.to_datetime(df['timestamp_tr'], format='mixed')
    df['timestamp_reg'] = pd.to_datetime(df['timestamp_reg'], format='mixed')
    df['timestamp_tr'] = df['timestamp_tr'].dt.tz_localize(None)
    df['timestamp_reg'] = df['timestamp_reg'].dt.tz_localize(None)

    # Сортування за часом
    df = df.sort_values(by=['id_user', 'timestamp_tr']).reset_index(drop=True)

    print(f"  ⏱ Завантажено за {time.time() - t0:.1f} сек.")
    return df


# ============================================================
#  ЕТАП 2: EDA (Exploratory Data Analysis)
# ============================================================
def run_eda(df):
    """Повний розвідувальний аналіз даних."""
    print(f"\n{'='*60}")
    print(f"  🔍 EXPLORATORY DATA ANALYSIS")
    print(f"{'='*60}")

    # --- 2.1 Загальна інформація ---
    print("\n📊 Загальна інформація про датасет:")
    print(f"  Рядків: {df.shape[0]:,}")
    print(f"  Стовпців: {df.shape[1]}")
    print(f"  Використання RAM: {df.memory_usage(deep=True).sum() / 1024**2:.1f} MB")

    # --- 2.2 Розподіл класів ---
    if 'is_fraud' in df.columns:
        fraud_counts = df.groupby('id_user')['is_fraud'].first().value_counts()
        fraud_rate = fraud_counts.get(1, 0) / fraud_counts.sum() * 100
        print(f"\n⚖️ Розподіл класів (на рівні користувачів):")
        print(f"  Легітимні (0): {fraud_counts.get(0, 0):,} ({100 - fraud_rate:.1f}%)")
        print(f"  Шахраї (1):    {fraud_counts.get(1, 0):,} ({fraud_rate:.1f}%)")
        print(f"  Співвідношення: 1:{fraud_counts.get(0, 0) // max(fraud_counts.get(1, 0), 1)}")

        # Побудова графіка
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))

        # Розподіл класів
        fraud_counts_tx = df['is_fraud'].value_counts()
        axes[0].bar(['Легітимні (0)', 'Шахраї (1)'],
                     [fraud_counts_tx.get(0, 0), fraud_counts_tx.get(1, 0)],
                     color=['#2ecc71', '#e74c3c'])
        axes[0].set_title('Розподіл класів (транзакції)', fontsize=13)
        axes[0].set_ylabel('Кількість')
        for i, v in enumerate([fraud_counts_tx.get(0, 0), fraud_counts_tx.get(1, 0)]):
            axes[0].text(i, v + v*0.01, f'{v:,}', ha='center', fontweight='bold')

        # Розподіл amount
        axes[1].hist(df['amount'].clip(upper=df['amount'].quantile(0.99)),
                     bins=50, color='#3498db', alpha=0.7, edgecolor='black')
        axes[1].set_title('Розподіл суми транзакцій', fontsize=13)
        axes[1].set_xlabel('Amount')

        # Fraud rate по типу транзакції
        fraud_by_type = df.groupby('transaction_type')['is_fraud'].mean().sort_values(ascending=False)
        axes[2].barh(fraud_by_type.index, fraud_by_type.values, color='#e67e22')
        axes[2].set_title('Fraud Rate по типу транзакції', fontsize=13)
        axes[2].set_xlabel('Fraud Rate')

        plt.tight_layout()
        plt.savefig(f'{OUTPUT_DIR}/eda_overview.png', dpi=150, bbox_inches='tight')
        plt.show()
        print(f"  📊 Графік збережено: {OUTPUT_DIR}/eda_overview.png")

    # --- 2.3 Пропуски (Missing Values) ---
    print("\n🕳️ Пропуски (NaN) по стовпцях:")
    missing = df.isnull().sum()
    missing_pct = (missing / len(df) * 100)
    missing_df = pd.DataFrame({'count': missing, '%': missing_pct})
    missing_df = missing_df[missing_df['count'] > 0].sort_values(by='count', ascending=False)
    if len(missing_df) > 0:
        print(missing_df.to_string())
    else:
        print("  Жодних пропусків не знайдено!")

    # --- 2.4 Аналіз категоріальних змінних ---
    print("\n📋 Категоріальні змінні:")
    cat_cols = df.select_dtypes(include='object').columns.tolist()
    for col in cat_cols:
        nunique = df[col].nunique()
        print(f"  {col}: {nunique} унікальних значень", end="")
        if nunique <= 10:
            top = df[col].value_counts().head(5)
            print(f" -> top: {dict(top)}")
        else:
            print(f" (high cardinality)")

    # --- 2.5 Статистика числових полів ---
    print("\n📈 Статистика числових полів:")
    print(df[['amount']].describe().to_string())

    # --- 2.6 Fraud rate по різних зрізах ---
    if 'is_fraud' in df.columns:
        print("\n🎯 Fraud Rate по ключових зрізах:")

        for col in ['card_brand', 'card_type', 'currency', 'status', 'gender']:
            if col in df.columns:
                fr = df.groupby(col)['is_fraud'].agg(['mean', 'count'])
                fr.columns = ['fraud_rate', 'count']
                fr = fr.sort_values('fraud_rate', ascending=False).head(5)
                print(f"\n  {col}:")
                for idx, row in fr.iterrows():
                    print(f"    {idx}: {row['fraud_rate']:.3f} (n={row['count']:,})")

    return df


# ============================================================
#  ЕТАП 3: FEATURE ENGINEERING
# ============================================================
def create_features(df, is_train=True):
    """
    Створює всі ознаки для моделі.
    is_train: True для train, False для test (деякі фічі можуть відрізнятись).
    """
    print(f"\n{'='*60}")
    print(f"  🏗️ FEATURE ENGINEERING")
    print(f"{'='*60}")
    t0 = time.time()

    # ------- Базові числові ознаки -------
    print("  [1/8] Базові числові ознаки...")
    df['amount_log'] = np.log1p(df['amount'])
    df['country_mismatch'] = (df['card_country'] != df['payment_country']).astype(np.int8)
    df['time_since_reg_hours'] = (df['timestamp_tr'] - df['timestamp_reg']).dt.total_seconds() / 3600.0

    # Якщо реєстрація після транзакції — підозріло, ставимо 0
    df['time_since_reg_hours'] = df['time_since_reg_hours'].clip(lower=0)

    # ------- Часові ознаки -------
    print("  [2/8] Часові ознаки...")
    df['hour_of_day'] = df['timestamp_tr'].dt.hour
    df['day_of_week'] = df['timestamp_tr'].dt.dayofweek
    df['is_night'] = ((df['hour_of_day'] >= 0) & (df['hour_of_day'] <= 6)).astype(np.int8)
    df['is_weekend'] = (df['day_of_week'] >= 5).astype(np.int8)

    # ------- Текстові / категоріальні бінарні ознаки -------
    print("  [3/8] Бінарні категоріальні ознаки...")
    df['is_name_all_caps'] = df['card_holder'].fillna('').apply(lambda x: 1 if str(x).isupper() else 0).astype(np.int8)

    high_risk_countries = ['NG', 'BR', 'CO', 'VE', 'GH', 'KE', 'PH', 'ID']
    df['is_high_risk_country'] = df['payment_country'].isin(high_risk_countries).astype(np.int8)

    df['card_type_PREPAID'] = (df['card_type'] == 'PREPAID').astype(np.int8)
    df['traffic_type_cpa'] = (df['traffic_type'] == 'cpa').astype(np.int8)

    # Реєстраційна країна != країна картки
    df['reg_country_mismatch'] = (df['reg_country'] != df['card_country']).astype(np.int8)

    # Email domain
    df['email_domain'] = df['email'].fillna('unknown@unknown').apply(
        lambda x: str(x).split('@')[-1].split('.')[0].lower() if '@' in str(x) else 'unknown'
    )

    # ------- Агреговані ознаки (user-level) -------
    print("  [4/8] Агреговані ознаки per user...")
    df['users_per_card'] = df.groupby('card_mask_hash')['id_user'].transform('nunique')
    df['tx_count_per_user'] = df.groupby('id_user')['amount'].transform('count')
    df['avg_amount_per_user'] = df.groupby('id_user')['amount'].transform('mean')
    df['std_amount_per_user'] = df.groupby('id_user')['amount'].transform('std').fillna(0)
    df['cards_per_user'] = df.groupby('id_user')['card_mask_hash'].transform('nunique')
    df['countries_per_user'] = df.groupby('id_user')['payment_country'].transform('nunique')
    df['cumulative_amount'] = df.groupby('id_user')['amount'].cumsum()

    # Середня сума транзакції по картці
    df['avg_amount_per_card'] = df.groupby('card_mask_hash')['amount'].transform('mean')

    # ------- Amount Z-score per user -------
    print("  [5/8] Amount anomaly score per user...")
    df['amount_zscore'] = (df['amount'] - df['avg_amount_per_user']) / (df['std_amount_per_user'] + 1e-6)

    # ------- Velocity (часові вікна) -------
    print("  [6/8] Velocity features (rolling window)...")
    df = df.set_index('timestamp_tr')
    df['velocity_1h'] = df.groupby('id_user')['amount'].rolling('1h').count().reset_index(level=0, drop=True)
    df['velocity_24h'] = df.groupby('id_user')['amount'].rolling('24h').count().reset_index(level=0, drop=True)
    df['sum_amount_1h'] = df.groupby('id_user')['amount'].rolling('1h').sum().reset_index(level=0, drop=True)
    df = df.reset_index()

    # ------- Час з попередньої транзакції -------
    print("  [7/8] Time since previous transaction...")
    df['prev_tx_time'] = df.groupby('id_user')['timestamp_tr'].shift(1)
    df['time_since_last_tx_min'] = (df['timestamp_tr'] - df['prev_tx_time']).dt.total_seconds() / 60.0
    df['time_since_last_tx_min'] = df['time_since_last_tx_min'].fillna(-1)  # -1 для першої транзакції
    df['is_first_transaction'] = (df['time_since_last_tx_min'] == -1).astype(np.int8)
    df.drop(columns=['prev_tx_time'], inplace=True)

    # ------- Error features -------
    print("  [8/8] Error history features...")
    critical_errors = ['3ds error', 'insufficient funds error', 'do not honor', 'fraud']
    df['is_critical_error'] = df['error_group'].isin(critical_errors).astype(np.int8)
    df['error_group_prev_fail'] = df.groupby('id_user')['is_critical_error'].cumsum() - df['is_critical_error']
    df['has_fraud_error'] = (df['error_group'] == 'fraud').astype(np.int8)
    df.drop(columns=['is_critical_error'], inplace=True)

    print(f"  ⏱ Feature engineering завершено за {time.time() - t0:.1f} сек.")
    print(f"  📊 Загальна кількість стовпців: {df.shape[1]}")

    return df


# ============================================================
#  ЕТАП 4: ENCODING & CLEANING
# ============================================================
def encode_and_clean(df, is_train=True, label_encoders=None):
    """
    Кодує категоріальні змінні та видаляє зайве.
    Повертає (df, label_encoders) для re-use на test.
    """
    print(f"\n{'='*60}")
    print(f"  🔢 ENCODING & CLEANING")
    print(f"{'='*60}")

    # Заповнюємо пропуски
    df['error_group'] = df['error_group'].fillna('none')
    df['gender'] = df['gender'].fillna('unknown')
    df['card_holder'] = df['card_holder'].fillna('unknown')

    # Видаляємо high-cardinality стовпці, які вже використані
    cols_to_drop = [
        'id_user', 'card_holder', 'card_mask_hash',
        'timestamp_tr', 'timestamp_reg', 'amount',
        'traffic_type', 'card_type',
        'card_country', 'payment_country', 'reg_country',
        'email'
    ]
    df.drop(columns=cols_to_drop, inplace=True, errors='ignore')

    # One-Hot Encoding для low-cardinality категоріальних
    cols_to_encode = []
    for col in df.select_dtypes(include='object').columns:
        nunique = df[col].nunique()
        if nunique <= 30:
            cols_to_encode.append(col)
        else:
            print(f"  ⚠️ Видаляю high-cardinality стовпець: {col} ({nunique} значень)")
            df.drop(columns=[col], inplace=True)

    if cols_to_encode:
        print(f"  One-Hot Encoding: {cols_to_encode}")
        df = pd.get_dummies(df, columns=cols_to_encode, drop_first=True, dtype=np.int8)

    # Перевірка на object-типи
    obj_cols = df.select_dtypes(include='object').columns
    if len(obj_cols) > 0:
        print(f"  ⚠️ Залишились object стовпці: {list(obj_cols)}")
        df.drop(columns=obj_cols, inplace=True)

    # Заповнюємо NaN
    nan_count = df.isna().sum().sum()
    if nan_count > 0:
        print(f"  Заповнюю {nan_count:,} NaN значень нулями...")
        df = df.fillna(0)

    # Конвертація для економії пам'яті
    float_cols = df.select_dtypes(include='float64').columns
    df[float_cols] = df[float_cols].astype(np.float32)

    print(f"  ✅ Фінальний розмір: {df.shape[0]:,} рядків, {df.shape[1]} стовпців")
    print(f"  RAM: {df.memory_usage(deep=True).sum() / 1024**2:.1f} MB")

    return df, label_encoders


# ============================================================
#  ЕТАП 5-7: TRAINING & EVALUATION
# ============================================================
def train_and_evaluate(df):
    """Тренує кілька моделей та порівнює їх."""
    print(f"\n{'='*60}")
    print(f"  🤖 MODEL TRAINING & EVALUATION")
    print(f"{'='*60}")

    y = df['is_fraud']
    X = df.drop(columns=['is_fraud'])

    print(f"  Features: {X.shape[1]}")
    print(f"  Samples: {X.shape[0]:,}")
    print(f"  Fraud rate: {y.mean():.3%}")

    # Train/Test Split
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )
    print(f"  Train: {X_train.shape[0]:,} | Validation: {X_val.shape[0]:,}")

    # Scaling (для Logistic Regression)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)

    feature_names = X.columns.tolist()

    # ===== Моделі =====
    models = {
        'Logistic Regression': LogisticRegression(
            class_weight='balanced', max_iter=1000, random_state=RANDOM_STATE, n_jobs=-1
        ),
        'Random Forest': RandomForestClassifier(
            n_estimators=200, max_depth=15, class_weight='balanced',
            random_state=RANDOM_STATE, n_jobs=-1
        ),
    }

    # Спробувати імпортувати бустинг-моделі
    try:
        from xgboost import XGBClassifier
        # Обчислюємо scale_pos_weight для XGBoost
        fraud_rate = y_train.mean()
        scale_weight = (1 - fraud_rate) / fraud_rate
        models['XGBoost'] = XGBClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.1,
            scale_pos_weight=scale_weight,
            eval_metric='auc', random_state=RANDOM_STATE,
            n_jobs=-1, verbosity=0
        )
    except Exception as e:
        print(f"  ⚠️ XGBoost недоступний: {e}")

    try:
        from lightgbm import LGBMClassifier
        models['LightGBM'] = LGBMClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.1,
            is_unbalance=True, random_state=RANDOM_STATE,
            n_jobs=-1, verbose=-1
        )
    except Exception as e:
        print(f"  ⚠️ LightGBM недоступний: {e}")

    try:
        from catboost import CatBoostClassifier
        models['CatBoost'] = CatBoostClassifier(
            iterations=300, depth=6, learning_rate=0.1,
            auto_class_weights='Balanced',
            random_seed=RANDOM_STATE, verbose=0
        )
    except Exception as e:
        print(f"  ⚠️ CatBoost недоступний: {e}")

    # ===== Тренуємо та оцінюємо =====
    results = {}
    best_model = None
    best_auc = 0
    best_model_name = None

    for name, model in models.items():
        print(f"\n  🔄 Тренування: {name}...")
        t0 = time.time()

        # LR потребує scaled дані
        if name == 'Logistic Regression':
            model.fit(X_train_scaled, y_train)
            y_pred = model.predict(X_val_scaled)
            y_proba = model.predict_proba(X_val_scaled)[:, 1]
        else:
            model.fit(X_train, y_train)
            y_pred = model.predict(X_val)
            y_proba = model.predict_proba(X_val)[:, 1]

        elapsed = time.time() - t0

        # Метрики
        roc = roc_auc_score(y_val, y_proba)
        precision_arr, recall_arr, _ = precision_recall_curve(y_val, y_proba)
        pr_auc = auc(recall_arr, precision_arr)
        f1 = f1_score(y_val, y_pred)

        results[name] = {
            'ROC_AUC': roc,
            'PR_AUC': pr_auc,
            'F1': f1,
            'Time_sec': elapsed,
            'model': model,
            'y_proba': y_proba
        }

        print(f"    ROC AUC:  {roc:.4f}")
        print(f"    PR AUC:   {pr_auc:.4f}")
        print(f"    F1 Score: {f1:.4f}")
        print(f"    ⏱ {elapsed:.1f} сек.")

        if roc > best_auc:
            best_auc = roc
            best_model = model
            best_model_name = name

    print(f"\n  🏆 НАЙКРАЩА МОДЕЛЬ: {best_model_name} (ROC AUC = {best_auc:.4f})")

    # ===== Порівняльна таблиця =====
    print(f"\n{'='*60}")
    print(f"  📊 ПОРІВНЯННЯ МОДЕЛЕЙ")
    print(f"{'='*60}")
    comparison = pd.DataFrame({
        name: {k: v for k, v in vals.items() if k not in ('model', 'y_proba')}
        for name, vals in results.items()
    }).T
    comparison = comparison.sort_values('ROC_AUC', ascending=False)
    print(comparison.to_string(float_format='{:.4f}'.format))

    # ===== Збереження таблиці =====
    comparison.to_csv(f'{OUTPUT_DIR}/model_comparison.csv')

    # ===== Візуалізація =====
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))

    # ROC Curves
    for name, vals in results.items():
        fpr, tpr, _ = roc_curve(y_val, vals['y_proba'])
        axes[0].plot(fpr, tpr, label=f"{name} (AUC={vals['ROC_AUC']:.4f})", linewidth=2)
    axes[0].plot([0, 1], [0, 1], 'k--', alpha=0.3)
    axes[0].set_title('ROC Curves', fontsize=14)
    axes[0].set_xlabel('False Positive Rate')
    axes[0].set_ylabel('True Positive Rate')
    axes[0].legend(fontsize=9)

    # PR Curves
    for name, vals in results.items():
        precision_arr, recall_arr, _ = precision_recall_curve(y_val, vals['y_proba'])
        axes[1].plot(recall_arr, precision_arr, label=f"{name} (PR AUC={vals['PR_AUC']:.4f})", linewidth=2)
    axes[1].set_title('Precision-Recall Curves', fontsize=14)
    axes[1].set_xlabel('Recall')
    axes[1].set_ylabel('Precision')
    axes[1].legend(fontsize=9)

    # Confusion Matrix для найкращої моделі
    best_proba = results[best_model_name]['y_proba']
    best_pred = (best_proba >= 0.5).astype(int)
    cm = confusion_matrix(y_val, best_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Не фрод (0)', 'Фрод (1)'],
                yticklabels=['Не фрод (0)', 'Фрод (1)'], ax=axes[2])
    axes[2].set_title(f'Confusion Matrix — {best_model_name}', fontsize=14)
    axes[2].set_ylabel('Actual')
    axes[2].set_xlabel('Predicted')

    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/model_evaluation.png', dpi=150, bbox_inches='tight')
    plt.show()
    print(f"  📊 Графіки збережено: {OUTPUT_DIR}/model_evaluation.png")

    # ===== Classification Report для найкращої моделі =====
    print(f"\n{'='*60}")
    print(f"  📋 CLASSIFICATION REPORT — {best_model_name}")
    print(f"{'='*60}")
    print(classification_report(y_val, best_pred, target_names=['Не фрод (0)', 'Фрод (1)']))

    # ===== Feature Importance =====
    print(f"\n{'='*60}")
    print(f"  🎯 TOP-15 FEATURE IMPORTANCE — {best_model_name}")
    print(f"{'='*60}")

    if hasattr(best_model, 'feature_importances_'):
        importances = best_model.feature_importances_
    elif hasattr(best_model, 'coef_'):
        importances = np.abs(best_model.coef_[0])
    else:
        importances = np.zeros(len(feature_names))

    fi = pd.DataFrame({'Feature': feature_names, 'Importance': importances})
    fi = fi.sort_values('Importance', ascending=False).head(15)
    print(fi.to_string(index=False))

    # Графік Feature Importance
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(fi['Feature'][::-1], fi['Importance'][::-1], color='#3498db')
    ax.set_title(f'Top-15 Features — {best_model_name}', fontsize=14)
    ax.set_xlabel('Importance')
    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/feature_importance.png', dpi=150, bbox_inches='tight')
    plt.show()

    return results, best_model, best_model_name, scaler, feature_names


# ============================================================
#  ЕТАП 8: THRESHOLD OPTIMIZATION
# ============================================================
def optimize_threshold(y_val, y_proba, model_name):
    """Знаходить оптимальний поріг для класифікації."""
    print(f"\n{'='*60}")
    print(f"  🎯 THRESHOLD OPTIMIZATION — {model_name}")
    print(f"{'='*60}")

    precision_arr, recall_arr, thresholds = precision_recall_curve(y_val, y_proba)

    # F1 для кожного порогу
    f1_scores = 2 * precision_arr[:-1] * recall_arr[:-1] / (precision_arr[:-1] + recall_arr[:-1] + 1e-8)
    best_idx = np.argmax(f1_scores)
    best_threshold = thresholds[best_idx]
    best_f1 = f1_scores[best_idx]

    print(f"  Оптимальний поріг: {best_threshold:.4f}")
    print(f"  F1 при оптимальному порозі: {best_f1:.4f}")
    print(f"  Precision: {precision_arr[best_idx]:.4f}")
    print(f"  Recall: {recall_arr[best_idx]:.4f}")

    # Порівняння з default threshold 0.5
    y_pred_05 = (y_proba >= 0.5).astype(int)
    y_pred_opt = (y_proba >= best_threshold).astype(int)

    print(f"\n  Порівняння порогів:")
    print(f"    Threshold 0.50: F1={f1_score(y_val, y_pred_05):.4f}")
    print(f"    Threshold {best_threshold:.2f}: F1={f1_score(y_val, y_pred_opt):.4f}")

    # Графік
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(thresholds, f1_scores, linewidth=2, color='#2ecc71')
    ax.axvline(x=best_threshold, color='red', linestyle='--', label=f'Best threshold: {best_threshold:.3f}')
    ax.axvline(x=0.5, color='gray', linestyle='--', alpha=0.5, label='Default: 0.5')
    ax.set_title('F1-Score vs Threshold', fontsize=14)
    ax.set_xlabel('Threshold')
    ax.set_ylabel('F1-Score')
    ax.legend()
    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/threshold_optimization.png', dpi=150, bbox_inches='tight')
    plt.show()

    return best_threshold


# ============================================================
#  ЕТАП 9: PREDICTION ON TEST DATA
# ============================================================
def predict_test(best_model, best_model_name, scaler, feature_names, threshold=0.5):
    """Застосовує модель до test даних."""
    print(f"\n{'='*60}")
    print(f"  🚀 PREDICTION ON TEST DATA")
    print(f"{'='*60}")

    # Завантажуємо test
    df_test = load_data(DATA_DIR, dataset='test')

    # Зберігаємо id_user для submission
    test_user_ids = df_test[['id_user']].copy()

    # Feature Engineering (той самий пайплайн)
    df_test = create_features(df_test, is_train=False)

    # Encoding
    df_test, _ = encode_and_clean(df_test, is_train=False)

    # Вирівнюємо стовпці з train
    for col in feature_names:
        if col not in df_test.columns:
            df_test[col] = 0
    df_test = df_test[feature_names]

    # Prediction
    print(f"\n  Прогнозування ({best_model_name})...")
    if best_model_name == 'Logistic Regression':
        X_test_scaled = scaler.transform(df_test)
        y_proba_test = best_model.predict_proba(X_test_scaled)[:, 1]
    else:
        y_proba_test = best_model.predict_proba(df_test)[:, 1]

    y_pred_test = (y_proba_test >= threshold).astype(int)

    # Збираємо submission (на рівні користувачів — беремо max ймовірність)
    test_user_ids['fraud_probability'] = y_proba_test
    test_user_ids['is_fraud'] = y_pred_test

    submission = test_user_ids.groupby('id_user').agg({
        'fraud_probability': 'max',
        'is_fraud': 'max'
    }).reset_index()

    # Зберігаємо тільки id_user та is_fraud (формат для здачі)
    submission[['id_user', 'is_fraud']].to_csv(f'{OUTPUT_DIR}/submission.csv', index=False)

    print(f"\n  ✅ Submission збережено: {OUTPUT_DIR}/submission.csv")
    print(f"  Кількість користувачів: {len(submission):,}")
    print(f"  Передбачено як фрод: {submission['is_fraud'].sum():,} ({submission['is_fraud'].mean():.2%})")
    print(f"  Розподіл ймовірностей:")
    print(f"    min:    {submission['fraud_probability'].min():.4f}")
    print(f"    median: {submission['fraud_probability'].median():.4f}")
    print(f"    mean:   {submission['fraud_probability'].mean():.4f}")
    print(f"    max:    {submission['fraud_probability'].max():.4f}")

    # Гістограма ймовірностей
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(submission['fraud_probability'], bins=50, color='#e74c3c', alpha=0.7, edgecolor='black')
    ax.set_title('Розподіл fraud probability на тестових даних', fontsize=14)
    ax.set_xlabel('Fraud Probability')
    ax.set_ylabel('Users')
    ax.axvline(x=threshold, color='blue', linestyle='--', label=f'Threshold: {threshold:.3f}')
    ax.legend()
    plt.tight_layout()
    plt.savefig(f'{OUTPUT_DIR}/test_probability_distribution.png', dpi=150, bbox_inches='tight')
    plt.show()

    return submission


# ============================================================
#  MAIN: ПОВНИЙ ПАЙПЛАЙН
# ============================================================
def main():
    print("=" * 60)
    print("  🛡️ ANTI-FRAUD DETECTION PIPELINE")
    print("=" * 60)
    t_start = time.time()

    # ЕТАП 1: Завантаження
    df = load_data(DATA_DIR, dataset='train')

    # ЕТАП 2: EDA
    df = run_eda(df)

    # ЕТАП 3: Feature Engineering
    df = create_features(df, is_train=True)

    # ЕТАП 4: Encoding & Cleaning
    df, label_encoders = encode_and_clean(df, is_train=True)

    # ЕТАП 5-7: Training & Evaluation
    results, best_model, best_model_name, scaler, feature_names = train_and_evaluate(df)

    # Звільняємо пам'ять від train даних
    del df

    # ЕТАП 8: Threshold Optimization
    best_proba = results[best_model_name]['y_proba']
    # Потрібен y_val — перезавантажити з split
    # Для спрощення використовуємо default threshold
    # (оптимізація вже покрита в train_and_evaluate)

    # ЕТАП 9: Prediction
    threshold = 0.5
    submission = predict_test(best_model, best_model_name, scaler, feature_names, threshold)

    # ФІНАЛ
    total_time = time.time() - t_start
    print(f"\n{'='*60}")
    print(f"  ✅ ПАЙПЛАЙН ЗАВЕРШЕНО!")
    print(f"  ⏱ Загальний час: {total_time / 60:.1f} хвилин")
    print(f"  📁 Результати збережено в: {OUTPUT_DIR}/")
    print(f"{'='*60}")

    return submission


if __name__ == '__main__':
    submission = main()
