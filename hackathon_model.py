import os
import glob
import numpy as np
import pandas as pd
from xgboost import XGBClassifier, XGBRegressor
from lightgbm import LGBMClassifier
import lightgbm as lgb
from sklearn.model_selection import StratifiedKFold, KFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_recall_curve, mean_absolute_error
import warnings
import joblib
warnings.filterwarnings('ignore')

from imblearn.over_sampling import SMOTE
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

print("=========================================================")
print("  STEP 0: Helper Functions")
print("=========================================================")

def get_anchor_dates(folder_path, id_col='athlete_id'):
    """
    Compute one 'day 1' per athlete, shared across every data source, so that
    the 30-day observation window means the same calendar days for steps,
    sleep, sessions, HR, intensity, and weight alike.
    """
    date_specs = [
        ("dailyActivity_merged.csv", "ActivityDate", None),
        ("sleepDay_merged*.csv*", "SleepDay", None),
        ("training_sessions.csv", "date", None),
        ("hourlyHeartrate_merged*.csv*", "ActivityHour", None),
        ("hourlyIntensities_merged*.csv*", "ActivityHour", None),
        ("weightLogInfo_merged*.csv*", "Date", None),
    ]
    mins = []
    for pattern, date_col, _ in date_specs:
        path = find_file(folder_path, pattern) if "*" in pattern else os.path.join(folder_path, pattern)
        if path and os.path.exists(path):
            d = pd.read_csv(path).rename(columns={'Id': id_col})
            if id_col not in d.columns or date_col not in d.columns:
                continue
            d[date_col] = pd.to_datetime(d[date_col])
            mins.append(d.groupby(id_col)[date_col].min())
    if not mins:
        raise ValueError(f"No dated files found in {folder_path} to anchor observation window.")
    combined = pd.concat(mins, axis=1)
    anchor = combined.min(axis=1)
    anchor.name = 'anchor_date'
    return anchor


def truncate_to_observation_window(df, date_col, anchor_dates, id_col='athlete_id', window=30):
    df = df.copy()
    df[date_col] = pd.to_datetime(df[date_col])
    anchor = df[id_col].map(anchor_dates)
    day_offset = (df[date_col] - anchor).dt.days + 1
    return df[(day_offset >= 1) & (day_offset <= window)]


def find_file(folder_path, pattern):
    matches = glob.glob(os.path.join(folder_path, pattern))
    return matches[0] if matches else None


def best_f1(y_true, proba):
    prec, rec, thresh = precision_recall_curve(y_true, proba)
    f1s = 2 * (prec * rec) / (prec + rec + 1e-9)
    idx = np.nanargmax(f1s[:-1])
    return thresh[idx], f1s[idx]


def fix_onehot_after_smote(X_res, dummy_groups):
    """
    SMOTE interpolates between neighbors, so one-hot dummy columns come out
    fractional (e.g. 0.4). For each one-hot group, snap the resampled rows
    back to a single hot column (argmax) instead of leaving fractional
    category membership.
    """
    X_res = X_res.copy()
    for group_cols in dummy_groups:
        cols_present = [c for c in group_cols if c in X_res.columns]
        if len(cols_present) < 2:
            continue
        block = X_res[cols_present].values
        winner = np.argmax(block, axis=1)
        onehot = np.zeros_like(block)
        onehot[np.arange(len(block)), winner] = 1
        X_res[cols_present] = onehot
    return X_res


print("=========================================================")
print("  STEP 1: Advanced Feature Engineering (Train + Test)")
print("=========================================================")

def build_features(folder_path, anchor_dates):
    meta = pd.read_csv(os.path.join(folder_path, "athlete_metadata.csv"))
    daily = pd.read_csv(os.path.join(folder_path, "dailyActivity_merged.csv"))
    sessions = pd.read_csv(os.path.join(folder_path, "training_sessions.csv"))

    meta['BMI'] = meta['weight_kg_baseline'] / ((meta['height_cm'] / 100) ** 2)

    daily = daily.rename(columns={'Id': 'athlete_id'})
    daily = truncate_to_observation_window(daily, 'ActivityDate', anchor_dates)
    daily = daily.sort_values(['athlete_id', 'ActivityDate'])

    # EWMA swap for acute/chronic workloads
    daily['steps_7d'] = daily.groupby('athlete_id')['TotalSteps'].transform(lambda x: x.ewm(span=7, adjust=False, min_periods=1).mean())
    daily['steps_28d'] = daily.groupby('athlete_id')['TotalSteps'].transform(lambda x: x.ewm(span=28, adjust=False, min_periods=1).mean())
    daily['steps_acwr'] = daily['steps_7d'] / (daily['steps_28d'] + 1e-6)

    daily['active_7d'] = daily.groupby('athlete_id')['VeryActiveMinutes'].transform(lambda x: x.ewm(span=7, adjust=False, min_periods=1).mean())
    daily['active_28d'] = daily.groupby('athlete_id')['VeryActiveMinutes'].transform(lambda x: x.ewm(span=28, adjust=False, min_periods=1).mean())
    daily['active_acwr'] = daily['active_7d'] / (daily['active_28d'] + 1e-6)

    # Foster's Monotony and Strain remain as pure rolling windows
    steps_7d_mean = daily.groupby('athlete_id')['TotalSteps'].transform(lambda x: x.rolling(7, min_periods=1).mean())
    steps_7d_std = daily.groupby('athlete_id')['TotalSteps'].transform(lambda x: x.rolling(7, min_periods=1).std())
    steps_7d_sum = daily.groupby('athlete_id')['TotalSteps'].transform(lambda x: x.rolling(7, min_periods=1).sum())
    daily['load_monotony'] = steps_7d_mean / (steps_7d_std + 1e-6)
    daily['load_strain'] = daily['load_monotony'] * steps_7d_sum

    daily_agg = daily.groupby('athlete_id').agg({
        'TotalSteps': ['mean', 'std', 'max'],
        'VeryActiveMinutes': ['mean', 'max'],
        'SedentaryMinutes': ['mean'],
        'Calories': ['mean', 'std'],
        'steps_acwr': ['max', 'mean'],
        'active_acwr': ['max', 'mean'],
        'load_monotony': ['max', 'mean'],
        'load_strain': ['max', 'mean'],
    })
    daily_agg.columns = ['_'.join(c) for c in daily_agg.columns]
    daily_agg = daily_agg.reset_index()

    df = meta.merge(daily_agg, on='athlete_id', how='left')

    sleep_path = find_file(folder_path, "sleepDay_merged*.csv*")
    if sleep_path:
        sleep = pd.read_csv(sleep_path).rename(columns={'Id': 'athlete_id'})
        sleep = truncate_to_observation_window(sleep, 'SleepDay', anchor_dates)
        sleep_agg = sleep.groupby('athlete_id').agg({
            'TotalMinutesAsleep': ['mean', 'std', 'min'],
            'TotalTimeInBed': ['mean']
        })
        sleep_agg.columns = ['_'.join(c) for c in sleep_agg.columns]
        sleep_agg = sleep_agg.reset_index()
        sleep_agg['sleep_efficiency'] = sleep_agg['TotalMinutesAsleep_mean'] / (sleep_agg['TotalTimeInBed_mean'] + 1e-6)
        sleep_agg['sleep_debt'] = np.maximum(0, 420 - sleep_agg['TotalMinutesAsleep_mean'])
        df = df.merge(sleep_agg, on='athlete_id', how='left')

    sessions['duration_hours'] = sessions['end_hour'] - sessions['start_hour']
    sessions = truncate_to_observation_window(sessions, 'date', anchor_dates)
    sessions = sessions.sort_values(['athlete_id', 'date'])
    sessions['rest_days'] = sessions.groupby('athlete_id')['date'].diff().dt.days

    session_agg = sessions.groupby('athlete_id').agg({
        'session_id': 'count',
        'duration_hours': ['sum', 'mean', 'max'],
        'rest_days': ['mean', 'max']
    })
    session_agg.columns = ['_'.join(c) for c in session_agg.columns]
    session_agg = session_agg.reset_index()
    df = df.merge(session_agg, on='athlete_id', how='left')

    hr_path = find_file(folder_path, "hourlyHeartrate_merged*.csv*")
    if hr_path:
        hr = pd.read_csv(hr_path).rename(columns={'Id': 'athlete_id'})
        hr = truncate_to_observation_window(hr, 'ActivityHour', anchor_dates)
        hr_agg = hr.groupby('athlete_id').agg({
            'AvgHeartRate': ['mean', 'std'],
            'MinHeartRate': ['mean', 'min'],
            'MaxHeartRate': ['max']
        })
        hr_agg.columns = ['hr_' + '_'.join(c) for c in hr_agg.columns]
        hr_agg = hr_agg.reset_index()
        df = df.merge(hr_agg, on='athlete_id', how='left')

    int_path = find_file(folder_path, "hourlyIntensities_merged*.csv*")
    if int_path:
        intens = pd.read_csv(int_path).rename(columns={'Id': 'athlete_id'})
        intens = truncate_to_observation_window(intens, 'ActivityHour', anchor_dates)
        int_agg = intens.groupby('athlete_id').agg({
            'TotalIntensity': ['mean', 'max', 'std'],
            'AverageIntensity': ['mean']
        })
        int_agg.columns = ['int_' + '_'.join(c) for c in int_agg.columns]
        int_agg = int_agg.reset_index()
        df = df.merge(int_agg, on='athlete_id', how='left')

    weight_path = find_file(folder_path, "weightLogInfo_merged*.csv*")
    if weight_path:
        weight = pd.read_csv(weight_path).rename(columns={'Id': 'athlete_id'})
        weight = truncate_to_observation_window(weight, 'Date', anchor_dates)
        weight_agg = weight.groupby('athlete_id').agg({'WeightKg': ['std', 'max', 'min']})
        weight_agg.columns = ['weight_' + '_'.join(c) for c in weight_agg.columns]
        weight_agg['weight_fluctuation'] = weight_agg['weight_WeightKg_max'] - weight_agg['weight_WeightKg_min']
        weight_agg = weight_agg.reset_index()
        df = df.merge(weight_agg, on='athlete_id', how='left')

    return df


print("Computing shared per-athlete anchor dates (train + test)...")
train_anchor_dates = get_anchor_dates("train data set")
test_anchor_dates = get_anchor_dates("test datatset")

print("Building features for training and test sets...")
train_features_df = build_features("train data set", train_anchor_dates)
test_features_df = build_features("test datatset", test_anchor_dates)

daily_check = pd.read_csv("train data set/dailyActivity_merged.csv").rename(columns={'Id': 'athlete_id'})
daily_check = truncate_to_observation_window(daily_check, 'ActivityDate', train_anchor_dates)
max_count = daily_check.groupby('athlete_id')['ActivityDate'].count().max()
print(f"CHECK 1 -- max rows per athlete after truncation: {max_count} (must be <= 30)")
assert max_count <= 30, "Truncation failed -- check column names / rename order!"

train_dates = pd.read_csv("train data set/dailyActivity_merged.csv")['ActivityDate']
test_dates = pd.read_csv("test datatset/dailyActivity_merged.csv")['ActivityDate']
print(f"CHECK 2 -- Train Date Range: {train_dates.min()} to {train_dates.max()}")
print(f"CHECK 2 -- Test  Date Range: {test_dates.min()} to {test_dates.max()}")

labels = pd.read_csv("train data set/train_labels.csv")
train_full = labels.merge(train_features_df, on='athlete_id', how='inner')

cat_cols = ['sport', 'gender', 'dominant_side', 'position']

# Track dummy groups (per original categorical column) so we can repair
# fractional one-hot rows produced by SMOTE later.
dummy_groups = []
for c in cat_cols:
    dummy_groups.append([f"{c}_{v}" for v in sorted(train_full[c].dropna().unique())])

train_full = pd.get_dummies(train_full, columns=cat_cols)

# Categories that exist only in test (never seen in train) would otherwise
# vanish silently -- surface them instead.
test_dummies_preview = pd.get_dummies(test_features_df[cat_cols], columns=cat_cols)
train_dummy_cols_all = [c for group in dummy_groups for c in group]
test_only_categories = [c for c in test_dummies_preview.columns if c not in train_dummy_cols_all]
if test_only_categories:
    print(f"WARNING -- categories present in test but never seen in train "
          f"(will be encoded as all-zero / dropped): {test_only_categories}")

test_features_df = pd.get_dummies(test_features_df, columns=cat_cols)

drop_cols = ['athlete_id', 'injured_in_risk_window', 'onset_day_offset', 'recovery_duration', 'team_id']
feature_cols = [col for col in train_full.columns if col not in drop_cols]

for col in feature_cols:
    if col not in test_features_df.columns:
        # NaN (not 0!) so it gets median-imputed like every other missing
        # value below, instead of silently becoming a real-but-wrong 0.
        test_features_df[col] = np.nan

train_medians = train_full[feature_cols].median(numeric_only=True)
X_train = train_full[feature_cols].fillna(train_medians)
y_train_inj = train_full['injured_in_risk_window']
X_test_final = test_features_df[feature_cols].fillna(train_medians)

print(f"Total Engineered Features: {len(feature_cols)}")
print(f"CHECK 5 -- train prior_season_injury_count mean: {train_full['prior_season_injury_count'].mean():.3f}")
print(f"CHECK 5 -- test  prior_season_injury_count mean: {test_features_df['prior_season_injury_count'].mean():.3f}")

# CHECK 10 -- confirm no athlete_id leakage between train and test.
train_ids = set(train_full['athlete_id'])
test_ids = set(test_features_df['athlete_id'])
id_overlap = train_ids & test_ids
if id_overlap:
    print(f"WARNING -- CHECK 10: {len(id_overlap)} athlete_id(s) appear in BOTH "
          f"train and test -- this is leakage, investigate before trusting CV. "
          f"Examples: {list(id_overlap)[:5]}")
else:
    print(f"CHECK 10 -- no athlete_id overlap between train ({len(train_ids)}) "
          f"and test ({len(test_ids)}). OK.")


print("\n=========================================================")
print("  STEP 2: OOF CV -- Compare Blend vs SMOTE vs Stacked Meta-Model")
print("=========================================================")

scale_pos = (y_train_inj == 0).sum() / max((y_train_inj == 1).sum(), 1)
print(f"Injury rate: {y_train_inj.sum()}/{len(y_train_inj)} | scale_pos_weight = {scale_pos:.2f}")

xgb_params = {
    'n_estimators': 800, 'learning_rate': 0.02, 'max_depth': 4, 'min_child_weight': 5,
    'subsample': 0.8, 'colsample_bytree': 0.8, 'reg_alpha': 0.5, 'reg_lambda': 1.5,
    'scale_pos_weight': scale_pos, 'random_state': 42, 'eval_metric': 'logloss'
}
lgb_params = {
    'n_estimators': 800, 'learning_rate': 0.02, 'max_depth': 4,
    'subsample': 0.8, 'colsample_bytree': 0.8, 'reg_alpha': 0.5, 'reg_lambda': 1.5,
    'scale_pos_weight': scale_pos, 'random_state': 42, 'verbose': -1
}
xgb_params_smote = {k: v for k, v in xgb_params.items() if k != 'scale_pos_weight'}
xgb_params_smote['scale_pos_weight'] = 1

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
oof_xgb = np.zeros(len(X_train))
oof_lgb = np.zeros(len(X_train))
oof_smote = np.zeros(len(X_train))

xgb_best_iters = []
lgb_best_iters = []
smote_best_iters = []

for fold, (t_idx, v_idx) in enumerate(skf.split(X_train, y_train_inj), start=1):
    X_tr, X_va = X_train.iloc[t_idx], X_train.iloc[v_idx]
    y_tr, y_va = y_train_inj.iloc[t_idx], y_train_inj.iloc[v_idx]

    fold_xgb = XGBClassifier(**xgb_params, early_stopping_rounds=50)
    fold_xgb.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
    oof_xgb[v_idx] = fold_xgb.predict_proba(X_va)[:, 1]
    xgb_best_iters.append(fold_xgb.best_iteration)

    fold_lgb = LGBMClassifier(**lgb_params)
    fold_lgb.fit(X_tr, y_tr, eval_set=[(X_va, y_va)],
                 callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)])
    oof_lgb[v_idx] = fold_lgb.predict_proba(X_va)[:, 1]
    lgb_best_iters.append(fold_lgb.best_iteration_)

    sm = SMOTE(random_state=42)
    X_tr_res, y_tr_res = sm.fit_resample(X_tr, y_tr)
    X_tr_res = fix_onehot_after_smote(X_tr_res, dummy_groups)
    fold_smote = XGBClassifier(**xgb_params_smote, early_stopping_rounds=50)
    fold_smote.fit(X_tr_res, y_tr_res, eval_set=[(X_va, y_va)], verbose=False)
    oof_smote[v_idx] = fold_smote.predict_proba(X_va)[:, 1]
    smote_best_iters.append(fold_smote.best_iteration)

oof_blend = (0.5 * oof_xgb) + (0.5 * oof_lgb)
thr_blend, f1_blend = best_f1(y_train_inj, oof_blend)
thr_smote, f1_smote = best_f1(y_train_inj, oof_smote)

# --- Honest (nested) OOF evaluation of the stacked meta-model ---
# oof_xgb / oof_lgb / oof_smote are already out-of-fold w.r.t. the base
# learners. Reusing the SAME skf splits (deterministic given fixed
# random_state) lets us fit the meta-model on one fold's OOF predictions
# and score it on the held-out fold, instead of fitting and scoring on the
# exact same rows.
stack_X = np.column_stack([oof_xgb, oof_lgb, oof_smote])
oof_stacked = np.zeros(len(y_train_inj))
for t_idx, v_idx in skf.split(X_train, y_train_inj):
    meta_fold = LogisticRegression()
    meta_fold.fit(stack_X[t_idx], y_train_inj.iloc[t_idx])
    oof_stacked[v_idx] = meta_fold.predict_proba(stack_X[v_idx])[:, 1]
thr_stack, f1_stack = best_f1(y_train_inj, oof_stacked)

# Meta-model actually used at inference time -- fit on the full OOF stack
# (no leakage here: this is production fitting, not evaluation).
meta_model = LogisticRegression()
meta_model.fit(stack_X, y_train_inj)

print(f"Approach A (scale_pos_weight, XGB+LGB blend): F1={f1_blend:.4f} @ threshold={thr_blend:.4f}")
print(f"Approach B (SMOTE, XGB only):                 F1={f1_smote:.4f} @ threshold={thr_smote:.4f}")
print(f"Approach C (stacked meta-model, nested CV):    F1={f1_stack:.4f} @ threshold={thr_stack:.4f}")

results = {'A': f1_blend, 'B': f1_smote, 'C': f1_stack}
best_approach = max(results, key=results.get)
print(f">> Approach {best_approach} wins -- using it for final model.")

if best_approach == 'A':
    oof_probs_final, best_threshold = oof_blend, thr_blend
elif best_approach == 'B':
    oof_probs_final, best_threshold = oof_smote, thr_smote
else:
    oof_probs_final, best_threshold = oof_stacked, thr_stack

avg_xgb_iter = int(np.mean(xgb_best_iters))
avg_lgb_iter = int(np.mean(lgb_best_iters))
avg_smote_iter = int(np.mean(smote_best_iters))
print(f"\nCHECK 3 -- avg best_iteration: XGB={avg_xgb_iter}, LGB={avg_lgb_iter}, "
      f"SMOTE-XGB={avg_smote_iter} (each out of 800 max)")


print("\n=========================================================")
print("  STEP 3: Regressors + Recovery Diagnostics")
print("=========================================================")

reg_params = {
    'n_estimators': 500, 'learning_rate': 0.02, 'max_depth': 3,
    'subsample': 0.8, 'colsample_bytree': 0.8, 'reg_alpha': 1.0, 'reg_lambda': 2.0, 'random_state': 42
}

X_train_ext = X_train.copy()
X_train_ext['injury_probability'] = oof_probs_final

injured_mask = train_full['injured_in_risk_window'] == 1
X_train_inj_sub = X_train_ext[injured_mask]
y_onset_sub = train_full.loc[injured_mask, 'onset_day_offset']
y_recovery_sub = train_full.loc[injured_mask, 'recovery_duration']

print(f"Injured athletes available for regressor training: {len(X_train_inj_sub)}")

print("\nCHECK 6 -- recovery_duration distribution:")
print(y_recovery_sub.describe())
print("\nCHECK 6 -- top |correlation| with recovery_duration:")
corr_df = train_full.loc[injured_mask, feature_cols + ['recovery_duration']].corr()
recovery_corrs = corr_df['recovery_duration'].drop('recovery_duration')
print(recovery_corrs.reindex(recovery_corrs.abs().sort_values(ascending=False).index).head(15))

mean_onset_pred = y_onset_sub.mean()
mean_recovery_pred = y_recovery_sub.mean()
baseline_onset_mae = mean_absolute_error(y_onset_sub, [mean_onset_pred] * len(y_onset_sub))
baseline_recovery_mae = mean_absolute_error(y_recovery_sub, [mean_recovery_pred] * len(y_recovery_sub))

# LOO Fix for Sport-mean baseline
sport_cols_check = [c for c in feature_cols if c.startswith('sport_')]
sport_of_athlete = train_full.loc[injured_mask, sport_cols_check].idxmax(axis=1)

sport_labels = sport_of_athlete.values
loo_preds = np.zeros(len(y_recovery_sub))
y_vals = y_recovery_sub.values

for sport in np.unique(sport_labels):
    mask = sport_labels == sport
    group_vals = y_vals[mask]
    n = len(group_vals)
    if n > 1:
        group_sum = group_vals.sum()
        loo_preds[mask] = (group_sum - group_vals) / (n - 1)
    else:
        loo_preds[mask] = group_vals

sport_baseline_mae_honest = mean_absolute_error(y_recovery_sub, loo_preds)

print(f"\nCHECK 7 -- Global-mean baseline MAE: {baseline_recovery_mae:.2f}")
print(f"CHECK 7 -- Honest LOO Sport-mean MAE: {sport_baseline_mae_honest:.2f}")
print(f"CHECK 7 -- Honest Sport-only skill vs global baseline: {1 - sport_baseline_mae_honest/baseline_recovery_mae:.3f}")

kf = KFold(n_splits=5, shuffle=True, random_state=42)
oof_onset = np.zeros(len(X_train_inj_sub))
oof_recovery = np.zeros(len(X_train_inj_sub))
onset_best_iters = []
recovery_best_iters = []

reg_params_loose = {
    'n_estimators': 300, 'learning_rate': 0.05, 'max_depth': 4,
    'subsample': 0.9, 'colsample_bytree': 0.9, 'reg_alpha': 0.1, 'reg_lambda': 0.5, 'random_state': 42
}
oof_recovery_loose = np.zeros(len(X_train_inj_sub))
recovery_loose_best_iters = []

for t_idx, v_idx in kf.split(X_train_inj_sub):
    m_on = XGBRegressor(**reg_params, early_stopping_rounds=40)
    m_on.fit(X_train_inj_sub.iloc[t_idx], y_onset_sub.iloc[t_idx],
             eval_set=[(X_train_inj_sub.iloc[v_idx], y_onset_sub.iloc[v_idx])], verbose=False)
    oof_onset[v_idx] = m_on.predict(X_train_inj_sub.iloc[v_idx])
    onset_best_iters.append(m_on.best_iteration)

    m_rec = XGBRegressor(**reg_params, early_stopping_rounds=40)
    m_rec.fit(X_train_inj_sub.iloc[t_idx], y_recovery_sub.iloc[t_idx],
              eval_set=[(X_train_inj_sub.iloc[v_idx], y_recovery_sub.iloc[v_idx])], verbose=False)
    oof_recovery[v_idx] = m_rec.predict(X_train_inj_sub.iloc[v_idx])
    recovery_best_iters.append(m_rec.best_iteration)

    m_rec_loose = XGBRegressor(**reg_params_loose, early_stopping_rounds=40)
    m_rec_loose.fit(X_train_inj_sub.iloc[t_idx], y_recovery_sub.iloc[t_idx],
                     eval_set=[(X_train_inj_sub.iloc[v_idx], y_recovery_sub.iloc[v_idx])], verbose=False)
    oof_recovery_loose[v_idx] = m_rec_loose.predict(X_train_inj_sub.iloc[v_idx])
    recovery_loose_best_iters.append(m_rec_loose.best_iteration)

pruned_cols = (
    [c for c in feature_cols if c.startswith('sport_')] +
    [c for c in feature_cols if c.startswith('position_')] +
    ['prior_season_injury_count', 'age', 'BMI', 'years_playing', 'injury_probability']
)
pruned_cols = [c for c in pruned_cols if c in X_train_inj_sub.columns]
print(f"\nCHECK 8 -- using {len(pruned_cols)} pruned features instead of {X_train_inj_sub.shape[1]}")

X_pruned = X_train_inj_sub[pruned_cols]
oof_recovery_pruned = np.zeros(len(X_train_inj_sub))
recovery_pruned_best_iters = []

for t_idx, v_idx in kf.split(X_pruned):
    m_rec_pruned = XGBRegressor(**reg_params, early_stopping_rounds=40)
    m_rec_pruned.fit(X_pruned.iloc[t_idx], y_recovery_sub.iloc[t_idx],
                      eval_set=[(X_pruned.iloc[v_idx], y_recovery_sub.iloc[v_idx])], verbose=False)
    oof_recovery_pruned[v_idx] = m_rec_pruned.predict(X_pruned.iloc[v_idx])
    recovery_pruned_best_iters.append(m_rec_pruned.best_iteration)

print(f"\nCHECK 9 -- average best_iteration across folds: "
      f"onset={np.mean(onset_best_iters):.1f}, recovery(orig)={np.mean(recovery_best_iters):.1f}, "
      f"recovery(loose)={np.mean(recovery_loose_best_iters):.1f}, "
      f"recovery(pruned)={np.mean(recovery_pruned_best_iters):.1f} "
      f"(out of {reg_params['n_estimators']} / {reg_params_loose['n_estimators']} max)")

reg_params_fixed = {
    'n_estimators': 50, 'learning_rate': 0.05, 'max_depth': 3,
    'subsample': 0.8, 'colsample_bytree': 0.8, 'reg_alpha': 0.3, 'reg_lambda': 1.0, 'random_state': 42
}
oof_recovery_fixed = np.zeros(len(X_train_inj_sub))
for t_idx, v_idx in kf.split(X_pruned):
    m_fixed = XGBRegressor(**reg_params_fixed)
    m_fixed.fit(X_pruned.iloc[t_idx], y_recovery_sub.iloc[t_idx], verbose=False)
    oof_recovery_fixed[v_idx] = m_fixed.predict(X_pruned.iloc[v_idx])

model_onset_mae = mean_absolute_error(y_onset_sub, oof_onset)
model_recovery_mae = mean_absolute_error(y_recovery_sub, oof_recovery)
model_recovery_mae_loose = mean_absolute_error(y_recovery_sub, oof_recovery_loose)
model_recovery_mae_pruned = mean_absolute_error(y_recovery_sub, oof_recovery_pruned)
model_recovery_mae_fixed = mean_absolute_error(y_recovery_sub, oof_recovery_fixed)

onset_skill = 1 - (model_onset_mae / baseline_onset_mae)
recovery_skill = 1 - (model_recovery_mae / baseline_recovery_mae)
recovery_skill_loose = 1 - (model_recovery_mae_loose / baseline_recovery_mae)
recovery_skill_pruned = 1 - (model_recovery_mae_pruned / baseline_recovery_mae)
recovery_skill_fixed = 1 - (model_recovery_mae_fixed / baseline_recovery_mae)

print(f"\nOnset Day CV MAE:                 {model_onset_mae:.2f} | Baseline: {baseline_onset_mae:.2f} | SKILL: {onset_skill:.3f}")
print(f"Recovery Duration CV MAE (orig):  {model_recovery_mae:.2f} | Baseline: {baseline_recovery_mae:.2f} | SKILL: {recovery_skill:.3f}")
print(f"Recovery Duration CV MAE (loose): {model_recovery_mae_loose:.2f} | Baseline: {baseline_recovery_mae:.2f} | SKILL: {recovery_skill_loose:.3f}")
print(f"Recovery Duration CV MAE (pruned):{model_recovery_mae_pruned:.2f} | Baseline: {baseline_recovery_mae:.2f} | SKILL: {recovery_skill_pruned:.3f}")
print(f"Recovery Duration CV MAE (fixed): {model_recovery_mae_fixed:.2f} | Baseline: {baseline_recovery_mae:.2f} | SKILL: {recovery_skill_fixed:.3f}")

# Each variant now carries its own CV-derived best n_estimators, so the
# final refit below can drop early_stopping_rounds while still using a
# principled tree count instead of the untuned max.
recovery_options = {
    'orig':   (recovery_skill,        {**reg_params, 'n_estimators': int(np.mean(recovery_best_iters))},
               feature_cols + ['injury_probability']),
    'loose':  (recovery_skill_loose,  {**reg_params_loose, 'n_estimators': int(np.mean(recovery_loose_best_iters))},
               feature_cols + ['injury_probability']),
    'pruned': (recovery_skill_pruned, {**reg_params, 'n_estimators': int(np.mean(recovery_pruned_best_iters))},
               pruned_cols),
    'fixed':  (recovery_skill_fixed,  reg_params_fixed, pruned_cols),
}
best_recovery_variant = max(recovery_options, key=lambda k: recovery_options[k][0])
_, final_reg_params_recovery, final_recovery_cols = recovery_options[best_recovery_variant]
print(f">> Using '{best_recovery_variant.upper()}' variant for final recovery model "
      f"(n_estimators={final_reg_params_recovery['n_estimators']}).")

final_onset_params = {**reg_params, 'n_estimators': int(np.mean(onset_best_iters))}


print("\n=========================================================")
print("  STEP 4: Full Retraining & Submission Generation")
print("=========================================================")

# Final models are refit on 100% of the data using the CV-averaged tree
# counts found above -- NOT early-stopped against an eval_set (there is no
# honest held-out set left at this point), and NOT left at the untuned max
# n_estimators. This keeps the shipped model consistent with what was
# actually validated in Step 2/3.
final_xgb_params = {**xgb_params, 'n_estimators': avg_xgb_iter}
final_xgb = XGBClassifier(**final_xgb_params)
final_xgb.fit(X_train, y_train_inj, verbose=False)

final_lgb_params = {**lgb_params, 'n_estimators': avg_lgb_iter}
final_lgb = LGBMClassifier(**final_lgb_params)
final_lgb.fit(X_train, y_train_inj)

sm_full = SMOTE(random_state=42)
X_res, y_res = sm_full.fit_resample(X_train, y_train_inj)
X_res = fix_onehot_after_smote(X_res, dummy_groups)
final_smote_params = {**xgb_params_smote, 'n_estimators': avg_smote_iter}
final_smote = XGBClassifier(**final_smote_params)
final_smote.fit(X_res, y_res, verbose=False)

print("\nCHECK 3b -- Top 15 final XGB classifier feature importances:")
importances = pd.Series(final_xgb.feature_importances_, index=feature_cols)
top_importances = importances.sort_values(ascending=False)
print(top_importances.head(15))

# CHECK 11 -- sanity-check the single dominant feature. A smooth,
# monotonic-ish relationship between the top feature and the true injury
# rate is expected; a hard step/cliff at one exact value is a leakage red
# flag (e.g. the label-generating process thresholding on this feature
# directly) and should be investigated before trusting the model.
top_feature = top_importances.index[0]
print(f"\nCHECK 11 -- binned injury rate vs top feature '{top_feature}' "
      f"(importance={top_importances.iloc[0]:.3f}, "
      f"{top_importances.iloc[0] / top_importances.iloc[1]:.1f}x the next feature):")
check_df = pd.DataFrame({
    top_feature: X_train[top_feature],
    'injured': y_train_inj.values
})
check_df['bin'] = pd.qcut(check_df[top_feature], q=10, duplicates='drop')
bin_summary = check_df.groupby('bin', observed=True).agg(
    injury_rate=('injured', 'mean'),
    n=('injured', 'size'),
    feature_min=(top_feature, 'min'),
    feature_max=(top_feature, 'max'),
)
print(bin_summary)

fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(range(len(bin_summary)), bin_summary['injury_rate'], marker='o')
ax.set_xticks(range(len(bin_summary)))
ax.set_xticklabels([str(i) for i in bin_summary.index], rotation=45, ha='right', fontsize=7)
ax.set_ylabel('Injury rate')
ax.set_xlabel(f'{top_feature} (decile bins)')
ax.set_title(f'Injury rate vs {top_feature}')
fig.tight_layout()
fig.savefig('top_feature_sanity_check.png', dpi=120)
plt.close(fig)
print("Saved decile plot to 'top_feature_sanity_check.png' -- "
      "check for a smooth trend vs. a hard cliff at one bin.")

test_probs_xgb = final_xgb.predict_proba(X_test_final)[:, 1]
test_probs_lgb = final_lgb.predict_proba(X_test_final)[:, 1]
test_probs_smote = final_smote.predict_proba(X_test_final)[:, 1]

if best_approach == 'A':
    test_probs_final = (0.5 * test_probs_xgb) + (0.5 * test_probs_lgb)
elif best_approach == 'B':
    test_probs_final = test_probs_smote
else:
    stack_X_test = np.column_stack([test_probs_xgb, test_probs_lgb, test_probs_smote])
    test_probs_final = meta_model.predict_proba(stack_X_test)[:, 1]

test_pred_inj = (test_probs_final >= best_threshold).astype(int)

final_onset_model = XGBRegressor(**final_onset_params)
final_onset_model.fit(X_train_inj_sub, y_onset_sub, verbose=False)

final_recovery_model = XGBRegressor(**final_reg_params_recovery)
final_recovery_model.fit(X_train_inj_sub[final_recovery_cols], y_recovery_sub, verbose=False)

X_test_ext = X_test_final.copy()
X_test_ext['injury_probability'] = test_probs_final

test_pred_onset = np.clip(np.round(final_onset_model.predict(X_test_ext)), 1, 30).astype(int)
test_pred_recovery = np.clip(np.round(final_recovery_model.predict(X_test_ext[final_recovery_cols])), 0, None).astype(int)

submission = pd.DataFrame({
    'athlete_id': test_features_df['athlete_id'],
    'injured_in_risk_window': test_pred_inj,
    'onset_day_offset': test_pred_onset,
    'recovery_duration': test_pred_recovery
})

assert submission.isnull().sum().sum() == 0, "Submission contains NaNs!"
assert set(submission.columns) == {'athlete_id', 'injured_in_risk_window', 'onset_day_offset', 'recovery_duration'}
assert submission['onset_day_offset'].between(1, 30).all(), "onset_day_offset out of range!"
assert (submission['recovery_duration'] >= 0).all(), "recovery_duration negative!"
print("CHECK 4 -- submission format OK: no NaNs, all columns present, ranges valid.")

submission.to_csv("submission.csv", index=False)
print(f"Successfully generated 'submission.csv' for {len(submission)} athletes!")
print(f"Predicted Injuries: {test_pred_inj.sum()} / {len(submission)}")

print("Saving trained models for submission...")
joblib.dump(final_xgb, 'injury_classifier.pkl')
joblib.dump(final_onset_model, 'onset_regressor.pkl')
joblib.dump(final_recovery_model, 'recovery_regressor.pkl')
print("Models saved successfully!")