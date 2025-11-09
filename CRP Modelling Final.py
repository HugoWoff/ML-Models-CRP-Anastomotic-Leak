#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Combined CRP modelling + DeLong comparison with 95% bootstrap CIs.

Inputs:
  - CRP_Mark_2.xlsx  (in the same directory as this script)

Outputs:
  - univariate_logistic_cv_results.xlsx
  - multivariate_cv_results.xlsx
  - delong_pairwise_results.xlsx
  - roc_absolute_crp_vs_xgb.png
  - prints library versions for Methods section
"""

import os
import sys
import math
import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import roc_auc_score, roc_curve, confusion_matrix

import statsmodels.api as sm
import matplotlib.pyplot as plt
from scipy.stats import norm

# -----------------------------
# Paths & data loading
# -----------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
EXCEL_PATH = os.path.join(SCRIPT_DIR, "CRP_Mark_2.xlsx")

df = pd.read_excel(EXCEL_PATH)
y = df['Anastomotic leak (Y/N)']

# -----------------------------
# Configuration (kept as in your code)
# -----------------------------
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

feature_sets = {
    'Raw_CRP': ['Day 1', 'Day 2', 'Day 3'],
    'Pct_change': ['Day 1→Day 2 %', 'Day 2→Day 3 %', 'Day1→Day 3 %'],
    'Net_diff': ['Day 1→Day 2 Diff', 'Day 2→Day 3 Diff', 'Day 1→Day 3 Diff'],
    'Raw_plus_pct': ['Day 1', 'Day 2', 'Day 3',
                     'Day 1→Day 2 %', 'Day 2→Day 3 %', 'Day1→Day 3 %'],
    'Raw_plus_net': ['Day 1', 'Day 2', 'Day 3',
                     'Day 1→Day 2 Diff', 'Day 2→Day 3 Diff', 'Day 1→Day 3 Diff']
}

models = {
    'Lasso_Logistic': LogisticRegressionCV(
        Cs=10, penalty='l1', solver='liblinear',
        cv=5, scoring='roc_auc', max_iter=1000, random_state=42
    ),
    'Random_Forest': RandomForestClassifier(n_estimators=100, random_state=42),
    'XGBoost': XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)
}

# -----------------------------
# Utility functions
# -----------------------------
def youden_threshold(y_true, y_proba):
    fpr, tpr, thr = roc_curve(y_true, y_proba)
    j = tpr - fpr
    ix = int(np.argmax(j))
    return thr[ix], tpr[ix], 1 - fpr[ix]  # threshold, sensitivity, specificity

def metrics_at_threshold(y_true, y_proba, thr):
    y_pred = (y_proba >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    sens = tp / (tp + fn) if (tp + fn) else np.nan
    spec = tn / (tn + fp) if (tn + fp) else np.nan
    ppv  = tp / (tp + fp) if (tp + fp) else np.nan
    npv  = tn / (tn + fn) if (tn + fn) else np.nan
    return sens, spec, ppv, npv

def compute_summary(y_true, y_proba):
    """Compute AUC + threshold by Youden + metrics at that threshold."""
    auc = roc_auc_score(y_true, y_proba)
    thr, sens_t, spec_t = youden_threshold(y_true, y_proba)
    sens, spec, ppv, npv = metrics_at_threshold(y_true, y_proba, thr)
    return {
        "AUC": auc,
        "Threshold": thr,
        "Sensitivity": sens,
        "Specificity": spec,
        "PPV": ppv,
        "NPV": npv
    }

def stratified_bootstrap_indices(y_true, n_boot=1000, rng=None):
    """Yield bootstrap index arrays with stratification by class."""
    if rng is None:
        rng = np.random.default_rng(12345)
    y_true = np.asarray(y_true)
    pos_idx = np.where(y_true == 1)[0]
    neg_idx = np.where(y_true == 0)[0]
    n_pos, n_neg = len(pos_idx), len(neg_idx)

    for _ in range(n_boot):
        # resample within class with replacement to keep prevalence stable
        b_pos = rng.choice(pos_idx, size=n_pos, replace=True)
        b_neg = rng.choice(neg_idx, size=n_neg, replace=True)
        yield np.concatenate([b_pos, b_neg])

def bootstrap_cis(y_true, y_proba, n_boot=1000, alpha=0.05, rng=None):
    """
    Bootstrap 95% CIs (default) for AUC, sensitivity, specificity, PPV, NPV.
    Threshold is recalculated in each bootstrap via Youden's J.
    """
    y_true = np.asarray(y_true)
    y_proba = np.asarray(y_proba)
    if rng is None:
        rng = np.random.default_rng(54321)

    stats = {"AUC": [], "Sensitivity": [], "Specificity": [], "PPV": [], "NPV": []}
    for idx in stratified_bootstrap_indices(y_true, n_boot=n_boot, rng=rng):
        yt = y_true[idx]
        yp = y_proba[idx]

        # avoid degenerate bootstrap samples (all one class)
        if yt.sum() == 0 or yt.sum() == len(yt):
            continue

        try:
            s = compute_summary(yt, yp)
            for k in stats:
                stats[k].append(s[k])
        except Exception:
            # In rare degenerate ROC cases skip this replicate
            continue

    # Compute percentile CIs
    ci = {}
    for k, vals in stats.items():
        if len(vals) == 0:
            ci[k] = (np.nan, np.nan)
            continue
        lo = np.percentile(vals, 100 * (alpha / 2))
        hi = np.percentile(vals, 100 * (1 - alpha / 2))
        ci[k] = (lo, hi)
    return ci

def delong_2sample_simplified(y_true, y_pred1, y_pred2):
    """
    Simplified two-sample z-test for AUC difference (as in your delong.py).
    Returns auc1, auc2, p-value.
    NOTE: This is an approximation; proper DeLong uses covariance of AUC estimates.
    """
    y_true = np.asarray(y_true)
    pred1 = np.asarray(y_pred1)
    pred2 = np.asarray(y_pred2)

    auc1 = roc_auc_score(y_true, pred1)
    auc2 = roc_auc_score(y_true, pred2)

    pos = (y_true == 1)
    neg = (y_true == 0)
    n1 = pos.sum()
    n2 = neg.sum()

    # approximate variance of difference
    var = (auc1 * (1 - auc1) + auc2 * (1 - auc2)) / (n1 * n2)
    if var <= 0:
        p = np.nan
    else:
        z = (auc1 - auc2) / np.sqrt(var)
        p = 2 * (1 - norm.cdf(abs(z)))

    return auc1, auc2, p

# -----------------------------
# Univariate logistic (per-predictor CV) + CIs
# -----------------------------
predictors = [c for c in df.columns if c not in ['Patient', 'Anastomotic leak (Y/N)']]
univar_rows = []

for pred in predictors:
    X_full = df[[pred]].dropna()
    y_full = y.loc[X_full.index]

    y_true_oof, y_proba_oof = [], []
    for tr, te in skf.split(X_full, y_full):
        X_tr = X_full.iloc[tr].values.reshape(-1, 1)
        X_te = X_full.iloc[te].values.reshape(-1, 1)
        y_tr = y_full.iloc[tr]
        y_te = y_full.iloc[te]

        clf = LogisticRegression(solver='liblinear')
        clf.fit(X_tr, y_tr)
        proba = clf.predict_proba(X_te)[:, 1]

        y_true_oof.extend(y_te.tolist())
        y_proba_oof.extend(proba.tolist())

    y_true_oof = np.array(y_true_oof)
    y_proba_oof = np.array(y_proba_oof)

    # p-value from full-sample statsmodels Logit (as in your code)
    X_const = sm.add_constant(X_full)
    model_sm = sm.Logit(y_full, X_const).fit(disp=False)
    p_val = model_sm.pvalues.get(pred, np.nan)

    summ = compute_summary(y_true_oof, y_proba_oof)
    ci = bootstrap_cis(y_true_oof, y_proba_oof, n_boot=1000)

    univar_rows.append({
        "Predictor": pred,
        "AUC_CV": round(summ["AUC"], 3),
        "AUC_CI_L": round(ci["AUC"][0], 3),
        "AUC_CI_U": round(ci["AUC"][1], 3),
        "p_value_full_sample": round(float(p_val), 4) if not pd.isna(p_val) else np.nan,
        "Cutoff_Youden": round(float(summ["Threshold"]), 3),
        "Sensitivity": round(summ["Sensitivity"], 3),
        "Sens_CI_L": round(ci["Sensitivity"][0], 3),
        "Sens_CI_U": round(ci["Sensitivity"][1], 3),
        "Specificity": round(summ["Specificity"], 3),
        "Spec_CI_L": round(ci["Specificity"][0], 3),
        "Spec_CI_U": round(ci["Specificity"][1], 3),
        "PPV": round(summ["PPV"], 3),
        "PPV_CI_L": round(ci["PPV"][0], 3),
        "PPV_CI_U": round(ci["PPV"][1], 3),
        "NPV": round(summ["NPV"], 3),
        "NPV_CI_L": round(ci["NPV"][0], 3),
        "NPV_CI_U": round(ci["NPV"][1], 3)
    })

univar_df = pd.DataFrame(univar_rows)
univar_out = os.path.join(SCRIPT_DIR, "univariate_logistic_cv_results.xlsx")
univar_df.to_excel(univar_out, index=False)
print(f"[OK] Univariate logistic results saved -> {univar_out}")

# -----------------------------
# Multivariate (per feature set and model) + CIs
# -----------------------------
multi_rows = []
# Also keep OOF predictions for DeLong comparisons
multi_preds = {fs: {} for fs in feature_sets}

for fs_name, cols in feature_sets.items():
    X_full = df[cols].copy()

    for model_name, model in models.items():
        y_true_oof, y_proba_oof = [], []
        for tr, te in skf.split(X_full, y):
            X_tr = X_full.iloc[tr]
            X_te = X_full.iloc[te]
            y_tr = y.iloc[tr]
            y_te = y.iloc[te]

            model.fit(X_tr, y_tr)
            proba = model.predict_proba(X_te)[:, 1]

            y_true_oof.extend(y_te.tolist())
            y_proba_oof.extend(proba.tolist())

        y_true_oof = np.array(y_true_oof)
        y_proba_oof = np.array(y_proba_oof)

        summ = compute_summary(y_true_oof, y_proba_oof)
        ci = bootstrap_cis(y_true_oof, y_proba_oof, n_boot=1000)

        multi_rows.append({
            "Feature_set": fs_name,
            "Model": model_name,
            "AUC_CV": round(summ["AUC"], 3),
            "AUC_CI_L": round(ci["AUC"][0], 3),
            "AUC_CI_U": round(ci["AUC"][1], 3),
            "Cutoff_Youden": round(float(summ["Threshold"]), 3),
            "Sensitivity": round(summ["Sensitivity"], 3),
            "Sens_CI_L": round(ci["Sensitivity"][0], 3),
            "Sens_CI_U": round(ci["Sensitivity"][1], 3),
            "Specificity": round(summ["Specificity"], 3),
            "Spec_CI_L": round(ci["Specificity"][0], 3),
            "Spec_CI_U": round(ci["Specificity"][1], 3),
            "PPV": round(summ["PPV"], 3),
            "PPV_CI_L": round(ci["PPV"][0], 3),
            "PPV_CI_U": round(ci["PPV"][1], 3),
            "NPV": round(summ["NPV"], 3),
            "NPV_CI_L": round(ci["NPV"][0], 3),
            "NPV_CI_U": round(ci["NPV"][1], 3),
        })

        multi_preds[fs_name][model_name] = (y_true_oof, y_proba_oof)

multi_df = pd.DataFrame(multi_rows)
multi_out = os.path.join(SCRIPT_DIR, "multivariate_cv_results.xlsx")
multi_df.to_excel(multi_out, index=False)
print(f"[OK] Multivariate CV results saved -> {multi_out}")

# -----------------------------
# ROC figure (Logistic POD2 vs XGB Raw+%Δ)
# -----------------------------
# Logistic with POD2 'Day 2'
X_day2 = df[['Day 2']].dropna()
y_day2 = y.loc[X_day2.index]
y_true_logit, y_proba_logit = [], []

for tr, te in skf.split(X_day2, y_day2):
    X_tr = X_day2.iloc[tr].values.reshape(-1, 1)
    X_te = X_day2.iloc[te].values.reshape(-1, 1)
    y_tr = y_day2.iloc[tr]
    y_te = y_day2.iloc[te]

    clf = LogisticRegression(solver='liblinear')
    clf.fit(X_tr, y_tr)
    proba = clf.predict_proba(X_te)[:, 1]
    y_true_logit.extend(y_te.tolist())
    y_proba_logit.extend(proba.tolist())

y_true_logit = np.array(y_true_logit)
y_proba_logit = np.array(y_proba_logit)
fpr_logit, tpr_logit, _ = roc_curve(y_true_logit, y_proba_logit)
auc_logit = roc_auc_score(y_true_logit, y_proba_logit)

# XGB with Raw + % change
raw_plus_pct_cols = feature_sets['Raw_plus_pct']
X_rpp = df[raw_plus_pct_cols].dropna()
y_rpp = y.loc[X_rpp.index]
y_true_xgb, y_proba_xgb = [], []

xgb_model = XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)
for tr, te in skf.split(X_rpp, y_rpp):
    X_tr = X_rpp.iloc[tr]
    X_te = X_rpp.iloc[te]
    y_tr = y_rpp.iloc[tr]
    y_te = y_rpp.iloc[te]

    xgb_model.fit(X_tr, y_tr)
    proba = xgb_model.predict_proba(X_te)[:, 1]
    y_true_xgb.extend(y_te.tolist())
    y_proba_xgb.extend(proba.tolist())

y_true_xgb = np.array(y_true_xgb)
y_proba_xgb = np.array(y_proba_xgb)
fpr_xgb, tpr_xgb, _ = roc_curve(y_true_xgb, y_proba_xgb)
auc_xgb = roc_auc_score(y_true_xgb, y_proba_xgb)

plt.figure(figsize=(6.5, 6.5))
plt.plot(fpr_logit, tpr_logit, label=f'Logistic (POD2 CRP) AUC = {auc_logit:.3f}', linewidth=2)
plt.plot(fpr_xgb, tpr_xgb, label=f'XGB (Raw + %Δ) AUC = {auc_xgb:.3f}', linewidth=2)
plt.plot([0, 1], [0, 1], 'k--', linewidth=1)
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC: POD2 Logistic vs XGB (Raw + %Δ)')
plt.legend(loc='lower right')
plt.grid(True, linestyle='--', alpha=0.4)
plt.tight_layout()
roc_path = os.path.join(SCRIPT_DIR, 'roc_absolute_crp_vs_xgb.png')
plt.savefig(roc_path, dpi=300)
print(f"[OK] ROC comparison saved -> {roc_path}")

# -----------------------------
# Pairwise AUC comparisons (simplified DeLong-style z-test)
# Compare each univariate (within a metric group) to each multivariate model using the matching feature group
# -----------------------------
uni_groups = {
    "Raw_CRP": ['Day 1', 'Day 2', 'Day 3'],
    "Pct_change": ['Day 1→Day 2 %', 'Day 2→Day 3 %', 'Day1→Day 3 %'],
    "Net_diff": ['Day 1→Day 2 Diff', 'Day 2→Day 3 Diff', 'Day 1→Day 3 Diff']
}

# Build univariate OOF predictions for these groups
uni_preds = {metric: {} for metric in uni_groups}
for metric, predictors in uni_groups.items():
    for pred in predictors:
        X_full = df[[pred]].dropna()
        y_full = y.loc[X_full.index]

        y_true_oof, y_proba_oof = [], []
        for tr, te in skf.split(X_full, y_full):
            clf = LogisticRegression(solver='liblinear')
            clf.fit(X_full.iloc[tr], y_full.iloc[tr])
            proba = clf.predict_proba(X_full.iloc[te])[:, 1]
            y_true_oof.extend(y_full.iloc[te].tolist())
            y_proba_oof.extend(proba.tolist())

        uni_preds[metric][pred] = (np.array(y_true_oof), np.array(y_proba_oof))

# Now compare (within group) uni vs each multivariate model that uses same metric group
delong_rows = []
for metric in uni_groups:
    if metric not in multi_preds:
        continue
    for uni_pred, (y_t_u, y_p_u) in uni_preds[metric].items():
        for model_name, (y_t_m, y_p_m) in multi_preds[metric].items():
            # Align by truth length (they're both pooled OOF on same sample size if no missing; if not, skip)
            if len(y_t_u) != len(y_t_m) or not np.array_equal(y_t_u, y_t_m):
                # If indices differ due to missingness patterns, skip to avoid invalid test
                continue
            auc1, auc2, pval = delong_2sample_simplified(y_t_u, y_p_u, y_p_m)
            delong_rows.append({
                "Metric_group": metric,
                "Univariate_predictor": uni_pred,
                "Multivariate_model": model_name,
                "AUC_univar": round(auc1, 3),
                "AUC_multi": round(auc2, 3),
                "Delta_AUC": round(auc2 - auc1, 3),
                "p_value": round(pval, 4) if not pd.isna(pval) else np.nan
            })

delong_df = pd.DataFrame(delong_rows)
delong_out = os.path.join(SCRIPT_DIR, "delong_pairwise_results.xlsx")
delong_df.to_excel(delong_out, index=False)
print(f"[OK] Pairwise AUC comparison (simplified DeLong) -> {delong_out}")

# -----------------------------
# Print versions for Methods
# -----------------------------
def print_versions():
    import platform
    import sklearn
    import xgboost
    import statsmodels
    import matplotlib
    import scipy
    import pandas as _pd
    import numpy as _np

    print("\n--- Runtime versions ---")
    print(f"Python               : {platform.python_version()}")
    print(f"pandas               : {_pd.__version__}")
    print(f"numpy                : {_np.__version__}")
    print(f"scikit-learn         : {sklearn.__version__}")
    print(f"xgboost              : {xgboost.__version__}")
    print(f"statsmodels          : {statsmodels.__version__}")
    print(f"matplotlib           : {matplotlib.__version__}")
    print(f"scipy                : {scipy.__version__}")
    # Excel engine note (commonly openpyxl)
    try:
        import openpyxl
        print(f"openpyxl             : {openpyxl.__version__}")
    except Exception:
        pass
    print("------------------------\n")

print_versions()
