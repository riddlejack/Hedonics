"""
prediction_track.py — ML Prediction Appendix for IPA Hedonic Pricing
=====================================================================
LASSO, Elastic Net, Random Forest with cross-validated performance.
This is a PREDICTION track — coefficients are NOT interpreted causally.
"""

import json
import os
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LassoCV, ElasticNetCV, LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold, GridSearchCV, cross_validate
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=UserWarning)

# ---------------------------------------------------------------------------
# 0. Paths
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_PATH = os.path.join(BASE_DIR, "data", "processed", "ipa_regression_ready.csv")
OUTPUT_DIR = os.path.join(BASE_DIR, "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)
OUTPUT_PATH = os.path.join(OUTPUT_DIR, "prediction_results.json")

# ---------------------------------------------------------------------------
# 1. Load data
# ---------------------------------------------------------------------------
print("=" * 70)
print("IPA HEDONIC PRICING — PREDICTION TRACK")
print("=" * 70)

df = pd.read_csv(DATA_PATH)
print(f"\nLoaded dataset: {df.shape[0]} rows x {df.shape[1]} columns")

# ---------------------------------------------------------------------------
# 2. Samples
# ---------------------------------------------------------------------------
main = df[df["in_main_sample"] == 1].copy()
design = df[df["in_design_sample"] == 1].copy()
print(f"Main sample (in_main_sample==1): {len(main)}")
print(f"Design sample (in_design_sample==1): {len(design)}")

# ---------------------------------------------------------------------------
# 3. Feature engineering
# ---------------------------------------------------------------------------
DV = "ln_price_per_oz"

# log_num_ratings
design["log_num_ratings"] = np.log1p(design["untappd_num_ratings"])
main["log_num_ratings"] = np.log1p(main["untappd_num_ratings"])

# Pack-type dummies (drop most frequent = 4-pack as reference)
pack_dummies_design = pd.get_dummies(design["pack_type"], prefix="pack", drop_first=False)
# Drop the reference category (4-pack)
ref_cat = "pack_4-pack"
pack_cols = [c for c in pack_dummies_design.columns if c != ref_cat]
design = pd.concat([design, pack_dummies_design[pack_cols]], axis=1)

pack_dummies_main = pd.get_dummies(main["pack_type"], prefix="pack", drop_first=False)
pack_cols_main = [c for c in pack_dummies_main.columns if c != ref_cat]
main = pd.concat([main, pack_dummies_main[pack_cols_main]], axis=1)

# Core features (available for all)
CORE_FEATURES = [
    "ABV_c", "ln_total_oz",
    "is_hazy", "is_imperial", "is_session",
    "untappd_rating", "log_num_ratings",
    "is_regional", "is_large",
    "is_seasonal",
    "ABV_c_x_hazy",
] + pack_cols

# Design dimension columns (to be z-scored within design sample)
DESIGN_RAW = [
    "color_harmony", "typography", "artwork", "premiumness",
    "modernity", "complexity", "brand_identity", "professional_polish",
]

# Z-score design dimensions within the design subsample
for col in DESIGN_RAW:
    mu = design[col].mean()
    sd = design[col].std()
    design[f"{col}_z"] = (design[col] - mu) / sd

DESIGN_Z = [f"{c}_z" for c in DESIGN_RAW]

# All features for design-sample models
ALL_FEATURES = CORE_FEATURES + DESIGN_Z + ["design_z_x_micro"]

# ---------------------------------------------------------------------------
# 4. Leakage check
# ---------------------------------------------------------------------------
FORBIDDEN = {"price_per_oz", "price", "price_unit_label", "total_oz"}
for feat_list, label in [(CORE_FEATURES, "CORE"), (ALL_FEATURES, "ALL")]:
    leak = FORBIDDEN.intersection(feat_list)
    if leak:
        raise ValueError(f"LEAKAGE DETECTED in {label} features: {leak}")
print("\n[OK] Leakage check passed — no forbidden variables in feature sets.")

# ---------------------------------------------------------------------------
# 5. Prepare design-sample matrices
# ---------------------------------------------------------------------------
# Drop rows with any NaN in features or DV (design sample should be clean)
cols_needed = ALL_FEATURES + [DV]
design_clean = design.dropna(subset=cols_needed).copy()
print(f"Design sample after dropping NaN: {len(design_clean)}")

X_design = design_clean[ALL_FEATURES].values.astype(np.float64)
y_design = design_clean[DV].values.astype(np.float64)

# Core-only X for baselines
X_core_design = design_clean[CORE_FEATURES].values.astype(np.float64)

# Col 4 equivalent features
COL4_FEATURES = [
    "ABV_c", "ln_total_oz",
    "is_hazy", "is_imperial", "is_session",
    "untappd_rating",
    "is_regional", "is_large",
]
X_col4_design = design_clean[COL4_FEATURES].values.astype(np.float64)

# Col 6 equivalent features (Col 4 + visual_appeal_z + interactions)
COL6_FEATURES = COL4_FEATURES + ["visual_appeal_z", "ABV_c_x_hazy", "design_z_x_micro"]
# Need visual_appeal_z — check it exists and is non-null in design_clean
design_clean_col6 = design_clean.dropna(subset=COL6_FEATURES)
X_col6 = design_clean_col6[COL6_FEATURES].values.astype(np.float64)
y_col6 = design_clean_col6[DV].values.astype(np.float64)

# Volume-only
X_vol_design = design_clean[["ln_total_oz"]].values.astype(np.float64)

print(f"Feature counts: core={len(CORE_FEATURES)}, all={len(ALL_FEATURES)}")
print(f"All features: {ALL_FEATURES}")

# ---------------------------------------------------------------------------
# 6. Cross-validation setup
# ---------------------------------------------------------------------------
CV = KFold(n_splits=5, shuffle=True, random_state=42)


def cv_metrics(model, X, y, cv):
    """Run cross-validation and return RMSE, MAE, R2 (mean and std)."""
    scoring = {
        "neg_mse": "neg_mean_squared_error",
        "neg_mae": "neg_mean_absolute_error",
        "r2": "r2",
    }
    results = cross_validate(model, X, y, cv=cv, scoring=scoring, return_train_score=False)
    rmse = np.sqrt(-results["test_neg_mse"])
    mae = -results["test_neg_mae"]
    r2 = results["test_r2"]
    return {
        "cv_rmse_mean": float(rmse.mean()),
        "cv_rmse_std": float(rmse.std()),
        "cv_mae_mean": float(mae.mean()),
        "cv_mae_std": float(mae.std()),
        "cv_r2_mean": float(r2.mean()),
        "cv_r2_std": float(r2.std()),
    }


# ---------------------------------------------------------------------------
# 7. Baselines (all on design sample)
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("BASELINES (Design Sample, n={})".format(len(design_clean)))
print("=" * 70)

# 7a. Naive mean
y_mean = np.full_like(y_design, y_design.mean())
naive_rmse = float(np.sqrt(mean_squared_error(y_design, y_mean)))
naive_mae = float(mean_absolute_error(y_design, y_mean))
naive_r2 = 0.0  # R2 of mean prediction is 0 by definition
baselines = {
    "naive_mean": {"cv_rmse": naive_rmse, "cv_mae": naive_mae, "cv_r2": naive_r2},
}
print(f"  Naive Mean:   RMSE={naive_rmse:.4f}  MAE={naive_mae:.4f}  R2={naive_r2:.4f}")

# 7b. Volume-only OLS
vol_metrics = cv_metrics(LinearRegression(), X_vol_design, y_design, CV)
baselines["volume_only"] = {
    "cv_rmse": vol_metrics["cv_rmse_mean"],
    "cv_mae": vol_metrics["cv_mae_mean"],
    "cv_r2": vol_metrics["cv_r2_mean"],
}
print(f"  Volume Only:  RMSE={vol_metrics['cv_rmse_mean']:.4f}  MAE={vol_metrics['cv_mae_mean']:.4f}  R2={vol_metrics['cv_r2_mean']:.4f}")

# 7c. OLS Col 4 equivalent
col4_metrics = cv_metrics(LinearRegression(), X_col4_design, y_design, CV)
baselines["ols_col4"] = {
    "cv_rmse": col4_metrics["cv_rmse_mean"],
    "cv_mae": col4_metrics["cv_mae_mean"],
    "cv_r2": col4_metrics["cv_r2_mean"],
}
print(f"  OLS Col 4:    RMSE={col4_metrics['cv_rmse_mean']:.4f}  MAE={col4_metrics['cv_mae_mean']:.4f}  R2={col4_metrics['cv_r2_mean']:.4f}")

# 7d. OLS Col 6 equivalent (using design_clean_col6 to handle visual_appeal_z)
col6_cv = KFold(n_splits=5, shuffle=True, random_state=42)
col6_metrics = cv_metrics(LinearRegression(), X_col6, y_col6, col6_cv)
baselines["ols_col6"] = {
    "cv_rmse": col6_metrics["cv_rmse_mean"],
    "cv_mae": col6_metrics["cv_mae_mean"],
    "cv_r2": col6_metrics["cv_r2_mean"],
}
print(f"  OLS Col 6:    RMSE={col6_metrics['cv_rmse_mean']:.4f}  MAE={col6_metrics['cv_mae_mean']:.4f}  R2={col6_metrics['cv_r2_mean']:.4f}")

# ---------------------------------------------------------------------------
# 8. LASSO
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("LASSO (Design Sample)")
print("=" * 70)

lasso = LassoCV(
    alphas=np.logspace(-4, 0, 100),
    cv=5,
    random_state=42,
    max_iter=10000,
)
lasso.fit(X_design, y_design)

# Get CV metrics using the same KFold for consistency
lasso_cv = cv_metrics(
    LassoCV(alphas=np.logspace(-4, 0, 100), cv=5, random_state=42, max_iter=10000),
    X_design, y_design, CV,
)

# Refit to get coefficients
nonzero_mask = lasso.coef_ != 0
nonzero_names = [ALL_FEATURES[i] for i in range(len(ALL_FEATURES)) if nonzero_mask[i]]
nonzero_coefs = lasso.coef_[nonzero_mask]

lasso_results = {
    **lasso_cv,
    "best_alpha": float(lasso.alpha_),
    "n_nonzero_coefs": int(nonzero_mask.sum()),
    "coef_names": nonzero_names,
    "coef_values": [float(c) for c in nonzero_coefs],
}

print(f"  Best alpha: {lasso.alpha_:.6f}")
print(f"  Non-zero coefficients: {nonzero_mask.sum()} / {len(ALL_FEATURES)}")
print(f"  CV RMSE: {lasso_cv['cv_rmse_mean']:.4f} (+/- {lasso_cv['cv_rmse_std']:.4f})")
print(f"  CV R2:   {lasso_cv['cv_r2_mean']:.4f} (+/- {lasso_cv['cv_r2_std']:.4f})")
print("\n  Selected Variables (non-zero coefficients):")
# Sort by absolute coefficient magnitude
sorted_idx = np.argsort(np.abs(nonzero_coefs))[::-1]
for idx in sorted_idx:
    print(f"    {nonzero_names[idx]:30s}  {nonzero_coefs[idx]:+.4f}")

# ---------------------------------------------------------------------------
# 9. Elastic Net
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("ELASTIC NET (Design Sample)")
print("=" * 70)

enet = ElasticNetCV(
    l1_ratio=[0.1, 0.3, 0.5, 0.7, 0.9, 1.0],
    alphas=np.logspace(-4, 0, 50),
    cv=5,
    random_state=42,
    max_iter=10000,
)
enet.fit(X_design, y_design)

enet_cv = cv_metrics(
    ElasticNetCV(
        l1_ratio=[0.1, 0.3, 0.5, 0.7, 0.9, 1.0],
        alphas=np.logspace(-4, 0, 50),
        cv=5, random_state=42, max_iter=10000,
    ),
    X_design, y_design, CV,
)

enet_nonzero = enet.coef_ != 0
enet_names = [ALL_FEATURES[i] for i in range(len(ALL_FEATURES)) if enet_nonzero[i]]
enet_coef_vals = enet.coef_[enet_nonzero]

enet_results = {
    **enet_cv,
    "best_alpha": float(enet.alpha_),
    "best_l1_ratio": float(enet.l1_ratio_),
    "n_nonzero_coefs": int(enet_nonzero.sum()),
    "coef_names": enet_names,
    "coef_values": [float(c) for c in enet_coef_vals],
}

print(f"  Best alpha: {enet.alpha_:.6f}")
print(f"  Best l1_ratio: {enet.l1_ratio_:.2f}")
print(f"  Non-zero coefficients: {enet_nonzero.sum()} / {len(ALL_FEATURES)}")
print(f"  CV RMSE: {enet_cv['cv_rmse_mean']:.4f} (+/- {enet_cv['cv_rmse_std']:.4f})")
print(f"  CV R2:   {enet_cv['cv_r2_mean']:.4f} (+/- {enet_cv['cv_r2_std']:.4f})")

# ---------------------------------------------------------------------------
# 10. Random Forest
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("RANDOM FOREST (Design Sample)")
print("=" * 70)

rf_base = RandomForestRegressor(n_estimators=500, random_state=42, n_jobs=-1)
rf_grid = GridSearchCV(
    rf_base,
    param_grid={"max_depth": [3, 5, 7, 10, 15, None]},
    cv=5,
    scoring="neg_mean_squared_error",
    refit=True,
    n_jobs=-1,
)
rf_grid.fit(X_design, y_design)

best_depth = rf_grid.best_params_["max_depth"]
print(f"  Best max_depth: {best_depth}")

# CV metrics with best model
rf_best = RandomForestRegressor(
    n_estimators=500, max_depth=best_depth, random_state=42, n_jobs=-1,
)
rf_cv = cv_metrics(rf_best, X_design, y_design, CV)

# Feature importances from the grid-refit model
rf_importances = rf_grid.best_estimator_.feature_importances_
fi_dict = {ALL_FEATURES[i]: float(rf_importances[i]) for i in range(len(ALL_FEATURES))}
fi_sorted = sorted(fi_dict.items(), key=lambda x: x[1], reverse=True)

rf_results = {
    **rf_cv,
    "best_max_depth": int(best_depth) if best_depth is not None else None,
    "feature_importance": fi_dict,
}

print(f"  CV RMSE: {rf_cv['cv_rmse_mean']:.4f} (+/- {rf_cv['cv_rmse_std']:.4f})")
print(f"  CV R2:   {rf_cv['cv_r2_mean']:.4f} (+/- {rf_cv['cv_r2_std']:.4f})")
print("\n  Top 10 Feature Importances:")
for name, imp in fi_sorted[:10]:
    print(f"    {name:30s}  {imp:.4f}")

# ---------------------------------------------------------------------------
# 11. Comparison Table
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("MODEL COMPARISON (Ranked by RMSE)")
print("=" * 70)

comparison = [
    {"model": "Naive Mean", "rmse": baselines["naive_mean"]["cv_rmse"],
     "mae": baselines["naive_mean"]["cv_mae"], "r2_oos": baselines["naive_mean"]["cv_r2"]},
    {"model": "Volume Only", "rmse": baselines["volume_only"]["cv_rmse"],
     "mae": baselines["volume_only"]["cv_mae"], "r2_oos": baselines["volume_only"]["cv_r2"]},
    {"model": "OLS Col 4", "rmse": baselines["ols_col4"]["cv_rmse"],
     "mae": baselines["ols_col4"]["cv_mae"], "r2_oos": baselines["ols_col4"]["cv_r2"]},
    {"model": "OLS Col 6", "rmse": baselines["ols_col6"]["cv_rmse"],
     "mae": baselines["ols_col6"]["cv_mae"], "r2_oos": baselines["ols_col6"]["cv_r2"]},
    {"model": "LASSO", "rmse": lasso_cv["cv_rmse_mean"],
     "mae": lasso_cv["cv_mae_mean"], "r2_oos": lasso_cv["cv_r2_mean"]},
    {"model": "Elastic Net", "rmse": enet_cv["cv_rmse_mean"],
     "mae": enet_cv["cv_mae_mean"], "r2_oos": enet_cv["cv_r2_mean"]},
    {"model": "Random Forest", "rmse": rf_cv["cv_rmse_mean"],
     "mae": rf_cv["cv_mae_mean"], "r2_oos": rf_cv["cv_r2_mean"]},
]

# Sort by RMSE
comparison.sort(key=lambda x: x["rmse"])

print(f"\n  {'Model':<20s}  {'RMSE':>8s}  {'MAE':>8s}  {'R2 (OOS)':>10s}")
print("  " + "-" * 50)
for row in comparison:
    print(f"  {row['model']:<20s}  {row['rmse']:8.4f}  {row['mae']:8.4f}  {row['r2_oos']:10.4f}")

# ---------------------------------------------------------------------------
# 12. Save results
# ---------------------------------------------------------------------------
output = {
    "models": {
        "lasso": lasso_results,
        "elastic_net": enet_results,
        "random_forest": rf_results,
    },
    "baselines": baselines,
    "comparison_table": comparison,
    "design_sample_n": int(len(design_clean)),
    "n_features": len(ALL_FEATURES),
    "feature_names": ALL_FEATURES,
}

with open(OUTPUT_PATH, "w") as f:
    json.dump(output, f, indent=2, default=str)

print(f"\n[SAVED] Results written to {OUTPUT_PATH}")
print("\nDone.")
