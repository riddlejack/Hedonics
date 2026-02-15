"""
run_regressions.py — 6-Column Progressive OLS for IPA Hedonic Pricing
=====================================================================
DV: ln(price_per_oz)   |   Robust SEs (HC1)   |   Diagnostics per spec

Specifications:
  Col 1: ABV_c + ln_total_oz                           (main sample)
  Col 2: + substyle dummies (hazy, imperial, session)  (main sample)
  Col 3: + untappd_rating                              (main sample)
  Col 4: + brewery size (regional, large)              (main sample)
  Col 5: + visual_appeal_z                             (design sample)
  Col 6: + interactions (ABV_c×hazy, design_z×micro)   (design sample)
"""

import json
import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.outliers_influence import variance_inflation_factor

warnings.filterwarnings("ignore", category=FutureWarning)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT = Path(__file__).resolve().parents[2]
DATA = PROJECT / "data" / "processed" / "ipa_regression_ready.csv"
OUT_DIR = PROJECT / "output"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------
df = pd.read_csv(DATA)
print(f"Loaded {len(df)} rows × {df.shape[1]} columns")
print(f"  in_main_sample=1: {df['in_main_sample'].sum()}")
print(f"  in_design_sample=1: {df['in_design_sample'].sum()}")

# ---------------------------------------------------------------------------
# Define specifications
# ---------------------------------------------------------------------------
DV = "ln_price_per_oz"

SPECS = {
    "col1": {
        "name": "ABV + Volume",
        "vars": ["ABV_c", "ln_total_oz"],
        "sample": "in_main_sample",
    },
    "col2": {
        "name": "+ Substyles",
        "vars": ["ABV_c", "ln_total_oz", "is_hazy", "is_imperial", "is_session"],
        "sample": "in_main_sample",
    },
    "col3": {
        "name": "+ Rating",
        "vars": ["ABV_c", "ln_total_oz", "is_hazy", "is_imperial", "is_session",
                 "untappd_rating"],
        "sample": "in_main_sample",
    },
    "col4": {
        "name": "+ Brewery Size",
        "vars": ["ABV_c", "ln_total_oz", "is_hazy", "is_imperial", "is_session",
                 "untappd_rating", "is_regional", "is_large"],
        "sample": "in_main_sample",
    },
    "col5": {
        "name": "+ Design",
        "vars": ["ABV_c", "ln_total_oz", "is_hazy", "is_imperial", "is_session",
                 "untappd_rating", "is_regional", "is_large", "visual_appeal_z"],
        "sample": "in_design_sample",
    },
    "col6": {
        "name": "+ Interactions",
        "vars": ["ABV_c", "ln_total_oz", "is_hazy", "is_imperial", "is_session",
                 "untappd_rating", "is_regional", "is_large", "visual_appeal_z",
                 "ABV_c_x_hazy", "design_z_x_micro"],
        "sample": "in_design_sample",
    },
}


# ---------------------------------------------------------------------------
# Diagnostic helpers
# ---------------------------------------------------------------------------
def ramsey_reset(model, power=3):
    """Manual Ramsey RESET: add y_hat^2, y_hat^3 and F-test their joint significance."""
    y = model.model.endog
    X = model.model.exog
    yhat = model.fittedvalues

    # Augmented matrix: original X + yhat^2 + yhat^3
    augmented_cols = [yhat ** p for p in range(2, power + 1)]
    X_aug = np.column_stack([X] + augmented_cols)

    model_aug = sm.OLS(y, X_aug).fit()

    # F-test: are the added terms jointly significant?
    n_restrictions = power - 1  # number of added terms
    k_aug = X_aug.shape[1]
    n = len(y)

    rss_r = model.ssr
    rss_u = model_aug.ssr

    f_stat = ((rss_r - rss_u) / n_restrictions) / (rss_u / (n - k_aug))
    f_pval = 1 - stats.f.cdf(f_stat, n_restrictions, n - k_aug)
    return f_stat, f_pval


def compute_vif(X_df):
    """Compute VIF for each regressor (excludes constant).

    IMPORTANT: Must pass full design matrix WITH constant to
    variance_inflation_factor so it computes centered R².
    Without the constant, uncentered R² inflates VIFs spuriously.
    """
    vifs = {}
    for i, col in enumerate(X_df.columns):
        if col == "const":
            continue
        vifs[col] = variance_inflation_factor(X_df.values, i)
    return vifs


def cooks_distance_flagged(model, threshold_divisor=4):
    """Count observations with Cook's D > 4/N."""
    influence = model.get_influence()
    cooks_d = influence.cooks_distance[0]
    n = len(cooks_d)
    threshold = threshold_divisor / n
    flagged = int(np.sum(cooks_d > threshold))
    return flagged, threshold


def partial_f_test(restricted, unrestricted):
    """F-test comparing restricted vs unrestricted model (same sample)."""
    rss_r = restricted.ssr
    rss_u = unrestricted.ssr
    df_r = restricted.df_resid
    df_u = unrestricted.df_resid
    q = df_r - df_u  # number of restrictions

    if q <= 0:
        return np.nan, np.nan

    f_stat = ((rss_r - rss_u) / q) / (rss_u / df_u)
    f_pval = 1 - stats.f.cdf(f_stat, q, df_u)
    return f_stat, f_pval


# ---------------------------------------------------------------------------
# Run regressions
# ---------------------------------------------------------------------------
results = {}
models = {}

for spec_key, spec in SPECS.items():
    print(f"\n{'='*70}")
    print(f"  {spec_key.upper()}: {spec['name']}")
    print(f"{'='*70}")

    # Filter sample and drop rows with missing values in DV or IVs
    mask = df[spec["sample"]] == 1
    sub = df.loc[mask, [DV] + spec["vars"]].dropna()
    y = sub[DV]
    X = sm.add_constant(sub[spec["vars"]])

    model = sm.OLS(y, X).fit(cov_type="HC1")
    models[spec_key] = model

    # Print summary
    print(f"\nN = {model.nobs:.0f}  |  R² = {model.rsquared:.4f}  |  Adj R² = {model.rsquared_adj:.4f}")
    print(f"F({model.df_model:.0f}, {model.df_resid:.0f}) = {model.fvalue:.2f}  [p = {model.f_pvalue:.4e}]")

    print(f"\n{'Variable':<22} {'Coef':>10} {'SE':>10} {'t':>8} {'p':>10} {'95% CI':>22}")
    print("-" * 86)
    for var in model.params.index:
        coef = model.params[var]
        se = model.bse[var]
        t = model.tvalues[var]
        pval = model.pvalues[var]
        ci = model.conf_int().loc[var]
        stars = "***" if pval < 0.01 else "**" if pval < 0.05 else "*" if pval < 0.1 else ""
        print(f"  {var:<20} {coef:>10.5f} {se:>10.5f} {t:>8.3f} {pval:>10.4e} [{ci[0]:>8.4f}, {ci[1]:>8.4f}] {stars}")

    # --- Diagnostics ---
    # 1. Ramsey RESET
    reset_f, reset_p = ramsey_reset(model)
    reset_flag = " *** FLAG" if reset_p < 0.05 else ""
    print(f"\n  Ramsey RESET: F = {reset_f:.3f}, p = {reset_p:.4f}{reset_flag}")

    # 2. VIF
    vifs = compute_vif(X)
    print(f"  VIF: {', '.join(f'{k}={v:.2f}' for k, v in vifs.items())}")
    high_vif = {k: v for k, v in vifs.items() if v > 10}
    if high_vif:
        print(f"  *** HIGH VIF WARNING: {high_vif}")

    # 3. Cook's Distance
    cooks_n, cooks_thresh = cooks_distance_flagged(model)
    print(f"  Cook's D > {cooks_thresh:.4f}: {cooks_n} obs flagged")

    # 4. Expected signs check
    expected_signs = {
        "ABV_c": "+", "ln_total_oz": "-",
        "is_hazy": "+", "is_imperial": "+", "is_session": "-",
        "untappd_rating": "+",
        "is_regional": "-/0", "is_large": "-/0",
        "visual_appeal_z": "+",
    }
    print(f"\n  Sign check:")
    for var in spec["vars"]:
        if var in expected_signs and var in model.params.index:
            actual = "+" if model.params[var] > 0 else "-"
            expected = expected_signs[var]
            match = "OK" if actual in expected else "MISMATCH"
            sig = "sig" if model.pvalues[var] < 0.05 else "insig"
            print(f"    {var:<20} expected={expected:<5} actual={actual} ({sig}) {match}")

    # Build result dict
    coefficients = {}
    for var in model.params.index:
        ci = model.conf_int().loc[var]
        coefficients[var] = {
            "coef": float(model.params[var]),
            "se": float(model.bse[var]),
            "tstat": float(model.tvalues[var]),
            "pval": float(model.pvalues[var]),
            "ci_low": float(ci[0]),
            "ci_high": float(ci[1]),
        }

    results[spec_key] = {
        "name": spec["name"],
        "sample": spec["sample"],
        "n": int(model.nobs),
        "r2": float(model.rsquared),
        "r2_adj": float(model.rsquared_adj),
        "f_stat": float(model.fvalue),
        "f_pval": float(model.f_pvalue),
        "reset_f": float(reset_f),
        "reset_pval": float(reset_p),
        "coefficients": coefficients,
        "vif": {k: float(v) for k, v in vifs.items()},
        "cooks_d_flagged_n": cooks_n,
        "cooks_d_threshold": float(cooks_thresh),
    }

# ---------------------------------------------------------------------------
# Partial F-tests
# ---------------------------------------------------------------------------
print(f"\n{'='*70}")
print("  PARTIAL F-TESTS (incremental variable groups)")
print(f"{'='*70}")

partial_f_results = {}

# Col 2 vs Col 1: substyle dummies
f, p = partial_f_test(models["col1"], models["col2"])
partial_f_results["col2_vs_col1_substyles"] = {"f_stat": float(f), "f_pval": float(p)}
print(f"  Col 2 vs Col 1 (substyles):  F = {f:.3f}, p = {p:.4e}")

# Col 3 vs Col 2: rating
f, p = partial_f_test(models["col2"], models["col3"])
partial_f_results["col3_vs_col2_rating"] = {"f_stat": float(f), "f_pval": float(p)}
print(f"  Col 3 vs Col 2 (rating):     F = {f:.3f}, p = {p:.4e}")

# Col 4 vs Col 3: brewery size
f, p = partial_f_test(models["col3"], models["col4"])
partial_f_results["col4_vs_col3_brewery"] = {"f_stat": float(f), "f_pval": float(p)}
print(f"  Col 4 vs Col 3 (brewery):    F = {f:.3f}, p = {p:.4e}")

# Col 5 vs Col 4 (on DESIGN subsample): design score
# Re-estimate Col 4 on design subsample for valid comparison
print(f"\n  Re-estimating Col 4 on design subsample for Col 5 comparison...")
mask_design = df["in_design_sample"] == 1
sub_col4_design = df.loc[mask_design, [DV] + SPECS["col4"]["vars"]].dropna()
y4d = sub_col4_design[DV]
X4d = sm.add_constant(sub_col4_design[SPECS["col4"]["vars"]])
model_col4_design = sm.OLS(y4d, X4d).fit(cov_type="HC1")
print(f"  Col 4 on design sample: N={model_col4_design.nobs:.0f}, R²={model_col4_design.rsquared:.4f}")

f, p = partial_f_test(model_col4_design, models["col5"])
partial_f_results["col5_vs_col4_design"] = {"f_stat": float(f), "f_pval": float(p)}
print(f"  Col 5 vs Col 4* (design):    F = {f:.3f}, p = {p:.4e}")

# Col 6 vs Col 5: interactions
f, p = partial_f_test(models["col5"], models["col6"])
partial_f_results["col6_vs_col5_interactions"] = {"f_stat": float(f), "f_pval": float(p)}
print(f"  Col 6 vs Col 5 (interactions): F = {f:.3f}, p = {p:.4e}")

# Add partial F-tests to results
results["partial_f_tests"] = partial_f_results

# ---------------------------------------------------------------------------
# Summary table
# ---------------------------------------------------------------------------
print(f"\n{'='*70}")
print("  ADJUSTED R² PROGRESSION")
print(f"{'='*70}")
for spec_key in ["col1", "col2", "col3", "col4", "col5", "col6"]:
    r = results[spec_key]
    print(f"  {spec_key}: {r['name']:<25} N={r['n']:>5}  R²={r['r2']:.4f}  Adj R²={r['r2_adj']:.4f}  "
          f"RESET p={r['reset_pval']:.4f}")

# ---------------------------------------------------------------------------
# Save outputs
# ---------------------------------------------------------------------------
with open(OUT_DIR / "regression_results.json", "w") as f:
    json.dump(results, f, indent=2, default=str)
print(f"\nSaved: {OUT_DIR / 'regression_results.json'}")

with open(OUT_DIR / "regression_models.pkl", "wb") as f:
    pickle.dump(models, f)
print(f"Saved: {OUT_DIR / 'regression_models.pkl'}")

# Also save the Col 4 design-subsample model for robustness checks
with open(OUT_DIR / "col4_design_model.pkl", "wb") as f:
    pickle.dump(model_col4_design, f)
print(f"Saved: {OUT_DIR / 'col4_design_model.pkl'}")

print("\n*** Task 1 complete: run_regressions.py ***")
