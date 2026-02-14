"""
Phase 4A: Prepare regression-ready dataset from ipa_full_dataset_v3.csv

Transforms:
  1. Substyle merges (West Coast + Fruit-Infused → Standard)
  2. ln(total_oz) volume control
  3. Dummy variables for substyle and brewery size
  4. Mean-centered ABV
  5. Interaction terms
  6. Sample flags (main, design, IBU)
  7. IPW weights for design subsample

Output: data/processed/ipa_regression_ready.csv
"""

import numpy as np
import pandas as pd
from pathlib import Path
import statsmodels.api as sm
from scipy import stats

# ── Paths ────────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parents[2]
INPUT_PATH = PROJECT_ROOT / "data" / "processed" / "ipa_full_dataset_v3.csv"
OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "ipa_regression_ready.csv"

# ── Load ─────────────────────────────────────────────────────────────────────
df = pd.read_csv(INPUT_PATH)
print(f"Loaded: {len(df)} rows × {len(df.columns)} columns")
print(f"Substyle distribution (pre-merge):")
print(df["ipa_substyle"].value_counts())
print()

# ── 1. Substyle Merges ──────────────────────────────────────────────────────
# West Coast (N=8) and Fruit-Infused (N=17) → Standard
merge_map = {"West Coast": "Standard", "Fruit-Infused": "Standard"}
df["ipa_substyle_merged"] = df["ipa_substyle"].replace(merge_map)

print("Substyle distribution (post-merge):")
print(df["ipa_substyle_merged"].value_counts())
print()

# ── 2. ln(total_oz) ─────────────────────────────────────────────────────────
# Division bias fix: ln(total_oz) instead of total_oz as volume control
df["ln_total_oz"] = np.log(df["total_oz"])

print(f"ln(total_oz): mean={df['ln_total_oz'].mean():.3f}, "
      f"sd={df['ln_total_oz'].std():.3f}, "
      f"unique values={df['ln_total_oz'].nunique()}")
print()

# ── 3. Dummy Variables ──────────────────────────────────────────────────────
# Substyle dummies (Standard = omitted base)
df["is_hazy"] = (df["ipa_substyle_merged"] == "Hazy/NEIPA").astype(int)
df["is_imperial"] = (df["ipa_substyle_merged"] == "Imperial/Double").astype(int)
df["is_session"] = (df["ipa_substyle_merged"] == "Session").astype(int)

# Brewery size dummies (Micro = omitted base)
df["is_regional"] = (df["brewery_size"] == "Regional").astype(int)
df["is_large"] = (df["brewery_size"] == "Large").astype(int)
df["is_micro"] = (df["brewery_size"] == "Micro").astype(int)

print("Substyle dummies:")
print(f"  Hazy: {df['is_hazy'].sum()}, Imperial: {df['is_imperial'].sum()}, "
      f"Session: {df['is_session'].sum()}, Standard (base): {(df['ipa_substyle_merged'] == 'Standard').sum()}")
print(f"Brewery size dummies:")
print(f"  Micro (base): {df['is_micro'].sum()}, Regional: {df['is_regional'].sum()}, "
      f"Large: {df['is_large'].sum()}")
print()

# ── 4. Mean-Center ABV ──────────────────────────────────────────────────────
# Center on the main sample mean (ABV + rating non-missing)
main_mask = df["ABV_pct"].notna() & df["untappd_rating"].notna()
abv_mean = df.loc[main_mask, "ABV_pct"].mean()
df["ABV_c"] = df["ABV_pct"] - abv_mean

print(f"ABV centering: mean={abv_mean:.3f} (computed on main sample N={main_mask.sum()})")
print(f"ABV_c: mean={df.loc[main_mask, 'ABV_c'].mean():.6f} (should be ~0)")
print()

# ── 5. Interaction Terms ────────────────────────────────────────────────────
df["ABV_c_x_hazy"] = df["ABV_c"] * df["is_hazy"]
df["design_z_x_micro"] = df["visual_appeal_z"].fillna(0) * df["is_micro"]
# Note: design_z_x_micro will only be used in the design subsample where
# visual_appeal_z is non-missing, so the fillna(0) is just for column creation

print(f"Interactions created: ABV_c_x_hazy, design_z_x_micro")
print()

# ── 6. Sample Flags ─────────────────────────────────────────────────────────
df["in_main_sample"] = (df["ABV_pct"].notna() & df["untappd_rating"].notna()).astype(int)
df["in_design_sample"] = (df["in_main_sample"] == 1) & (df["has_design_score"] == 1)
df["in_design_sample"] = df["in_design_sample"].astype(int)
df["in_ibu_sample"] = ((df["in_main_sample"] == 1) & df["IBU"].notna()).astype(int)

print(f"Sample sizes:")
print(f"  Full dataset: {len(df)}")
print(f"  Main sample (ABV + rating): {df['in_main_sample'].sum()}")
print(f"  Design subsample (+ design score): {df['in_design_sample'].sum()}")
print(f"  IBU subsample (+ IBU): {df['in_ibu_sample'].sum()}")
print()

# ── 7. IPW Weights ──────────────────────────────────────────────────────────
# Propensity score: P(has_design_score=1 | X) on the main sample
ipw_sample = df[df["in_main_sample"] == 1].copy()

# Construct propensity model features
ipw_X = ipw_sample[["ABV_c", "ln_total_oz", "untappd_rating",
                     "is_hazy", "is_imperial", "is_session",
                     "is_regional", "is_large"]].copy()
ipw_X = sm.add_constant(ipw_X)
ipw_y = ipw_sample["has_design_score"]

# Logistic regression
try:
    logit_model = sm.Logit(ipw_y, ipw_X).fit(disp=0)
    print("IPW Propensity Score Model:")
    print(f"  Pseudo R²: {logit_model.prsquared:.3f}")
    print(f"  N: {len(ipw_y)}")
    print()

    # Predict propensity scores
    p_hat = logit_model.predict(ipw_X)

    # Trim extreme propensity scores to avoid exploding weights
    p_hat_trimmed = np.clip(p_hat, 0.05, 0.95)

    # IPW weight = 1/p-hat for treated (has_design_score=1)
    ipw_weights = np.where(ipw_y == 1, 1.0 / p_hat_trimmed, np.nan)

    # Normalize weights to sum to N_design for the design subsample
    design_mask = ipw_y == 1
    weight_sum = np.nansum(ipw_weights[design_mask])
    n_design = design_mask.sum()
    ipw_weights[design_mask] = ipw_weights[design_mask] * (n_design / weight_sum)

    # Map back to full dataframe
    df["ipw_weight"] = np.nan
    df.loc[ipw_sample.index, "ipw_weight"] = ipw_weights

    print(f"IPW weights (design subsample only):")
    design_weights = df.loc[df["in_design_sample"] == 1, "ipw_weight"]
    print(f"  N with weights: {design_weights.notna().sum()}")
    print(f"  Mean: {design_weights.mean():.3f}")
    print(f"  SD: {design_weights.std():.3f}")
    print(f"  Min: {design_weights.min():.3f}, Max: {design_weights.max():.3f}")
    print(f"  Sum: {design_weights.sum():.1f} (should ≈ N_design={n_design})")
    print()

    # Print propensity score model summary
    print("Propensity Score Coefficients:")
    for name, coef, pval in zip(logit_model.params.index,
                                 logit_model.params.values,
                                 logit_model.pvalues.values):
        sig = "***" if pval < 0.001 else "**" if pval < 0.01 else "*" if pval < 0.05 else ""
        print(f"  {name:20s}: {coef:8.4f} (p={pval:.4f}) {sig}")
    print()

except Exception as e:
    print(f"IPW estimation failed: {e}")
    df["ipw_weight"] = np.nan

# ── 8. Diagnostics ──────────────────────────────────────────────────────────
print("=" * 70)
print("DIAGNOSTICS")
print("=" * 70)

# Key variable distributions (main sample)
main = df[df["in_main_sample"] == 1]
print("\nKey Variables (Main Sample):")
for var in ["ln_price_per_oz", "ABV_pct", "ABV_c", "ln_total_oz",
            "untappd_rating", "visual_appeal_z"]:
    if var in main.columns:
        s = main[var].dropna()
        print(f"  {var:20s}: N={len(s):5d}, mean={s.mean():8.4f}, "
              f"sd={s.std():7.4f}, min={s.min():8.4f}, max={s.max():8.4f}")

# Correlation matrix (key regression variables)
print("\nCorrelation Matrix (Main Sample, key vars):")
corr_vars = ["ln_price_per_oz", "ABV_c", "ln_total_oz", "untappd_rating"]
corr_mat = main[corr_vars].corr()
print(corr_mat.round(3).to_string())
print()

# DV: unique values check
n_unique_dv = df["ln_price_per_oz"].nunique()
n_unique_price = df["price_per_oz"].nunique()
print(f"DV discreteness: {n_unique_dv} unique ln(price_per_oz) values, "
      f"{n_unique_price} unique price_per_oz values")

# VIF pre-check (main sample, Cols 1-4 variables)
print("\nVIF Pre-Check (Cols 1-4 variables, main sample):")
vif_vars = ["ABV_c", "ln_total_oz", "is_hazy", "is_imperial", "is_session",
            "untappd_rating", "is_regional", "is_large"]
vif_X = main[vif_vars].dropna()
vif_X_const = sm.add_constant(vif_X)
from statsmodels.stats.outliers_influence import variance_inflation_factor
for i, name in enumerate(vif_X_const.columns):
    if name == "const":
        continue
    vif_val = variance_inflation_factor(vif_X_const.values, i)
    flag = " ⚠️" if vif_val > 5 else ""
    print(f"  {name:20s}: VIF = {vif_val:.2f}{flag}")

# Gate check: ln(total_oz) coefficient in bivariate regression
print("\n" + "=" * 70)
print("GATE CHECK: ln(total_oz) bivariate regression")
print("=" * 70)
gate_sample = main[["ln_price_per_oz", "ln_total_oz"]].dropna()
X_gate = sm.add_constant(gate_sample["ln_total_oz"])
y_gate = gate_sample["ln_price_per_oz"]
gate_model = sm.OLS(y_gate, X_gate).fit(cov_type="HC1")
ln_vol_coef = gate_model.params["ln_total_oz"]
ln_vol_se = gate_model.bse["ln_total_oz"]
ln_vol_pval = gate_model.pvalues["ln_total_oz"]
print(f"  ln(total_oz) coefficient: {ln_vol_coef:.4f} (SE={ln_vol_se:.4f}, p={ln_vol_pval:.6f})")
print(f"  Expected ≈ -0.40 (volume elasticity ≈ 0.60)")
print(f"  {'✅ PASS' if -0.50 < ln_vol_coef < -0.30 else '⚠️ UNEXPECTED'}: "
      f"coefficient {'is' if -0.50 < ln_vol_coef < -0.30 else 'is NOT'} in expected range [-0.50, -0.30]")
print(f"  R² = {gate_model.rsquared:.4f}")

# Gate check: confirm division bias elimination
print("\n" + "=" * 70)
print("GATE CHECK: Division bias elimination")
print("=" * 70)
# With ln(total_oz), regressing ln(price_per_oz) vs ln(price) should give same other coefs
gate2 = main[["ln_price_per_oz", "ABV_c", "ln_total_oz"]].dropna()
gate2["ln_price"] = gate2["ln_price_per_oz"] + gate2["ln_total_oz"]  # ln(P) = ln(P/V) + ln(V)

X_ppo = sm.add_constant(gate2[["ABV_c", "ln_total_oz"]])
y_ppo = gate2["ln_price_per_oz"]
m_ppo = sm.OLS(y_ppo, X_ppo).fit(cov_type="HC1")

X_price = sm.add_constant(gate2[["ABV_c", "ln_total_oz"]])
y_price = gate2["ln_price"]
m_price = sm.OLS(y_price, X_price).fit(cov_type="HC1")

print(f"  ABV_c coefficient (DV=ln(ppo)):   {m_ppo.params['ABV_c']:.6f}")
print(f"  ABV_c coefficient (DV=ln(price)): {m_price.params['ABV_c']:.6f}")
print(f"  Difference: {abs(m_ppo.params['ABV_c'] - m_price.params['ABV_c']):.8f}")
print(f"  {'✅ PASS' if abs(m_ppo.params['ABV_c'] - m_price.params['ABV_c']) < 0.0001 else '⚠️ FAIL'}: "
      f"coefficients {'match' if abs(m_ppo.params['ABV_c'] - m_price.params['ABV_c']) < 0.0001 else 'DIFFER'}")

# ── 9. Save ─────────────────────────────────────────────────────────────────
df.to_csv(OUTPUT_PATH, index=False)
print(f"\n{'=' * 70}")
print(f"Saved: {OUTPUT_PATH}")
print(f"  {len(df)} rows × {len(df.columns)} columns")
print(f"  New columns: ln_total_oz, ABV_c, is_hazy, is_imperial, is_session, "
      f"is_regional, is_large, is_micro, ABV_c_x_hazy, design_z_x_micro, "
      f"in_main_sample, in_design_sample, in_ibu_sample, ipw_weight, ipa_substyle_merged")
print(f"{'=' * 70}")

# Final column list
print(f"\nAll columns ({len(df.columns)}):")
for i, col in enumerate(df.columns):
    print(f"  {i:2d}. {col}")
