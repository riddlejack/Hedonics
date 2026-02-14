"""
robustness_checks.py — Pre-registered Robustness Checks for IPA Hedonic Pricing
================================================================================
Runs R1-R17 robustness checks against the main regression specifications.
Loads regression results from Task 1 for comparison.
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

# ---------------------------------------------------------------------------
# Load data and main results
# ---------------------------------------------------------------------------
df = pd.read_csv(DATA)
print(f"Loaded {len(df)} rows × {df.shape[1]} columns")

with open(OUT_DIR / "regression_results.json") as f:
    main_results = json.load(f)

with open(OUT_DIR / "regression_models.pkl", "rb") as f:
    main_models = pickle.load(f)

DV = "ln_price_per_oz"

robustness = {}


def run_ols(y, X, cov_type="HC1", **fit_kwargs):
    """Fit OLS with constant and return model."""
    X_c = sm.add_constant(X)
    return sm.OLS(y, X_c).fit(cov_type=cov_type, **fit_kwargs)


def run_wls(y, X, weights, cov_type="HC1"):
    """Fit WLS with constant and return model."""
    X_c = sm.add_constant(X)
    return sm.WLS(y, X_c, weights=weights).fit(cov_type=cov_type)


def model_summary(model, label=""):
    """Print a concise model summary."""
    print(f"  N={model.nobs:.0f}  R²={model.rsquared:.4f}  Adj R²={model.rsquared_adj:.4f}")
    for var in model.params.index:
        coef = model.params[var]
        se = model.bse[var]
        pval = model.pvalues[var]
        stars = "***" if pval < 0.01 else "**" if pval < 0.05 else "*" if pval < 0.1 else ""
        print(f"    {var:<24} {coef:>10.5f} ({se:.5f}) {stars}")
    return


def model_to_dict(model):
    """Convert model to serializable dict."""
    coefficients = {}
    for var in model.params.index:
        ci = model.conf_int().loc[var]
        coefficients[var] = {
            "coef": float(model.params[var]),
            "se": float(model.bse[var]),
            "pval": float(model.pvalues[var]),
            "ci_low": float(ci[0]),
            "ci_high": float(ci[1]),
        }
    return {
        "n": int(model.nobs),
        "r2": float(model.rsquared),
        "r2_adj": float(model.rsquared_adj),
        "f_stat": float(model.fvalue),
        "f_pval": float(model.f_pvalue),
        "coefficients": coefficients,
    }


def coef_comparison(main_coefs, robust_coefs, label):
    """Print coefficient comparison between main and robustness check."""
    all_vars = set(list(main_coefs.keys()) + list(robust_coefs.keys()))
    all_vars.discard("const")
    print(f"\n  Coefficient comparison ({label}):")
    print(f"  {'Variable':<24} {'Main':>10} {'Robust':>10} {'Diff':>10} {'%Change':>10}")
    print(f"  {'-'*64}")
    for var in sorted(all_vars):
        m = main_coefs.get(var, {}).get("coef", np.nan)
        r = robust_coefs.get(var, {}).get("coef", np.nan)
        diff = r - m if not (np.isnan(m) or np.isnan(r)) else np.nan
        pct = (diff / abs(m) * 100) if (not np.isnan(diff) and abs(m) > 1e-10) else np.nan
        pct_str = f"{pct:.1f}%" if not np.isnan(pct) else "N/A"
        print(f"  {var:<24} {m:>10.5f} {r:>10.5f} {diff:>10.5f} {pct_str:>10}")


# ---------------------------------------------------------------------------
# Specification variable lists (reused across checks)
# ---------------------------------------------------------------------------
VARS_COL1 = ["ABV_c", "ln_total_oz"]
VARS_COL2 = VARS_COL1 + ["is_hazy", "is_imperial", "is_session"]
VARS_COL3 = VARS_COL2 + ["untappd_rating"]
VARS_COL4 = VARS_COL3 + ["is_regional", "is_large"]
VARS_COL5 = VARS_COL4 + ["visual_appeal_z"]
VARS_COL6 = VARS_COL5 + ["ABV_c_x_hazy", "design_z_x_micro"]


# ===========================================================================
# R1: Subsample stability — Re-run Cols 1-4 on design subsample
# ===========================================================================
print(f"\n{'='*70}")
print("  R1: SUBSAMPLE STABILITY (Cols 1-4 on design subsample)")
print(f"{'='*70}")

r1 = {}
mask_design = df["in_design_sample"] == 1

for col_name, var_list, main_col in [
    ("col1", VARS_COL1, "col1"),
    ("col2", VARS_COL2, "col2"),
    ("col3", VARS_COL3, "col3"),
    ("col4", VARS_COL4, "col4"),
]:
    sub = df.loc[mask_design, [DV] + var_list].dropna()
    model = run_ols(sub[DV], sub[var_list])
    print(f"\n  {col_name} on design subsample:")
    model_summary(model)
    r1[col_name] = model_to_dict(model)
    coef_comparison(main_results[main_col]["coefficients"], r1[col_name]["coefficients"],
                    f"{col_name} main→design")

robustness["R1_subsample_stability"] = r1


# ===========================================================================
# R2: IPW-weighted Cols 5-6
# ===========================================================================
print(f"\n{'='*70}")
print("  R2: IPW-WEIGHTED (Cols 5-6)")
print(f"{'='*70}")

r2 = {}

for col_name, var_list, main_col in [
    ("col5", VARS_COL5, "col5"),
    ("col6", VARS_COL6, "col6"),
]:
    sub = df.loc[mask_design, [DV] + var_list + ["ipw_weight"]].dropna()
    model = run_wls(sub[DV], sub[var_list], weights=sub["ipw_weight"])
    print(f"\n  {col_name} IPW-weighted:")
    model_summary(model)
    r2[col_name] = model_to_dict(model)
    coef_comparison(main_results[main_col]["coefficients"], r2[col_name]["coefficients"],
                    f"{col_name} OLS→IPW")

robustness["R2_ipw_weighted"] = r2


# ===========================================================================
# R3: IBU subsample — Add IBU to Col 4 spec
# ===========================================================================
print(f"\n{'='*70}")
print("  R3: IBU SUBSAMPLE (Col 4 + IBU)")
print(f"{'='*70}")

mask_ibu = df["in_ibu_sample"] == 1
ibu_vars = VARS_COL4 + ["IBU"]
sub = df.loc[mask_ibu, [DV] + ibu_vars].dropna()
model_ibu = run_ols(sub[DV], sub[ibu_vars])
print(f"\n  Col 4 + IBU on IBU subsample (N={model_ibu.nobs:.0f}):")
model_summary(model_ibu)

# Also run Col 4 without IBU on same subsample for comparison
sub_no_ibu = df.loc[mask_ibu, [DV] + VARS_COL4].dropna()
model_col4_ibu_sample = run_ols(sub_no_ibu[DV], sub_no_ibu[VARS_COL4])
print(f"\n  Col 4 (no IBU) on same IBU subsample (N={model_col4_ibu_sample.nobs:.0f}):")
model_summary(model_col4_ibu_sample)

robustness["R3_ibu_subsample"] = {
    "with_ibu": model_to_dict(model_ibu),
    "without_ibu_same_sample": model_to_dict(model_col4_ibu_sample),
}


# ===========================================================================
# R4: Cluster-robust SEs on price_per_oz
# ===========================================================================
print(f"\n{'='*70}")
print("  R4: CLUSTER-ROBUST SEs ON PRICE_PER_OZ (Col 6)")
print(f"{'='*70}")

sub = df.loc[mask_design, [DV] + VARS_COL6 + ["price_per_oz"]].dropna()
X_c = sm.add_constant(sub[VARS_COL6])
model_cluster_price = sm.OLS(sub[DV], X_c).fit(
    cov_type="cluster", cov_kwds={"groups": sub["price_per_oz"].values}
)
print(f"\n  Col 6 clustered on price_per_oz:")
model_summary(model_cluster_price)

# SE inflation
print(f"\n  SE inflation (clustered / HC1):")
main_col6 = main_results["col6"]["coefficients"]
for var in model_cluster_price.params.index:
    if var == "const":
        continue
    se_hc1 = main_col6[var]["se"]
    se_cluster = float(model_cluster_price.bse[var])
    ratio = se_cluster / se_hc1
    print(f"    {var:<24} HC1={se_hc1:.5f}  Cluster={se_cluster:.5f}  Ratio={ratio:.2f}x")

robustness["R4_cluster_price"] = model_to_dict(model_cluster_price)


# ===========================================================================
# R5: Brewery-clustered SEs
# ===========================================================================
print(f"\n{'='*70}")
print("  R5: BREWERY-CLUSTERED SEs (Col 6)")
print(f"{'='*70}")

sub = df.loc[mask_design, [DV] + VARS_COL6 + ["brewery"]].dropna()
X_c = sm.add_constant(sub[VARS_COL6])
model_cluster_brewery = sm.OLS(sub[DV], X_c).fit(
    cov_type="cluster", cov_kwds={"groups": sub["brewery"].values}
)
print(f"\n  Col 6 clustered on brewery:")
model_summary(model_cluster_brewery)

print(f"\n  SE inflation (brewery-clustered / HC1):")
for var in model_cluster_brewery.params.index:
    if var == "const":
        continue
    se_hc1 = main_col6[var]["se"]
    se_cluster = float(model_cluster_brewery.bse[var])
    ratio = se_cluster / se_hc1
    print(f"    {var:<24} HC1={se_hc1:.5f}  Cluster={se_cluster:.5f}  Ratio={ratio:.2f}x")

robustness["R5_cluster_brewery"] = model_to_dict(model_cluster_brewery)


# ===========================================================================
# R6: HC3 SEs
# ===========================================================================
print(f"\n{'='*70}")
print("  R6: HC3 ROBUST SEs (Col 6)")
print(f"{'='*70}")

sub = df.loc[mask_design, [DV] + VARS_COL6].dropna()
X_c = sm.add_constant(sub[VARS_COL6])
model_hc3 = sm.OLS(sub[DV], X_c).fit(cov_type="HC3")
print(f"\n  Col 6 with HC3:")
model_summary(model_hc3)

print(f"\n  SE inflation (HC3 / HC1):")
for var in model_hc3.params.index:
    if var == "const":
        continue
    se_hc1 = main_col6[var]["se"]
    se_hc3 = float(model_hc3.bse[var])
    ratio = se_hc3 / se_hc1
    print(f"    {var:<24} HC1={se_hc1:.5f}  HC3={se_hc3:.5f}  Ratio={ratio:.2f}x")

robustness["R6_hc3"] = model_to_dict(model_hc3)


# ===========================================================================
# R7: Drop influential observations (Cook's D > 4/N)
# ===========================================================================
print(f"\n{'='*70}")
print("  R7: DROP INFLUENTIAL (Cook's D > 4/N, Col 6)")
print(f"{'='*70}")

sub = df.loc[mask_design, [DV] + VARS_COL6].dropna()
X_c = sm.add_constant(sub[VARS_COL6])
model_full = sm.OLS(sub[DV], X_c).fit()
influence = model_full.get_influence()
cooks_d = influence.cooks_distance[0]
n = len(cooks_d)
threshold = 4 / n
keep_mask = cooks_d <= threshold
n_dropped = int(np.sum(~keep_mask))
print(f"  Dropping {n_dropped} obs with Cook's D > {threshold:.5f}")

y_trimmed = sub[DV].values[keep_mask]
X_trimmed = X_c.values[keep_mask]
col_names = X_c.columns.tolist()
X_trimmed_df = pd.DataFrame(X_trimmed, columns=col_names)

model_trimmed = sm.OLS(y_trimmed, X_trimmed_df).fit(cov_type="HC1")
print(f"\n  Col 6 without influential obs:")
model_summary(model_trimmed)
coef_comparison(main_results["col6"]["coefficients"],
                model_to_dict(model_trimmed)["coefficients"], "Col 6 full→trimmed")

robustness["R7_drop_influential"] = {
    "n_dropped": n_dropped,
    "threshold": float(threshold),
    **model_to_dict(model_trimmed),
}


# ===========================================================================
# R8: Reliability-adjusted visual_appeal_z
# ===========================================================================
print(f"\n{'='*70}")
print("  R8: RELIABILITY-ADJUSTED DESIGN COEFFICIENT")
print(f"{'='*70}")

col5_design_coef = main_results["col5"]["coefficients"]["visual_appeal_z"]["coef"]
col5_design_se = main_results["col5"]["coefficients"]["visual_appeal_z"]["se"]
reliability = 0.557
adjusted_coef = col5_design_coef / reliability
adjusted_se = col5_design_se / reliability  # Delta method approximation

print(f"  Raw visual_appeal_z coef (Col 5): {col5_design_coef:.5f} (SE={col5_design_se:.5f})")
print(f"  Test-retest reliability: {reliability}")
print(f"  Reliability-adjusted coef: {adjusted_coef:.5f} (SE≈{adjusted_se:.5f})")
print(f"  Interpretation: A 1-SD increase in TRUE design quality is associated with")
print(f"                  a {adjusted_coef*100:.2f}% change in price per oz")

robustness["R8_reliability_adjusted"] = {
    "raw_coef": float(col5_design_coef),
    "raw_se": float(col5_design_se),
    "reliability": reliability,
    "adjusted_coef": float(adjusted_coef),
    "adjusted_se": float(adjusted_se),
}


# ===========================================================================
# R9: PC1 design replacing visual_appeal_z in Col 5
# ===========================================================================
print(f"\n{'='*70}")
print("  R9: PC1 DESIGN (replacing visual_appeal_z in Col 5)")
print(f"{'='*70}")

vars_pc1 = [v if v != "visual_appeal_z" else "pc1_design" for v in VARS_COL5]
sub = df.loc[mask_design, [DV] + vars_pc1].dropna()
model_pc1 = run_ols(sub[DV], sub[vars_pc1])
print(f"\n  Col 5 with pc1_design:")
model_summary(model_pc1)

robustness["R9_pc1_design"] = model_to_dict(model_pc1)


# ===========================================================================
# R10: Premiumness alone as design variable
# ===========================================================================
print(f"\n{'='*70}")
print("  R10: PREMIUMNESS (z-scored) ALONE (replacing visual_appeal_z in Col 5)")
print(f"{'='*70}")

# Z-score premiumness
df["premiumness_z"] = np.nan
mask_has_prem = df["premiumness"].notna()
df.loc[mask_has_prem, "premiumness_z"] = (
    (df.loc[mask_has_prem, "premiumness"] - df.loc[mask_has_prem, "premiumness"].mean())
    / df.loc[mask_has_prem, "premiumness"].std()
)

vars_prem = [v if v != "visual_appeal_z" else "premiumness_z" for v in VARS_COL5]
sub = df.loc[mask_design, [DV] + vars_prem].dropna()
model_prem = run_ols(sub[DV], sub[vars_prem])
print(f"\n  Col 5 with premiumness_z:")
model_summary(model_prem)

robustness["R10_premiumness"] = model_to_dict(model_prem)


# ===========================================================================
# R11: All 8 design dimensions simultaneously
# ===========================================================================
print(f"\n{'='*70}")
print("  R11: ALL 8 DESIGN DIMENSIONS (z-scored)")
print(f"{'='*70}")

design_dims = ["color_harmony", "typography", "artwork", "premiumness",
               "modernity", "complexity", "brand_identity", "professional_polish"]

# Z-score each
for dim in design_dims:
    z_col = f"{dim}_z"
    mask_has = df[dim].notna()
    df[z_col] = np.nan
    df.loc[mask_has, z_col] = (
        (df.loc[mask_has, dim] - df.loc[mask_has, dim].mean()) / df.loc[mask_has, dim].std()
    )

z_dims = [f"{d}_z" for d in design_dims]
vars_all_design = [v for v in VARS_COL4] + z_dims

sub = df.loc[mask_design, [DV] + vars_all_design].dropna()
model_all_design = run_ols(sub[DV], sub[vars_all_design])
print(f"\n  Col 5 with all 8 design dimensions:")
model_summary(model_all_design)

# Check VIF for design dims
X_c = sm.add_constant(sub[vars_all_design])
cols_no_const = [c for c in X_c.columns if c != "const"]
X_nc = X_c[cols_no_const].values
print(f"\n  VIF for design dimensions:")
for i, col in enumerate(cols_no_const):
    if col in z_dims:
        vif_val = variance_inflation_factor(X_nc, i)
        print(f"    {col:<24} VIF={vif_val:.2f}")

robustness["R11_all_design_dims"] = model_to_dict(model_all_design)


# ===========================================================================
# R12: Brand FE (breweries with 5+ obs)
# ===========================================================================
print(f"\n{'='*70}")
print("  R12: BRAND FIXED EFFECTS (replacing brewery size)")
print(f"{'='*70}")

mask_main = df["in_main_sample"] == 1
sub = df.loc[mask_main].copy()

# Identify breweries with 5+ obs
brewery_counts = sub["brewery"].value_counts()
fe_breweries = brewery_counts[brewery_counts >= 5].index.tolist()
print(f"  Breweries with 5+ obs: {len(fe_breweries)} (of {sub['brewery'].nunique()} total)")
print(f"  Obs covered by FE breweries: {sub[sub['brewery'].isin(fe_breweries)].shape[0]} of {len(sub)}")

# Create dummies — need to drop one as reference
sub["brewery_fe"] = sub["brewery"].where(sub["brewery"].isin(fe_breweries), "Other")
fe_dummies = pd.get_dummies(sub["brewery_fe"], prefix="brew", drop_first=True).astype(float)

# Col 4 vars minus brewery size + FE dummies
vars_no_brewery = [v for v in VARS_COL3]  # Col 3 vars (no brewery size)
sub_fe = pd.concat([sub[[DV] + vars_no_brewery].reset_index(drop=True),
                     fe_dummies.reset_index(drop=True)], axis=1).dropna()

y_fe = sub_fe[DV].astype(float)
X_fe_vars = vars_no_brewery + fe_dummies.columns.tolist()
X_fe = sm.add_constant(sub_fe[X_fe_vars].astype(float))
model_fe = sm.OLS(y_fe, X_fe).fit(cov_type="HC1")

print(f"\n  Brand FE model:")
print(f"  N={model_fe.nobs:.0f}  R²={model_fe.rsquared:.4f}  Adj R²={model_fe.rsquared_adj:.4f}")
print(f"  Brand FE added {len(fe_dummies.columns)} dummies")

# Print just the main variables (not all FE dummies)
print(f"\n  Main variable coefficients:")
for var in vars_no_brewery + ["const"]:
    if var in model_fe.params.index:
        coef = model_fe.params[var]
        se = model_fe.bse[var]
        pval = model_fe.pvalues[var]
        stars = "***" if pval < 0.01 else "**" if pval < 0.05 else "*" if pval < 0.1 else ""
        print(f"    {var:<24} {coef:>10.5f} ({se:.5f}) {stars}")

# Compare R² to Col 4
r2_improvement = model_fe.rsquared_adj - main_results["col4"]["r2_adj"]
print(f"\n  Adj R² improvement vs Col 4: {r2_improvement:.4f} ({r2_improvement/main_results['col4']['r2_adj']*100:.1f}%)")

# Save only main coefficients to avoid huge JSON
main_coefs_fe = {}
for var in list(vars_no_brewery) + ["const"]:
    if var in model_fe.params.index:
        ci = model_fe.conf_int().loc[var]
        main_coefs_fe[var] = {
            "coef": float(model_fe.params[var]),
            "se": float(model_fe.bse[var]),
            "pval": float(model_fe.pvalues[var]),
            "ci_low": float(ci[0]),
            "ci_high": float(ci[1]),
        }

robustness["R12_brand_fe"] = {
    "n": int(model_fe.nobs),
    "r2": float(model_fe.rsquared),
    "r2_adj": float(model_fe.rsquared_adj),
    "n_brand_dummies": len(fe_dummies.columns),
    "n_fe_breweries": len(fe_breweries),
    "main_coefficients": main_coefs_fe,
}


# ===========================================================================
# R13: 4-packs only (in design sample)
# ===========================================================================
print(f"\n{'='*70}")
print("  R13: 4-PACKS ONLY (Col 5 on 4-pack & design sample)")
print(f"{'='*70}")

mask_4pack = (df["pack_type"] == "4-pack") & mask_design
sub = df.loc[mask_4pack, [DV] + VARS_COL5].dropna()
model_4pack = run_ols(sub[DV], sub[VARS_COL5])
print(f"\n  Col 5 on 4-packs only:")
model_summary(model_4pack)
coef_comparison(main_results["col5"]["coefficients"],
                model_to_dict(model_4pack)["coefficients"], "Col 5 all→4pack")

robustness["R13_4packs_only"] = model_to_dict(model_4pack)


# ===========================================================================
# R14: ABV² quadratic
# ===========================================================================
print(f"\n{'='*70}")
print("  R14: ABV QUADRATIC (Col 4 + ABV_c²)")
print(f"{'='*70}")

df["ABV_c_sq"] = df["ABV_c"] ** 2
mask_main = df["in_main_sample"] == 1
vars_quad = VARS_COL4 + ["ABV_c_sq"]
sub = df.loc[mask_main, [DV] + vars_quad].dropna()
model_quad = run_ols(sub[DV], sub[vars_quad])
print(f"\n  Col 4 + ABV_c²:")
model_summary(model_quad)

# Is ABV_c_sq significant?
abv_sq_pval = float(model_quad.pvalues["ABV_c_sq"])
print(f"\n  ABV_c² p-value: {abv_sq_pval:.4f} — {'SIGNIFICANT' if abv_sq_pval < 0.05 else 'NOT SIGNIFICANT'}")

robustness["R14_abv_quadratic"] = model_to_dict(model_quad)


# ===========================================================================
# R15: Pack_type dummies replacing ln_total_oz
# ===========================================================================
print(f"\n{'='*70}")
print("  R15: PACK_TYPE DUMMIES (replacing ln_total_oz in Col 4)")
print(f"{'='*70}")

mask_main = df["in_main_sample"] == 1
pack_dummies = pd.get_dummies(df.loc[mask_main, "pack_type"], prefix="pack", drop_first=True).astype(float)

vars_no_lnoz = [v for v in VARS_COL4 if v != "ln_total_oz"]
sub = pd.concat([df.loc[mask_main, [DV] + vars_no_lnoz].reset_index(drop=True),
                  pack_dummies.reset_index(drop=True)], axis=1).dropna()

y_pack = sub[DV].astype(float)
X_pack_vars = vars_no_lnoz + pack_dummies.columns.tolist()
X_pack = sm.add_constant(sub[X_pack_vars].astype(float))
model_pack = sm.OLS(y_pack, X_pack).fit(cov_type="HC1")

print(f"\n  Col 4 with pack_type dummies:")
model_summary(model_pack)

robustness["R15_pack_type_dummies"] = model_to_dict(model_pack)


# ===========================================================================
# R16: ln(price) as DV with ln_total_oz freely estimated
# ===========================================================================
print(f"\n{'='*70}")
print("  R16: ln(PRICE) AS DV with ln_total_oz FREELY ESTIMATED")
print(f"{'='*70}")

df["ln_price"] = np.log(df["price"])
mask_main = df["in_main_sample"] == 1

# Same Col 4 vars
sub = df.loc[mask_main, ["ln_price"] + VARS_COL4].dropna()
model_lnprice = run_ols(sub["ln_price"], sub[VARS_COL4])
print(f"\n  ln(price) as DV, Col 4 vars:")
model_summary(model_lnprice)

# Check if ln_total_oz ≈ 1 - β means consumers pay proportionally for volume
lnoz_coef = float(model_lnprice.params["ln_total_oz"])
print(f"\n  ln_total_oz coefficient: {lnoz_coef:.5f}")
print(f"  If =1.0: price proportional to volume (no discount)")
print(f"  Col 4 (ln(price/oz) DV): {main_results['col4']['coefficients']['ln_total_oz']['coef']:.5f}")
print(f"  Expected: ln(price) coef = 1 + ln(price/oz) coef = {1 + main_results['col4']['coefficients']['ln_total_oz']['coef']:.5f}")
print(f"  Actual: {lnoz_coef:.5f}")

# Compare ABV_c coefficients
print(f"\n  ABV_c comparison:")
print(f"    Col 4 (ln_price_per_oz DV): {main_results['col4']['coefficients']['ABV_c']['coef']:.5f}")
print(f"    This model (ln_price DV):   {float(model_lnprice.params['ABV_c']):.5f}")

robustness["R16_ln_price_dv"] = model_to_dict(model_lnprice)


# ===========================================================================
# R17: Fruit-Infused retained
# ===========================================================================
print(f"\n{'='*70}")
print("  R17: FRUIT-INFUSED RETAINED (Col 4 + is_fruit_infused)")
print(f"{'='*70}")

df["is_fruit_infused"] = (df["ipa_substyle"] == "Fruit-Infused").astype(int)
mask_main = df["in_main_sample"] == 1

vars_fruit = VARS_COL4 + ["is_fruit_infused"]
sub = df.loc[mask_main, [DV] + vars_fruit].dropna()
model_fruit = run_ols(sub[DV], sub[vars_fruit])
print(f"\n  Col 4 + is_fruit_infused:")
model_summary(model_fruit)

fruit_coef = float(model_fruit.params["is_fruit_infused"])
fruit_pval = float(model_fruit.pvalues["is_fruit_infused"])
print(f"\n  is_fruit_infused: coef={fruit_coef:.5f}, p={fruit_pval:.4f}")
print(f"  N fruit-infused in sample: {sub['is_fruit_infused'].sum()}")

robustness["R17_fruit_infused"] = model_to_dict(model_fruit)


# ===========================================================================
# Summary
# ===========================================================================
print(f"\n{'='*70}")
print("  ROBUSTNESS CHECK SUMMARY")
print(f"{'='*70}")

checks = [
    ("R1", "Subsample stability", "Cols 1-4 on design sample"),
    ("R2", "IPW-weighted", "Cols 5-6 with inverse probability weights"),
    ("R3", "IBU subsample", "Col 4 + IBU on IBU subsample"),
    ("R4", "Cluster-robust (price)", "Col 6 clustered on price_per_oz"),
    ("R5", "Cluster-robust (brewery)", "Col 6 clustered on brewery"),
    ("R6", "HC3 SEs", "Col 6 with HC3 robust SEs"),
    ("R7", "Drop influential", f"Col 6 dropping {robustness['R7_drop_influential']['n_dropped']} influential obs"),
    ("R8", "Reliability-adjusted", f"Design coef / 0.557 = {robustness['R8_reliability_adjusted']['adjusted_coef']:.5f}"),
    ("R9", "PC1 design", "Col 5 with pc1_design instead of visual_appeal_z"),
    ("R10", "Premiumness only", "Col 5 with premiumness_z instead of visual_appeal_z"),
    ("R11", "All 8 dimensions", "Col 5 with all 8 z-scored design dimensions"),
    ("R12", "Brand FE", f"Col 4 with {robustness['R12_brand_fe']['n_brand_dummies']} brand dummies (R²={robustness['R12_brand_fe']['r2_adj']:.4f})"),
    ("R13", "4-packs only", f"Col 5 on 4-packs (N={robustness['R13_4packs_only']['n']})"),
    ("R14", "ABV quadratic", f"ABV² p={robustness['R14_abv_quadratic']['coefficients']['ABV_c_sq']['pval']:.4f}"),
    ("R15", "Pack type dummies", "Col 4 with pack dummies instead of ln_total_oz"),
    ("R16", "ln(price) DV", f"ln(total_oz) coef = {robustness['R16_ln_price_dv']['coefficients']['ln_total_oz']['coef']:.4f}"),
    ("R17", "Fruit-infused", f"Fruit coef={robustness['R17_fruit_infused']['coefficients']['is_fruit_infused']['coef']:.4f}, p={robustness['R17_fruit_infused']['coefficients']['is_fruit_infused']['pval']:.4f}"),
]

for check_id, name, detail in checks:
    print(f"  {check_id}: {name:<25} {detail}")

# ---------------------------------------------------------------------------
# Save
# ---------------------------------------------------------------------------
with open(OUT_DIR / "robustness_results.json", "w") as f:
    json.dump(robustness, f, indent=2, default=str)
print(f"\nSaved: {OUT_DIR / 'robustness_results.json'}")

print("\n*** Task 2 complete: robustness_checks.py ***")
