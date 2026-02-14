"""
Generate publication-quality figures for IPA Hedonic Pricing regression.

Figures produced:
  1. R² progression bar chart (6 columns)
  2. Coefficient plot with 95% CI (Cols 4, 5, 6)
  3. Partial regression (added-variable) plot for visual_appeal_z in Col 5
  4. Residual diagnostics panel for Col 6
  5. LASSO variable importance (when prediction_results available)

Reads from:
  - data/processed/ipa_regression_ready.csv
  - output/regression_results.json
  - output/prediction_results.json (optional)

Outputs to:
  - output/figures/fig1_r2_progression.png
  - output/figures/fig2_coefficient_plot.png
  - output/figures/fig3_partial_regression_design.png
  - output/figures/fig4_residual_diagnostics.png
  - output/figures/fig5_lasso_importance.png (when available)
"""

import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import scipy.stats as stats
import statsmodels.api as sm

# ── Paths ─────────────────────────────────────────────────────────────────
PROJECT = Path(__file__).resolve().parent.parent.parent
DATA = PROJECT / "data" / "processed" / "ipa_regression_ready.csv"
REG_RESULTS = PROJECT / "output" / "regression_results.json"
PRED_RESULTS = PROJECT / "output" / "prediction_results.json"
OUT_FIGS = PROJECT / "output" / "figures"
OUT_FIGS.mkdir(parents=True, exist_ok=True)

# ── Style ─────────────────────────────────────────────────────────────────
plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "font.family": "serif",
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.1,
})

BLUE = "#2166ac"
RED = "#b2182b"
GREY = "#636363"
COLORS_6 = ["#d1e5f0", "#92c5de", "#4393c3", "#2166ac", "#b2182b", "#67001f"]


# ═══════════════════════════════════════════════════════════════════════════
# Figure 1: R² Progression
# ═══════════════════════════════════════════════════════════════════════════

def fig1_r2_progression(results: dict) -> None:
    cols = ["col1", "col2", "col3", "col4", "col5", "col6"]
    labels = ["(1)\nABV +\nVolume", "(2)\n+ Sub-\nstyles", "(3)\n+ Rating",
              "(4)\n+ Brewery\nSize", "(5)\n+ Design", "(6)\n+ Inter-\nactions"]
    adj_r2 = [results[c]["r2_adj"] for c in cols]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    bars = ax.bar(range(len(cols)), adj_r2, color=COLORS_6, edgecolor="white", linewidth=0.8, width=0.7)

    for bar, val in zip(bars, adj_r2):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.008,
                f"{val:.3f}", ha="center", va="bottom", fontsize=10, fontweight="bold")

    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("Adjusted $R^2$")
    ax.set_title("Model Fit Progression: Adjusted $R^2$ by Specification")
    ax.set_ylim(0, max(adj_r2) * 1.15)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Annotate sample change
    ax.axvline(x=3.5, color=GREY, linestyle="--", linewidth=0.8, alpha=0.6)
    ax.text(3.5, max(adj_r2) * 1.08, "Sample change\n(N: 1,387 $\\to$ 748)",
            ha="center", va="bottom", fontsize=8, color=GREY, style="italic")

    plt.tight_layout()
    path = OUT_FIGS / "fig1_r2_progression.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"  Saved: {path}")


# ═══════════════════════════════════════════════════════════════════════════
# Figure 2: Coefficient Plot with 95% CI
# ═══════════════════════════════════════════════════════════════════════════

def fig2_coefficient_plot(results: dict) -> None:
    cols_to_plot = ["col4", "col5", "col6"]
    col_labels = ["(4) + Brewery Size", "(5) + Design", "(6) + Interactions"]
    col_colors = ["#4393c3", "#b2182b", "#67001f"]

    # Variables to show (excluding intercept, ln_total_oz which has different scale)
    vars_to_plot = [
        ("ABV_c", "ABV (%, centered)"),
        ("is_hazy", "Hazy/NEIPA"),
        ("is_imperial", "Imperial/Double"),
        ("is_session", "Session"),
        ("untappd_rating", "Untappd Rating"),
        ("is_regional", "Regional Brewery"),
        ("is_large", "Large Brewery"),
        ("visual_appeal_z", "Visual Appeal (z)"),
        ("ABV_c_x_hazy", "ABV x Hazy"),
        ("design_z_x_micro", "Design x Micro"),
    ]

    fig, ax = plt.subplots(figsize=(8, 7))

    n_vars = len(vars_to_plot)
    n_cols = len(cols_to_plot)
    offsets = np.linspace(-0.2, 0.2, n_cols)

    y_positions = list(range(n_vars))
    y_labels = [label for _, label in vars_to_plot]

    for ci, (col, col_label, color) in enumerate(zip(cols_to_plot, col_labels, col_colors)):
        coeffs = results[col]["coefficients"]
        for vi, (var, _) in enumerate(vars_to_plot):
            if var in coeffs:
                c = coeffs[var]
                coef = c["coef"]
                ci_low = c["ci_low"]
                ci_high = c["ci_high"]
                y = vi + offsets[ci]
                ax.plot(coef, y, "o", color=color, markersize=6, zorder=5)
                ax.plot([ci_low, ci_high], [y, y], "-", color=color, linewidth=1.5, zorder=4)

    # Zero line
    ax.axvline(x=0, color=GREY, linestyle="-", linewidth=0.5, alpha=0.5)

    ax.set_yticks(y_positions)
    ax.set_yticklabels(y_labels)
    ax.invert_yaxis()
    ax.set_xlabel("Coefficient Estimate (95% CI)")
    ax.set_title("Coefficient Estimates with 95% Confidence Intervals")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Legend
    from matplotlib.lines import Line2D
    legend_elements = [Line2D([0], [0], marker="o", color=c, label=l, markersize=6, linewidth=1.5)
                       for c, l in zip(col_colors, col_labels)]
    ax.legend(handles=legend_elements, loc="lower right", frameon=True, framealpha=0.9)

    plt.tight_layout()
    path = OUT_FIGS / "fig2_coefficient_plot.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"  Saved: {path}")


# ═══════════════════════════════════════════════════════════════════════════
# Figure 3: Partial Regression (Added-Variable) Plot
# ═══════════════════════════════════════════════════════════════════════════

def fig3_partial_regression(df: pd.DataFrame) -> None:
    """Added-variable plot for visual_appeal_z in Col 5 specification."""

    sample = df[df["in_design_sample"] == 1].copy()

    # Col 5 variables
    y_var = "ln_price_per_oz"
    x_target = "visual_appeal_z"
    x_others = ["ABV_c", "ln_total_oz", "is_hazy", "is_imperial", "is_session",
                "untappd_rating", "is_regional", "is_large"]

    # Drop rows with NaN in any needed variable
    all_vars = [y_var, x_target] + x_others
    sample = sample.dropna(subset=all_vars)

    X_others = sm.add_constant(sample[x_others])

    # Residuals from regressing Y on others
    model_y = sm.OLS(sample[y_var], X_others).fit()
    resid_y = model_y.resid

    # Residuals from regressing x_target on others
    model_x = sm.OLS(sample[x_target], X_others).fit()
    resid_x = model_x.resid

    # OLS fit on residuals
    slope = np.polyfit(resid_x, resid_y, 1)
    fit_x = np.linspace(resid_x.min(), resid_x.max(), 100)
    fit_y = np.polyval(slope, fit_x)

    fig, ax = plt.subplots(figsize=(7, 5.5))
    ax.scatter(resid_x, resid_y, alpha=0.25, s=15, color=BLUE, edgecolors="none")
    ax.plot(fit_x, fit_y, color=RED, linewidth=2, label=f"Slope = {slope[0]:.4f}")

    ax.axhline(y=0, color=GREY, linestyle="-", linewidth=0.5, alpha=0.4)
    ax.axvline(x=0, color=GREY, linestyle="-", linewidth=0.5, alpha=0.4)

    ax.set_xlabel("Visual Appeal (z-score) | Other Covariates")
    ax.set_ylabel("ln(Price per oz) | Other Covariates")
    ax.set_title("Added-Variable Plot: Visual Appeal Score")
    ax.legend(loc="upper left", frameon=True, framealpha=0.9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Add N annotation
    ax.text(0.98, 0.02, f"N = {len(sample):,}", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=9, color=GREY)

    plt.tight_layout()
    path = OUT_FIGS / "fig3_partial_regression_design.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"  Saved: {path}")


# ═══════════════════════════════════════════════════════════════════════════
# Figure 4: Residual Diagnostics Panel (Col 6)
# ═══════════════════════════════════════════════════════════════════════════

def fig4_residual_diagnostics(df: pd.DataFrame) -> None:
    """4-panel residual diagnostics for Col 6 (full model with interactions)."""

    sample = df[df["in_design_sample"] == 1].copy()

    y_var = "ln_price_per_oz"
    x_vars = ["ABV_c", "ln_total_oz", "is_hazy", "is_imperial", "is_session",
              "untappd_rating", "is_regional", "is_large", "visual_appeal_z",
              "ABV_c_x_hazy", "design_z_x_micro"]

    all_vars = [y_var] + x_vars
    sample = sample.dropna(subset=all_vars)

    X = sm.add_constant(sample[x_vars])
    y = sample[y_var]
    model = sm.OLS(y, X).fit(cov_type="HC1")

    fitted = model.fittedvalues
    residuals = model.resid
    std_resid = residuals / residuals.std()

    # Leverage (hat matrix diagonal)
    X_arr = np.array(X, dtype=float)
    hat_matrix = X_arr @ np.linalg.solve(X_arr.T @ X_arr, X_arr.T)
    leverage = np.diag(hat_matrix)

    # Cook's distance
    k = X.shape[1]
    n = len(y)
    mse = np.sum(residuals**2) / (n - k)
    cooks_d = (std_resid**2 * leverage) / (k * (1 - leverage)**2) * (mse / mse)
    # Simplified Cook's D formula
    cooks_d = (residuals**2 / (k * mse)) * (leverage / (1 - leverage)**2)

    fig, axes = plt.subplots(2, 2, figsize=(10, 8))

    # Panel 1: Residuals vs Fitted
    ax = axes[0, 0]
    ax.scatter(fitted, residuals, alpha=0.25, s=12, color=BLUE, edgecolors="none")
    ax.axhline(y=0, color=RED, linestyle="-", linewidth=1)
    # LOWESS smoothing
    try:
        lowess = sm.nonparametric.lowess(residuals, fitted, frac=0.3)
        ax.plot(lowess[:, 0], lowess[:, 1], color=RED, linewidth=1.5, linestyle="--", alpha=0.8)
    except Exception:
        pass
    ax.set_xlabel("Fitted Values")
    ax.set_ylabel("Residuals")
    ax.set_title("Residuals vs Fitted")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel 2: Q-Q Plot
    ax = axes[0, 1]
    sorted_resid = np.sort(std_resid)
    theoretical_quantiles = stats.norm.ppf(np.linspace(0.001, 0.999, len(sorted_resid)))
    ax.scatter(theoretical_quantiles, sorted_resid, alpha=0.25, s=12, color=BLUE, edgecolors="none")
    lims = [min(theoretical_quantiles.min(), sorted_resid.min()),
            max(theoretical_quantiles.max(), sorted_resid.max())]
    ax.plot(lims, lims, color=RED, linewidth=1, linestyle="--")
    ax.set_xlabel("Theoretical Quantiles")
    ax.set_ylabel("Standardized Residuals")
    ax.set_title("Normal Q-Q Plot")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel 3: Scale-Location
    ax = axes[1, 0]
    sqrt_abs_std_resid = np.sqrt(np.abs(std_resid))
    ax.scatter(fitted, sqrt_abs_std_resid, alpha=0.25, s=12, color=BLUE, edgecolors="none")
    try:
        lowess = sm.nonparametric.lowess(sqrt_abs_std_resid, fitted, frac=0.3)
        ax.plot(lowess[:, 0], lowess[:, 1], color=RED, linewidth=1.5, linestyle="--", alpha=0.8)
    except Exception:
        pass
    ax.set_xlabel("Fitted Values")
    ax.set_ylabel("$\\sqrt{|\\text{Standardized Residuals}|}$")
    ax.set_title("Scale-Location")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel 4: Residuals vs Leverage
    ax = axes[1, 1]
    cook_threshold = 4 / n
    mask_high = cooks_d > cook_threshold
    ax.scatter(leverage[~mask_high], std_resid[~mask_high], alpha=0.25, s=12, color=BLUE, edgecolors="none")
    if mask_high.any():
        ax.scatter(leverage[mask_high], std_resid[mask_high], alpha=0.6, s=20, color=RED,
                   edgecolors="none", label=f"Cook's D > 4/N ({mask_high.sum()})")
    ax.axhline(y=0, color=GREY, linestyle="-", linewidth=0.5, alpha=0.4)
    ax.set_xlabel("Leverage")
    ax.set_ylabel("Standardized Residuals")
    ax.set_title("Residuals vs Leverage")
    if mask_high.any():
        ax.legend(loc="upper right", fontsize=8, frameon=True, framealpha=0.9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.suptitle("Residual Diagnostics: Column 6 (Full Model)", fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    path = OUT_FIGS / "fig4_residual_diagnostics.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"  Saved: {path}")


# ═══════════════════════════════════════════════════════════════════════════
# Figure 5: LASSO Variable Importance
# ═══════════════════════════════════════════════════════════════════════════

def fig5_lasso_importance(pred_results: dict) -> None:
    """Bar chart of LASSO coefficient magnitudes (nonzero only)."""

    lasso = pred_results.get("models", {}).get("lasso")
    if lasso is None:
        lasso = pred_results.get("lasso", pred_results.get("LASSO"))
    if lasso is None:
        print("  Skipping Figure 5: LASSO results not found in prediction_results.json.")
        return

    # Handle two formats: dict of coefficients, or coef_names + coef_values lists
    coefficients = lasso.get("coefficients", lasso.get("coef", {}))
    if not coefficients and "coef_names" in lasso and "coef_values" in lasso:
        coefficients = dict(zip(lasso["coef_names"], lasso["coef_values"]))

    if not coefficients:
        print("  Skipping Figure 5: No LASSO coefficients found.")
        return

    # Filter nonzero and sort by absolute value
    nonzero = {k: v for k, v in coefficients.items() if abs(v) > 1e-8 and k != "const"}
    if not nonzero:
        print("  Skipping Figure 5: All LASSO coefficients are zero.")
        return

    sorted_vars = sorted(nonzero.items(), key=lambda x: abs(x[1]), reverse=True)
    names = [v[0] for v in sorted_vars]
    values = [v[1] for v in sorted_vars]
    abs_values = [abs(v) for v in values]

    # Variable label mapping
    label_map = {
        "ABV_c": "ABV (%, centered)",
        "ln_total_oz": "ln(Volume)",
        "is_hazy": "Hazy/NEIPA",
        "is_imperial": "Imperial/Double",
        "is_session": "Session",
        "untappd_rating": "Untappd Rating",
        "is_regional": "Regional Brewery",
        "is_large": "Large Brewery",
        "visual_appeal_z": "Visual Appeal (z)",
        "ABV_c_x_hazy": "ABV x Hazy",
        "design_z_x_micro": "Design x Micro",
        "is_seasonal": "Seasonal/Limited",
    }
    display_names = [label_map.get(n, n) for n in names]

    colors = [BLUE if v > 0 else RED for v in values]

    fig, ax = plt.subplots(figsize=(8, max(4, len(names) * 0.4)))
    y_pos = range(len(names))
    ax.barh(y_pos, abs_values, color=colors, edgecolor="white", linewidth=0.5, height=0.7)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(display_names)
    ax.invert_yaxis()
    ax.set_xlabel("Absolute Coefficient Magnitude")
    ax.set_title("LASSO Variable Importance (Nonzero Coefficients)")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Legend for color
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor=BLUE, label="Positive"),
                       Patch(facecolor=RED, label="Negative")]
    ax.legend(handles=legend_elements, loc="lower right", frameon=True, framealpha=0.9)

    plt.tight_layout()
    path = OUT_FIGS / "fig5_lasso_importance.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"  Saved: {path}")


# ═══════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════

def main():
    print("=" * 60)
    print("Generating Figures")
    print("=" * 60)

    df = pd.read_csv(DATA)
    print(f"Loaded dataset: {len(df)} observations\n")

    if not REG_RESULTS.exists():
        print("ERROR: regression_results.json not found. Cannot generate figures.")
        return

    with open(REG_RESULTS) as f:
        results = json.load(f)

    # Figure 1: R² progression
    print("── Figure 1: R² Progression ──")
    fig1_r2_progression(results)
    print()

    # Figure 2: Coefficient plot
    print("── Figure 2: Coefficient Plot ──")
    fig2_coefficient_plot(results)
    print()

    # Figure 3: Partial regression plot
    print("── Figure 3: Partial Regression (Added-Variable) ──")
    fig3_partial_regression(df)
    print()

    # Figure 4: Residual diagnostics
    print("── Figure 4: Residual Diagnostics ──")
    fig4_residual_diagnostics(df)
    print()

    # Figure 5: LASSO importance (optional)
    if PRED_RESULTS.exists():
        print("── Figure 5: LASSO Variable Importance ──")
        with open(PRED_RESULTS) as f:
            pred = json.load(f)
        fig5_lasso_importance(pred)
        print()
    else:
        print(">> Skipping Figure 5: prediction_results.json not found.\n")

    print("=" * 60)
    print("Done.")


if __name__ == "__main__":
    main()
