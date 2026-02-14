"""
Generate publication-quality tables for IPA Hedonic Pricing regression.

Tables produced:
  - Table 1: Main regression table (6 columns, progressive specification)
  - Table 2: Summary statistics (3 panels)
  - Table A1: Subsample stability (when robustness results available)
  - Table A2: Prediction comparison (when prediction results available)

Reads from:
  - data/processed/ipa_regression_ready.csv
  - output/regression_results.json
  - output/robustness_results.json (optional)
  - output/prediction_results.json (optional)

Outputs to:
  - output/tables/table1_regression.tex / .csv
  - output/tables/table2_summary_stats.tex / .csv
  - output/tables/tableA1_subsample_stability.tex (when available)
  - output/tables/tableA2_prediction_comparison.tex (when available)
"""

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

# ── Paths ─────────────────────────────────────────────────────────────────
PROJECT = Path(__file__).resolve().parent.parent.parent
DATA = PROJECT / "data" / "processed" / "ipa_regression_ready.csv"
REG_RESULTS = PROJECT / "output" / "regression_results.json"
ROB_RESULTS = PROJECT / "output" / "robustness_results.json"
PRED_RESULTS = PROJECT / "output" / "prediction_results.json"
OUT_TABLES = PROJECT / "output" / "tables"
OUT_TABLES.mkdir(parents=True, exist_ok=True)


# ═══════════════════════════════════════════════════════════════════════════
# Table 2: Summary Statistics
# ═══════════════════════════════════════════════════════════════════════════

def generate_summary_stats(df: pd.DataFrame) -> None:
    """Generate summary statistics table with 3 panels."""

    continuous_vars = [
        ("price_per_oz", "Price per oz (\\$)"),
        ("ln_price_per_oz", "ln(Price per oz)"),
        ("ABV_pct", "ABV (\\%)"),
        ("IBU", "IBU"),
        ("untappd_rating", "Untappd Rating"),
        ("total_oz", "Total Volume (oz)"),
        ("visual_appeal_z", "Visual Appeal (z-score)"),
    ]

    dummy_vars = [
        ("is_hazy", "Hazy/NEIPA"),
        ("is_imperial", "Imperial/Double"),
        ("is_session", "Session"),
        ("is_regional", "Regional Brewery"),
        ("is_large", "Large Brewery"),
        ("is_seasonal", "Seasonal/Limited"),
    ]

    panels = [
        ("Panel A: Full Sample", df),
        ("Panel B: Main Sample", df[df["in_main_sample"] == 1]),
        ("Panel C: Design Subsample", df[df["in_design_sample"] == 1]),
    ]

    # ── CSV output ────────────────────────────────────────────────────────
    csv_rows = []
    for panel_name, panel_df in panels:
        csv_rows.append({"Variable": panel_name, "N": "", "Mean": "", "SD": "",
                         "Min": "", "Median": "", "Max": ""})
        for var, label in continuous_vars:
            s = panel_df[var].dropna()
            if len(s) == 0:
                continue
            csv_rows.append({
                "Variable": label.replace("\\$", "$").replace("\\%", "%"),
                "N": int(len(s)),
                "Mean": round(s.mean(), 3),
                "SD": round(s.std(), 3),
                "Min": round(s.min(), 3),
                "Median": round(s.median(), 3),
                "Max": round(s.max(), 3),
            })
        for var, label in dummy_vars:
            s = panel_df[var].dropna()
            csv_rows.append({
                "Variable": label,
                "N": int(len(s)),
                "Mean": round(s.mean(), 3),
                "SD": "",
                "Min": "",
                "Median": "",
                "Max": "",
            })

    pd.DataFrame(csv_rows).to_csv(OUT_TABLES / "table2_summary_stats.csv", index=False)
    print(f"  Saved: {OUT_TABLES / 'table2_summary_stats.csv'}")

    # ── LaTeX output ──────────────────────────────────────────────────────
    lines = []
    lines.append(r"\begin{table}[htbp]")
    lines.append(r"\centering")
    lines.append(r"\caption{Summary Statistics}")
    lines.append(r"\label{tab:sumstats}")
    lines.append(r"\small")
    lines.append(r"\begin{tabular}{l S[table-format=4.0] S[table-format=1.3] S[table-format=1.3] S[table-format=2.3] S[table-format=1.3] S[table-format=2.3]}")
    lines.append(r"\toprule")
    lines.append(r"Variable & {N} & {Mean} & {SD} & {Min} & {Median} & {Max} \\")
    lines.append(r"\midrule")

    for panel_idx, (panel_name, panel_df) in enumerate(panels):
        if panel_idx > 0:
            lines.append(r"\addlinespace[6pt]")
        lines.append(r"\multicolumn{7}{l}{\textbf{" + panel_name + r"}} \\")
        lines.append(r"\addlinespace[3pt]")

        for var, label in continuous_vars:
            s = panel_df[var].dropna()
            if len(s) == 0:
                continue
            lines.append(
                f"  {label} & {len(s)} & {s.mean():.3f} & {s.std():.3f} "
                f"& {s.min():.3f} & {s.median():.3f} & {s.max():.3f} \\\\"
            )

        lines.append(r"\addlinespace[3pt]")
        for var, label in dummy_vars:
            s = panel_df[var].dropna()
            lines.append(
                f"  {label} & {len(s)} & {s.mean():.3f} & {{}} & {{}} & {{}} & {{}} \\\\"
            )

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\begin{minipage}{\textwidth}")
    lines.append(r"\vspace{4pt}")
    lines.append(r"\footnotesize\textit{Notes:} Panel A includes all 1{,}520 observations from the Binny's IPA catalog.")
    lines.append(r"Panel B requires non-missing ABV and Untappd rating (main estimation sample).")
    lines.append(r"Panel C additionally requires LLM packaging design scores (design subsample).")
    lines.append(r"Dummy variables report N and proportion only.")
    lines.append(r"\end{minipage}")
    lines.append(r"\end{table}")

    tex_content = "\n".join(lines) + "\n"
    (OUT_TABLES / "table2_summary_stats.tex").write_text(tex_content)
    print(f"  Saved: {OUT_TABLES / 'table2_summary_stats.tex'}")


# ═══════════════════════════════════════════════════════════════════════════
# Table 1: Main Regression Table (6 columns)
# ═══════════════════════════════════════════════════════════════════════════

def _star(pval: float) -> str:
    if pval < 0.01:
        return "***"
    elif pval < 0.05:
        return "**"
    elif pval < 0.10:
        return "*"
    return ""


def _fmt_coef(coef: float, pval: float) -> str:
    return f"{coef:.4f}{_star(pval)}"


def _fmt_se(se: float) -> str:
    return f"({se:.4f})"


def generate_regression_table(results: dict) -> None:
    """Generate museum-curated 6-column regression table."""

    cols = ["col1", "col2", "col3", "col4", "col5", "col6"]
    col_labels = ["(1)", "(2)", "(3)", "(4)", "(5)", "(6)"]

    # Variable ordering and labels
    var_order = [
        ("ABV_c", "ABV (\\%, centered)"),
        ("ln_total_oz", "ln(Volume)"),
        ("is_hazy", "Hazy/NEIPA"),
        ("is_imperial", "Imperial/Double"),
        ("is_session", "Session"),
        ("untappd_rating", "Untappd Rating"),
        ("is_regional", "Regional Brewery"),
        ("is_large", "Large Brewery"),
        ("visual_appeal_z", "Visual Appeal (z-score)"),
        ("ABV_c_x_hazy", "ABV $\\times$ Hazy"),
        ("design_z_x_micro", "Design $\\times$ Micro"),
    ]

    # ── CSV output ────────────────────────────────────────────────────────
    csv_rows = []
    for var, label in var_order:
        coef_row = {"Variable": label.replace("\\%", "%").replace("$\\times$", "x")}
        se_row = {"Variable": ""}
        for ci, col in enumerate(cols):
            col_data = results[col]["coefficients"]
            if var in col_data:
                c = col_data[var]
                coef_row[col_labels[ci]] = f"{c['coef']:.4f}{_star(c['pval'])}"
                se_row[col_labels[ci]] = f"({c['se']:.4f})"
            else:
                coef_row[col_labels[ci]] = ""
                se_row[col_labels[ci]] = ""
        csv_rows.append(coef_row)
        csv_rows.append(se_row)

    # Footer
    for stat_name, stat_key, fmt in [
        ("N", "n", ".0f"),
        ("R-squared", "r2", ".4f"),
        ("Adj. R-squared", "r2_adj", ".4f"),
        ("F-statistic", "f_stat", ".2f"),
        ("RESET p-value", "reset_pval", ".4f"),
    ]:
        row = {"Variable": stat_name}
        for ci, col in enumerate(cols):
            row[col_labels[ci]] = f"{results[col][stat_key]:{fmt}}"
        csv_rows.append(row)

    pd.DataFrame(csv_rows).to_csv(OUT_TABLES / "table1_regression.csv", index=False)
    print(f"  Saved: {OUT_TABLES / 'table1_regression.csv'}")

    # ── LaTeX output ──────────────────────────────────────────────────────
    ncols = len(cols)
    col_spec = "l" + " ".join(["c"] * ncols)

    lines = []
    lines.append(r"\begin{table}[htbp]")
    lines.append(r"\centering")
    lines.append(r"\caption{Hedonic Price Regression: IPA Market}")
    lines.append(r"\label{tab:regression}")
    lines.append(r"\small")
    lines.append(r"\begin{tabular}{" + col_spec + "}")
    lines.append(r"\toprule")
    header = " & ".join([""] + col_labels) + r" \\"
    lines.append(header)

    # Model names
    model_names = [results[c]["name"] for c in cols]
    subheader = " & ".join([""] + [f"\\scriptsize {m}" for m in model_names]) + r" \\"
    lines.append(subheader)
    lines.append(r"\midrule")

    # Coefficients
    for var, label in var_order:
        coef_cells = []
        se_cells = []
        any_present = False
        for col in cols:
            col_data = results[col]["coefficients"]
            if var in col_data:
                c = col_data[var]
                coef_cells.append(_fmt_coef(c["coef"], c["pval"]))
                se_cells.append(_fmt_se(c["se"]))
                any_present = True
            else:
                coef_cells.append("")
                se_cells.append("")

        if not any_present:
            continue

        coef_line = " & ".join([label] + coef_cells) + r" \\"
        se_line = " & ".join([""] + se_cells) + r" \\"
        lines.append(coef_line)
        lines.append(se_line)
        lines.append(r"\addlinespace[2pt]")

    lines.append(r"\midrule")

    # Footer statistics
    footer_stats = [
        ("Observations", "n", "{:,.0f}"),
        ("$R^2$", "r2", "{:.3f}"),
        ("Adjusted $R^2$", "r2_adj", "{:.3f}"),
        ("$F$-statistic", "f_stat", "{:.2f}"),
        ("RESET $p$-value", "reset_pval", "{:.3f}"),
    ]

    for label, key, fmt in footer_stats:
        cells = [fmt.format(results[c][key]) for c in cols]
        # Format N with comma
        if key == "n":
            cells = [f"{results[c][key]:,}" for c in cols]
        line = " & ".join([label] + cells) + r" \\"
        lines.append(line)

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\begin{minipage}{0.95\textwidth}")
    lines.append(r"\vspace{4pt}")
    lines.append(r"\footnotesize\textit{Notes:} Dependent variable is ln(price per oz). "
                 r"HC1 robust standard errors in parentheses. "
                 r"$^{***}$~$p<0.01$, $^{**}$~$p<0.05$, $^{*}$~$p<0.10$. "
                 r"Columns~1--4 use the main sample ($N=1{,}387$); "
                 r"Columns~5--6 use the design subsample ($N=748$) restricted to observations "
                 r"with LLM packaging design scores. "
                 r"Base categories: Standard IPA (substyle), Micro brewery (brewery size). "
                 r"ABV is centered at the sample mean.")
    lines.append(r"\end{minipage}")
    lines.append(r"\end{table}")

    tex_content = "\n".join(lines) + "\n"
    (OUT_TABLES / "table1_regression.tex").write_text(tex_content)
    print(f"  Saved: {OUT_TABLES / 'table1_regression.tex'}")


# ═══════════════════════════════════════════════════════════════════════════
# Table A1: Subsample Stability
# ═══════════════════════════════════════════════════════════════════════════

def generate_subsample_stability_table(robustness: dict, main_results: dict) -> None:
    """Side-by-side comparison of Cols 1-4 on main sample vs design subsample.

    R1_subsample_stability contains cols 1-4 re-estimated on the design subsample.
    Main sample results come from regression_results.json (cols 1-4).
    """

    r1 = robustness.get("R1_subsample_stability")
    if r1 is None:
        print("  Skipping Table A1: R1_subsample_stability not found in robustness results.")
        return

    var_order = [
        ("ABV_c", "ABV (\\%, centered)"),
        ("ln_total_oz", "ln(Volume)"),
        ("is_hazy", "Hazy/NEIPA"),
        ("is_imperial", "Imperial/Double"),
        ("is_session", "Session"),
        ("untappd_rating", "Untappd Rating"),
        ("is_regional", "Regional Brewery"),
        ("is_large", "Large Brewery"),
    ]

    # Main sample: cols 1-4 from main regression results
    main_cols = [main_results[f"col{i}"] for i in range(1, 5)]
    # Design subsample: cols 1-4 re-estimated from R1
    design_cols = [r1[f"col{i}"] for i in range(1, 5)]

    all_cols_data = main_cols + design_cols

    lines = []
    lines.append(r"\begin{table}[htbp]")
    lines.append(r"\centering")
    lines.append(r"\caption{Subsample Stability: Main Sample vs.\ Design Subsample}")
    lines.append(r"\label{tab:substability}")
    lines.append(r"\small")
    lines.append(r"\begin{tabular}{l cccc cccc}")
    lines.append(r"\toprule")
    lines.append(r" & \multicolumn{4}{c}{Main Sample} & \multicolumn{4}{c}{Design Subsample} \\")
    lines.append(r"\cmidrule(lr){2-5} \cmidrule(lr){6-9}")
    lines.append(r" & (1) & (2) & (3) & (4) & (1d) & (2d) & (3d) & (4d) \\")
    lines.append(r"\midrule")

    for var, label in var_order:
        coef_cells = []
        se_cells = []
        any_present = False
        for col_data in all_cols_data:
            coeffs = col_data.get("coefficients", {})
            if var in coeffs:
                c = coeffs[var]
                coef_cells.append(_fmt_coef(c["coef"], c["pval"]))
                se_cells.append(_fmt_se(c["se"]))
                any_present = True
            else:
                coef_cells.append("")
                se_cells.append("")

        if not any_present:
            continue

        lines.append(" & ".join([label] + coef_cells) + r" \\")
        lines.append(" & ".join([""] + se_cells) + r" \\")
        lines.append(r"\addlinespace[2pt]")

    lines.append(r"\midrule")
    # N and R2
    n_cells = [f"{c.get('n', ''):,}" if isinstance(c.get('n'), (int, float)) else "" for c in all_cols_data]
    r2_cells = [f"{c.get('r2_adj', ''):.3f}" if isinstance(c.get('r2_adj'), (int, float)) else "" for c in all_cols_data]
    lines.append(" & ".join(["Observations"] + n_cells) + r" \\")
    lines.append(" & ".join(["Adj.\\ $R^2$"] + r2_cells) + r" \\")

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\begin{minipage}{0.95\textwidth}")
    lines.append(r"\vspace{4pt}")
    lines.append(r"\footnotesize\textit{Notes:} Columns (1)--(4) replicate the main sample specifications ($N=1{,}387$). "
                 r"Columns (1d)--(4d) re-estimate on the design subsample ($N=748$) to assess coefficient stability "
                 r"when the sample is restricted to observations with LLM packaging design scores. "
                 r"HC1 robust standard errors in parentheses. "
                 r"$^{***}$~$p<0.01$, $^{**}$~$p<0.05$, $^{*}$~$p<0.10$.")
    lines.append(r"\end{minipage}")
    lines.append(r"\end{table}")

    tex_content = "\n".join(lines) + "\n"
    (OUT_TABLES / "tableA1_subsample_stability.tex").write_text(tex_content)
    print(f"  Saved: {OUT_TABLES / 'tableA1_subsample_stability.tex'}")


# ═══════════════════════════════════════════════════════════════════════════
# Table A2: Prediction Comparison
# ═══════════════════════════════════════════════════════════════════════════

def generate_prediction_table(pred_results: dict) -> None:
    """Generate prediction model comparison table.

    Uses comparison_table (list of dicts with model, rmse, mae, r2_oos)
    and supplements with CV stats from models dict.
    """

    comparison = pred_results.get("comparison_table", [])
    models = pred_results.get("models", {})

    lines = []
    lines.append(r"\begin{table}[htbp]")
    lines.append(r"\centering")
    lines.append(r"\caption{Prediction Model Comparison}")
    lines.append(r"\label{tab:prediction}")
    lines.append(r"\small")
    lines.append(r"\begin{tabular}{l ccc}")
    lines.append(r"\toprule")
    lines.append(r"Model & RMSE & MAE & $R^2_{OOS}$ \\")
    lines.append(r"\midrule")

    # Separate ML models from baselines
    ml_names = {"Random Forest", "LASSO", "Elastic Net"}
    ml_rows = [r for r in comparison if r["model"] in ml_names]
    baseline_rows = [r for r in comparison if r["model"] not in ml_names]

    # ML models section
    lines.append(r"\multicolumn{4}{l}{\textit{Machine Learning Models}} \\")
    lines.append(r"\addlinespace[2pt]")
    for row in ml_rows:
        name = row["model"]
        rmse = f"{row['rmse']:.4f}"
        mae = f"{row['mae']:.4f}"
        r2 = f"{row['r2_oos']:.4f}"
        lines.append(f"  {name} & {rmse} & {mae} & {r2} \\\\")

    lines.append(r"\addlinespace[4pt]")
    lines.append(r"\multicolumn{4}{l}{\textit{Baseline Models}} \\")
    lines.append(r"\addlinespace[2pt]")
    for row in baseline_rows:
        name = row["model"]
        rmse = f"{row['rmse']:.4f}"
        mae = f"{row['mae']:.4f}"
        r2 = f"{row['r2_oos']:.4f}"
        lines.append(f"  {name} & {rmse} & {mae} & {r2} \\\\")

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\begin{minipage}{0.85\textwidth}")
    lines.append(r"\vspace{4pt}")
    n_obs = pred_results.get("design_sample_n", "")
    n_feat = pred_results.get("n_features", "")
    lines.append(r"\footnotesize\textit{Notes:} 5-fold cross-validation on the design subsample "
                 rf"($N={n_obs}$, $p={n_feat}$). "
                 r"RMSE and MAE are in log-price units. "
                 r"$R^2_{{OOS}}$ is out-of-sample $R^2$ from cross-validation. "
                 r"Naive Mean predicts the training-fold mean for all observations.")
    lines.append(r"\end{minipage}")
    lines.append(r"\end{table}")

    tex_content = "\n".join(lines) + "\n"
    (OUT_TABLES / "tableA2_prediction_comparison.tex").write_text(tex_content)
    print(f"  Saved: {OUT_TABLES / 'tableA2_prediction_comparison.tex'}")


# ═══════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════

def main():
    print("=" * 60)
    print("Generating Tables")
    print("=" * 60)

    df = pd.read_csv(DATA)
    print(f"Loaded dataset: {len(df)} observations, {len(df.columns)} columns\n")

    # Table 2: Summary Statistics (always possible)
    print("── Table 2: Summary Statistics ──")
    generate_summary_stats(df)
    print()

    # Table 1: Regression (requires regression_results.json)
    if REG_RESULTS.exists():
        print("── Table 1: Regression ──")
        with open(REG_RESULTS) as f:
            reg = json.load(f)
        generate_regression_table(reg)
        print()
    else:
        print(">> Skipping Table 1: regression_results.json not found.\n")

    # Table A1: Subsample Stability (requires both regression and robustness results)
    if ROB_RESULTS.exists() and REG_RESULTS.exists():
        print("── Table A1: Subsample Stability ──")
        with open(ROB_RESULTS) as f:
            rob = json.load(f)
        generate_subsample_stability_table(rob, reg)
        print()
    elif not ROB_RESULTS.exists():
        print(">> Skipping Table A1: robustness_results.json not found.\n")

    # Table A2: Prediction Comparison (requires prediction_results.json)
    if PRED_RESULTS.exists():
        print("── Table A2: Prediction Comparison ──")
        with open(PRED_RESULTS) as f:
            pred = json.load(f)
        generate_prediction_table(pred)
        print()
    else:
        print(">> Skipping Table A2: prediction_results.json not found.\n")

    print("=" * 60)
    print("Done.")


if __name__ == "__main__":
    main()
