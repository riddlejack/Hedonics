#!/usr/bin/env python3
"""
Aggregate LLM Scoring Results — Claude-only pipeline (2 runs, 1 model).
Usage: .venv/bin/python3 code/llm_scoring/aggregate_scores.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
SCORES_DIR = PROJECT_ROOT / "data" / "llm_scores" / "claude_raw"
MANIFEST_PATH = PROJECT_ROOT / "data" / "llm_scores" / "scoring_manifest.csv"
OUTPUT_DIR = PROJECT_ROOT / "data" / "llm_scores"

DIMS = [
    "color_harmony", "typography", "artwork", "premiumness",
    "modernity", "complexity", "brand_identity", "professional_polish"
]

# Composite weights from methodology doc Section 3.2
# Visual Appeal = quality-weighted composite (excludes modernity & complexity which are descriptive)
VISUAL_APPEAL_DIMS = ["color_harmony", "typography", "artwork", "premiumness", "brand_identity", "professional_polish"]
# Design Investment Index = equal-weighted across all 8
DESIGN_INVESTMENT_DIMS = DIMS


def load_all_scores():
    """Load all JSON score files into a DataFrame."""
    records = []
    manifest = pd.read_csv(MANIFEST_PATH)
    manifest_ids = set(manifest["object_id"].astype(str))

    for run_num in [1, 2]:
        pattern = f"*_run{run_num}.json"
        for fpath in sorted(SCORES_DIR.glob(pattern)):
            obj_id = fpath.stem.replace(f"_run{run_num}", "")

            # Only include manifest images (skip pilot extras)
            if obj_id not in manifest_ids:
                continue

            try:
                with open(fpath) as f:
                    data = json.load(f)
            except (json.JSONDecodeError, Exception):
                continue

            evals = data.get("evaluations")
            if evals is None:
                continue

            if not all(d in evals for d in DIMS):
                continue

            record = {
                "object_id": int(obj_id),
                "run": run_num,
                "product_description": data.get("product_description", ""),
            }
            for dim in DIMS:
                record[dim] = evals[dim]["score"]
            records.append(record)

    df = pd.DataFrame(records)
    return df


def compute_test_retest(df):
    """Compute test-retest reliability between Run 1 and Run 2."""
    run1 = df[df["run"] == 1].set_index("object_id")
    run2 = df[df["run"] == 2].set_index("object_id")

    # Only images scored in both runs
    common_ids = run1.index.intersection(run2.index)
    run1 = run1.loc[common_ids]
    run2 = run2.loc[common_ids]

    print(f"\n{'=' * 70}")
    print(f"TEST-RETEST RELIABILITY (N={len(common_ids)} images scored in both runs)")
    print(f"{'=' * 70}")
    print(f"{'Dimension':<22} {'Pearson r':>10} {'p-value':>10} {'Mean Diff':>10} {'Status':>8}")
    print("-" * 62)

    results = {}
    for dim in DIMS:
        r, p = stats.pearsonr(run1[dim], run2[dim])
        mean_diff = (run1[dim] - run2[dim]).mean()
        status = "PASS" if r >= 0.80 else "WARN" if r >= 0.60 else "FAIL"
        print(f"{dim:<22} {r:>10.3f} {p:>10.2e} {mean_diff:>+10.3f} {status:>8}")
        results[dim] = {"r": r, "p": p, "mean_diff": mean_diff, "status": status}

    # Overall (flatten all dimensions)
    run1_flat = run1[DIMS].values.flatten()
    run2_flat = run2[DIMS].values.flatten()
    r_overall, p_overall = stats.pearsonr(run1_flat, run2_flat)
    print(f"\n{'OVERALL':<22} {r_overall:>10.3f} {p_overall:>10.2e}")

    pass_count = sum(1 for v in results.values() if v["status"] == "PASS")
    warn_count = sum(1 for v in results.values() if v["status"] == "WARN")
    fail_count = sum(1 for v in results.values() if v["status"] == "FAIL")
    print(f"\nSummary: {pass_count} PASS, {warn_count} WARN, {fail_count} FAIL")

    return results, common_ids


def compute_averaged_scores(df, common_ids):
    """Average Run 1 and Run 2 scores for each image."""
    run1 = df[df["run"] == 1].set_index("object_id").loc[common_ids]
    run2 = df[df["run"] == 2].set_index("object_id").loc[common_ids]

    avg = pd.DataFrame(index=common_ids)
    avg.index.name = "object_id"

    for dim in DIMS:
        avg[dim] = (run1[dim].values + run2[dim].values) / 2.0

    return avg


def compute_composites(avg):
    """Compute composite scores: Visual Appeal and Design Investment Index."""
    # Visual Appeal: equal-weighted average of quality dimensions
    avg["visual_appeal"] = avg[VISUAL_APPEAL_DIMS].mean(axis=1)

    # Design Investment Index: equal-weighted average of all 8 dimensions
    avg["design_investment"] = avg[DESIGN_INVESTMENT_DIMS].mean(axis=1)

    return avg


def compute_z_scores(avg):
    """Z-score normalize each dimension within the dataset."""
    for dim in DIMS:
        avg[f"{dim}_z"] = (avg[dim] - avg[dim].mean()) / avg[dim].std()

    # Z-scored composites
    z_dims = [f"{d}_z" for d in VISUAL_APPEAL_DIMS]
    avg["visual_appeal_z"] = avg[z_dims].mean(axis=1)

    z_dims_all = [f"{d}_z" for d in DESIGN_INVESTMENT_DIMS]
    avg["design_investment_z"] = avg[z_dims_all].mean(axis=1)

    return avg


def dimension_correlations(avg):
    """Print dimension correlation matrix."""
    print(f"\n{'=' * 70}")
    print("DIMENSION CORRELATION MATRIX")
    print(f"{'=' * 70}")

    corr = avg[DIMS].corr()
    # Print with formatting
    header = "            " + "  ".join(f"{d[:8]:>8}" for d in DIMS)
    print(header)
    for i, dim in enumerate(DIMS):
        row = f"{dim[:12]:<12}"
        for j, dim2 in enumerate(DIMS):
            val = corr.loc[dim, dim2]
            if i == j:
                row += f"    {'1.00':>4}"
            else:
                row += f"    {val:>.2f}"
        print(row)

    # Flag high correlations
    print("\nHighly correlated pairs (r > 0.70):")
    flagged = False
    for i in range(len(DIMS)):
        for j in range(i + 1, len(DIMS)):
            r = corr.iloc[i, j]
            if abs(r) > 0.70:
                print(f"  {DIMS[i]} x {DIMS[j]}: r={r:.3f}")
                flagged = True
    if not flagged:
        print("  None")

    return corr


def distribution_summary(avg):
    """Print distribution summary for averaged scores."""
    print(f"\n{'=' * 70}")
    print(f"AVERAGED SCORE DISTRIBUTION (N={len(avg)})")
    print(f"{'=' * 70}")
    print(f"{'Dimension':<22} {'Mean':>6} {'SD':>6} {'Min':>6} {'Max':>6} {'IQR':>6}")
    print("-" * 55)

    for dim in DIMS:
        scores = avg[dim]
        iqr = scores.quantile(0.75) - scores.quantile(0.25)
        print(f"{dim:<22} {scores.mean():>6.2f} {scores.std():>6.2f} {scores.min():>6.1f} {scores.max():>6.1f} {iqr:>6.2f}")

    # Composites
    print("-" * 55)
    for comp in ["visual_appeal", "design_investment"]:
        scores = avg[comp]
        iqr = scores.quantile(0.75) - scores.quantile(0.25)
        print(f"{comp:<22} {scores.mean():>6.2f} {scores.std():>6.2f} {scores.min():>6.1f} {scores.max():>6.1f} {iqr:>6.2f}")


def save_outputs(avg, df):
    """Save all output files."""
    # 1. Raw scores (all runs)
    raw_path = OUTPUT_DIR / "claude_scores_all.csv"
    df.to_csv(raw_path, index=False)
    print(f"\nSaved raw scores: {raw_path} ({len(df)} rows)")

    # 2. Averaged + composites + z-scores
    consensus_path = OUTPUT_DIR / "consensus_scores.csv"
    avg_out = avg.reset_index()
    avg_out.to_csv(consensus_path, index=False)
    print(f"Saved consensus scores: {consensus_path} ({len(avg_out)} rows)")

    # 3. Summary stats for documentation
    stats_path = OUTPUT_DIR / "scoring_summary_stats.csv"
    stats_records = []
    for dim in DIMS + ["visual_appeal", "design_investment"]:
        scores = avg[dim]
        stats_records.append({
            "dimension": dim,
            "mean": scores.mean(),
            "sd": scores.std(),
            "min": scores.min(),
            "q25": scores.quantile(0.25),
            "median": scores.median(),
            "q75": scores.quantile(0.75),
            "max": scores.max(),
            "iqr": scores.quantile(0.75) - scores.quantile(0.25),
        })
    pd.DataFrame(stats_records).to_csv(stats_path, index=False)
    print(f"Saved summary stats: {stats_path}")


def main():
    print("Loading all score files...")
    df = load_all_scores()
    print(f"Loaded {len(df)} scoring records")
    print(f"  Run 1: {len(df[df['run'] == 1])} images")
    print(f"  Run 2: {len(df[df['run'] == 2])} images")

    # Test-retest reliability
    reliability, common_ids = compute_test_retest(df)

    # Average scores
    avg = compute_averaged_scores(df, common_ids)
    print(f"\nAveraged scores for {len(avg)} images (scored in both runs)")

    # Compute composites
    avg = compute_composites(avg)

    # Z-score normalize
    avg = compute_z_scores(avg)

    # Distribution summary
    distribution_summary(avg)

    # Dimension correlations
    corr = dimension_correlations(avg)

    # Save outputs
    save_outputs(avg, df)

    print(f"\n{'=' * 70}")
    print("AGGREGATION COMPLETE")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    main()
