"""
Dataset Validation Script — Run after ANY data transformation
==============================================================
Performs automated PASS/FAIL checks on IPA datasets.
Catches contamination, range violations, distribution anomalies.

Usage:
  python code/analysis/validate_dataset.py data/processed/ipa_full_dataset_v2.csv
  python code/analysis/validate_dataset.py data/raw/untappd_ratings_v2.csv --type untappd
"""

import argparse
import os
import sys
from collections import Counter

import numpy as np
import pandas as pd

# --- Thresholds ---
# If any check exceeds these, it's a FAIL
ABV_CLUSTER_THRESHOLD = 0.15  # No single ABV value should be >15% of all ABV values
# Note: IPAs naturally cluster at round ABV values (6.0, 6.5, 7.0, 7.5, 8.0).
# 5% was too strict — 8.0% ABV appeared in 11% of results, which is normal.
# The Guinness contamination was 73% at 4.2%. 15% catches real contamination
# while allowing natural ABV distributions.
ABV_RANGE = (3.0, 15.0)       # Valid ABV range for IPAs
IBU_RANGE = (0, 200)
RATING_RANGE = (1.0, 5.0)
PRICE_PER_OZ_RANGE = (0.03, 2.00)
IPA_STYLE_MIN_PCT = 0.80       # At least 80% of Untappd styles should be IPA/Pale Ale
URL_DUPLICATION_MAX_PCT = 0.02  # No URL should appear in >2% of rows
MISS_RATE_MAX = 0.15            # No more than 15% missing ratings


def check_abv_contamination(df, abv_col="ABV_pct"):
    """Check if any single ABV value dominates the distribution."""
    abv = df[abv_col].dropna()
    if len(abv) < 10:
        return "SKIP", "Not enough ABV data"

    rounded = abv.round(1)
    counts = rounded.value_counts()
    max_pct = counts.iloc[0] / len(rounded)
    max_val = counts.index[0]

    if max_pct > ABV_CLUSTER_THRESHOLD:
        return "FAIL", f"ABV={max_val}% appears in {max_pct:.1%} of values (threshold: {ABV_CLUSTER_THRESHOLD:.0%})"
    return "PASS", f"No ABV clustering. Mode={max_val}% at {max_pct:.1%}"


def check_abv_range(df, abv_col="ABV_pct"):
    """Check ABV values are in valid range."""
    abv = df[abv_col].dropna()
    if len(abv) == 0:
        return "SKIP", "No ABV data"

    outliers = ((abv < ABV_RANGE[0]) | (abv > ABV_RANGE[1])).sum()
    if outliers > len(abv) * 0.02:
        return "FAIL", f"{outliers} ABV outliers outside {ABV_RANGE} ({outliers/len(abv):.1%})"
    return "PASS", f"ABV range: {abv.min():.1f}-{abv.max():.1f}, {outliers} outliers"


def check_url_duplication(df, url_col="untappd_url"):
    """Check no single URL appears too frequently (Guinness-type bug)."""
    if url_col not in df.columns:
        return "SKIP", f"Column {url_col} not found"

    urls = df[url_col].dropna()
    urls = urls[urls != "NA"]
    if len(urls) < 10:
        return "SKIP", "Not enough URL data"

    counts = urls.value_counts()
    max_pct = counts.iloc[0] / len(urls)
    max_url = counts.index[0]

    if max_pct > URL_DUPLICATION_MAX_PCT:
        return "FAIL", f"URL '{max_url}' appears {counts.iloc[0]} times ({max_pct:.1%}). Systematic mismatch?"
    return "PASS", f"No URL duplication. Max: {counts.iloc[0]} occurrences ({max_pct:.1%})"


def check_style_distribution(df, style_col="untappd_style"):
    """Check that most styles are IPA/Pale Ale."""
    if style_col not in df.columns:
        return "SKIP", f"Column {style_col} not found"

    styles = df[style_col].dropna()
    styles = styles[styles != "NA"]
    if len(styles) < 10:
        return "SKIP", "Not enough style data"

    ipa_mask = styles.str.contains("IPA|Pale Ale", case=False, na=False)
    ipa_pct = ipa_mask.mean()

    if ipa_pct < IPA_STYLE_MIN_PCT:
        non_ipa = styles[~ipa_mask].value_counts().head(5)
        return "FAIL", f"Only {ipa_pct:.0%} IPA/Pale Ale styles (threshold: {IPA_STYLE_MIN_PCT:.0%}). Top non-IPA: {dict(non_ipa)}"
    return "PASS", f"{ipa_pct:.0%} IPA/Pale Ale styles ({ipa_mask.sum()}/{len(styles)})"


def check_rating_coverage(df, rating_col="untappd_rating"):
    """Check rating coverage meets threshold."""
    if rating_col not in df.columns:
        return "SKIP", f"Column {rating_col} not found"

    total = len(df)
    has_rating = df[rating_col].notna().sum()
    # Also handle string "NA"
    if df[rating_col].dtype == object:
        has_rating = (df[rating_col] != "NA").sum()

    miss_rate = 1 - (has_rating / total)

    if miss_rate > MISS_RATE_MAX:
        return "FAIL", f"Missing {miss_rate:.1%} ratings (threshold: {MISS_RATE_MAX:.0%})"
    return "PASS", f"Rating coverage: {has_rating}/{total} ({1-miss_rate:.1%})"


def check_price_per_oz(df, ppo_col="price_per_oz"):
    """Check price_per_oz is in reasonable range."""
    if ppo_col not in df.columns:
        return "SKIP", f"Column {ppo_col} not found"

    ppo = df[ppo_col].dropna()
    if len(ppo) == 0:
        return "SKIP", "No price_per_oz data"

    low = (ppo < PRICE_PER_OZ_RANGE[0]).sum()
    high = (ppo > PRICE_PER_OZ_RANGE[1]).sum()

    if low + high > len(ppo) * 0.02:
        return "FAIL", f"{low} below ${PRICE_PER_OZ_RANGE[0]}, {high} above ${PRICE_PER_OZ_RANGE[1]}"
    return "PASS", f"Price/oz range: ${ppo.min():.4f}-${ppo.max():.4f}, {low+high} outliers"


def check_ln_price(df, ln_col="ln_price_per_oz"):
    """Check ln_price_per_oz has no NaN/inf."""
    if ln_col not in df.columns:
        return "SKIP", f"Column {ln_col} not found"

    series = df[ln_col]
    n_inf = np.isinf(series).sum()
    n_nan = series.isna().sum()

    if n_inf > 0 or n_nan > 0:
        return "FAIL", f"{n_inf} inf, {n_nan} NaN in {ln_col}"
    return "PASS", f"No inf/NaN. Range: {series.min():.3f} to {series.max():.3f}"


def check_substyle_distribution(df, style_col="ipa_substyle"):
    """Check substyle distribution is reasonable (Session shouldn't dominate)."""
    if style_col not in df.columns:
        return "SKIP", f"Column {style_col} not found"

    dist = df[style_col].value_counts(normalize=True)

    # Session IPAs should not be the majority (was 73% when contaminated)
    if "Session" in dist.index and dist["Session"] > 0.25:
        return "FAIL", f"Session is {dist['Session']:.0%} of beers — likely ABV contamination"

    # Hazy/NEIPA should be well-represented in modern IPA market
    hazy_pct = dist.get("Hazy/NEIPA", 0)
    if hazy_pct < 0.10:
        return "WARN", f"Hazy/NEIPA only {hazy_pct:.0%} — expected 20-40% of modern IPAs"

    return "PASS", f"Substyle distribution: {dict(dist.round(3))}"


def check_required_fields(df):
    """Check no missing values in required fields."""
    required = ["price", "qty", "size_oz"]
    results = []
    for col in required:
        if col not in df.columns:
            results.append(f"{col}: MISSING COLUMN")
            continue
        n_missing = df[col].isna().sum()
        if n_missing > 0:
            results.append(f"{col}: {n_missing} missing")

    if results:
        return "FAIL", "; ".join(results)
    return "PASS", "All required fields present"


def check_abv_cross_validation(df, abv_col="ABV_pct", untappd_abv_col="untappd_abv",
                               binnys_abv_col="abv"):
    """Cross-validate Untappd ABV against Binny's ABV where both exist."""
    if untappd_abv_col not in df.columns or binnys_abv_col not in df.columns:
        return "SKIP", "Need both untappd_abv and binnys_abv columns"

    both = df.dropna(subset=[untappd_abv_col, binnys_abv_col])
    if len(both) < 20:
        return "SKIP", f"Only {len(both)} beers with both ABV sources"

    corr = both[untappd_abv_col].corr(both[binnys_abv_col])
    mean_diff = (both[untappd_abv_col] - both[binnys_abv_col]).abs().mean()

    if corr < 0.80:
        return "FAIL", f"ABV correlation only {corr:.2f} (expected >0.80). Mean diff: {mean_diff:.2f}"
    return "PASS", f"ABV cross-validation: r={corr:.3f}, mean_diff={mean_diff:.2f}%, N={len(both)}"


def run_all_checks(df, dataset_type="processed"):
    """Run all validation checks and return results."""
    checks = []

    if dataset_type == "processed":
        checks.append(("Required fields", check_required_fields(df)))
        checks.append(("ABV contamination", check_abv_contamination(df)))
        checks.append(("ABV range", check_abv_range(df)))
        checks.append(("URL duplication", check_url_duplication(df)))
        checks.append(("Style distribution", check_style_distribution(df)))
        checks.append(("Rating coverage", check_rating_coverage(df)))
        checks.append(("Price per oz", check_price_per_oz(df)))
        checks.append(("ln(price_per_oz)", check_ln_price(df)))
        checks.append(("Substyle distribution", check_substyle_distribution(df)))
    elif dataset_type == "untappd":
        checks.append(("ABV contamination", check_abv_contamination(df, "untappd_abv")))
        checks.append(("URL duplication", check_url_duplication(df)))
        checks.append(("Style distribution", check_style_distribution(df)))
        checks.append(("Rating coverage", check_rating_coverage(df)))

    return checks


def main():
    parser = argparse.ArgumentParser(description="Validate IPA dataset")
    parser.add_argument("file", help="CSV file to validate")
    parser.add_argument("--type", choices=["processed", "untappd"], default="processed",
                        help="Dataset type (affects which checks run)")
    args = parser.parse_args()

    if not os.path.exists(args.file):
        print(f"ERROR: File not found: {args.file}")
        sys.exit(1)

    df = pd.read_csv(args.file)
    # Coerce numeric columns
    for col in ["untappd_rating", "untappd_abv", "untappd_ibu", "untappd_num_ratings",
                "ABV_pct", "IBU", "price_per_oz", "ln_price_per_oz"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    print(f"Validating: {args.file}")
    print(f"Type: {args.type}")
    print(f"Shape: {df.shape}")
    print("=" * 60)

    checks = run_all_checks(df, args.type)

    n_pass = 0
    n_fail = 0
    n_warn = 0
    n_skip = 0

    for name, (status, detail) in checks:
        icon = {"PASS": "+", "FAIL": "X", "WARN": "!", "SKIP": "-"}[status]
        print(f"  [{icon}] {status:4s} | {name:25s} | {detail}")
        if status == "PASS":
            n_pass += 1
        elif status == "FAIL":
            n_fail += 1
        elif status == "WARN":
            n_warn += 1
        else:
            n_skip += 1

    print("=" * 60)
    print(f"Results: {n_pass} PASS, {n_fail} FAIL, {n_warn} WARN, {n_skip} SKIP")

    if n_fail > 0:
        print("\nVERDICT: FAIL — Do not use this dataset for analysis until issues are resolved.")
        sys.exit(1)
    elif n_warn > 0:
        print("\nVERDICT: PASS WITH WARNINGS — Review warnings before proceeding.")
        sys.exit(0)
    else:
        print("\nVERDICT: PASS — Dataset is ready for analysis.")
        sys.exit(0)


if __name__ == "__main__":
    main()
