#!/usr/bin/env python3
"""
Scoring Guardrails — Run periodically during batch scoring to catch errors early.
Usage: .venv/bin/python3 code/llm_scoring/validate_scoring_progress.py
"""

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
SCORES_DIR = PROJECT_ROOT / "data" / "llm_scores" / "claude_raw"
MANIFEST_PATH = PROJECT_ROOT / "data" / "llm_scores" / "scoring_manifest.csv"

DIMS = [
    "color_harmony", "typography", "artwork", "premiumness",
    "modernity", "complexity", "brand_identity", "professional_polish"
]


def validate_all_scores(run_num=1):
    """Run comprehensive validation on all scored files."""
    pattern = f"*_run{run_num}.json"
    files = sorted(SCORES_DIR.glob(pattern))

    if not files:
        print(f"No files found for run {run_num}")
        return False

    print(f"{'=' * 70}")
    print(f"SCORING GUARDRAILS CHECK — Run {run_num}")
    print(f"{'=' * 70}")
    print(f"Files found: {len(files)}")

    # Track issues
    issues = []
    all_scores = {d: [] for d in DIMS}
    product_descriptions = []
    valid_count = 0
    invalid_count = 0

    for f in files:
        obj_id = f.stem.replace(f"_run{run_num}", "")

        try:
            with open(f) as fh:
                data = json.load(fh)
        except json.JSONDecodeError as e:
            issues.append(f"JSON PARSE ERROR: {f.name} — {e}")
            invalid_count += 1
            continue

        # Check structure
        if "evaluations" not in data:
            issues.append(f"MISSING evaluations: {f.name}")
            invalid_count += 1
            continue

        evals = data["evaluations"]
        if evals is None:
            issues.append(f"NULL evaluations: {f.name}")
            invalid_count += 1
            continue
        missing_dims = [d for d in DIMS if d not in evals]
        if missing_dims:
            issues.append(f"MISSING DIMS in {f.name}: {missing_dims}")
            invalid_count += 1
            continue

        # Check each dimension
        dim_ok = True
        for dim in DIMS:
            score = evals[dim].get("score")
            if not isinstance(score, int) or score < 1 or score > 10:
                issues.append(f"INVALID SCORE in {f.name} {dim}: {score}")
                dim_ok = False
            else:
                all_scores[dim].append(score)

        if dim_ok:
            valid_count += 1

        # Check product description
        desc = data.get("product_description", "")
        product_descriptions.append(desc)
        if not desc or len(desc) < 5:
            issues.append(f"EMPTY/SHORT description: {f.name}")

    # === REPORT ===
    print(f"\n--- Parsing Results ---")
    print(f"Valid:   {valid_count}")
    print(f"Invalid: {invalid_count}")
    pct_valid = valid_count / len(files) * 100 if files else 0
    status = "PASS" if pct_valid > 99 else "WARN" if pct_valid > 95 else "FAIL"
    print(f"Rate:    {pct_valid:.1f}%  [{status}]")

    if valid_count == 0:
        print("\nNO VALID SCORES — cannot continue analysis")
        return False

    # Score distribution check
    print(f"\n--- Score Distribution (N={valid_count}) ---")
    all_flat = []
    print(f"{'Dimension':<22} {'Mean':>6} {'SD':>6} {'Min':>4} {'Max':>4} {'%5-6':>6} {'%<=3':>6} {'%>=8':>6}")
    print("-" * 65)
    for dim in DIMS:
        scores = np.array(all_scores[dim])
        if len(scores) == 0:
            continue
        pct_56 = np.sum((scores >= 5) & (scores <= 6)) / len(scores) * 100
        pct_low = np.sum(scores <= 3) / len(scores) * 100
        pct_high = np.sum(scores >= 8) / len(scores) * 100
        print(f"{dim:<22} {scores.mean():>6.2f} {scores.std():>6.2f} {scores.min():>4} {scores.max():>4} {pct_56:>5.1f}% {pct_low:>5.1f}% {pct_high:>5.1f}%")
        all_flat.extend(scores.tolist())

    all_flat = np.array(all_flat)
    print(f"\n{'OVERALL':<22} {all_flat.mean():>6.2f} {all_flat.std():>6.2f} {all_flat.min():>4} {all_flat.max():>4}")

    # Distribution health check
    print(f"\n--- Distribution Health ---")
    score_counts = Counter(all_flat.astype(int))
    total_scores = len(all_flat)
    for s in range(1, 11):
        count = score_counts.get(s, 0)
        pct = count / total_scores * 100
        bar = "#" * int(pct)
        print(f"  {s:>2}: {count:>5} ({pct:>5.1f}%) {bar}")

    # GUARDRAIL 1: Score range check
    effective_range = all_flat.max() - all_flat.min()
    range_ok = effective_range >= 5
    print(f"\nEffective range: {effective_range} {'PASS' if range_ok else 'FAIL — scores too compressed!'}")

    # GUARDRAIL 2: Central tendency check
    pct_in_56 = np.sum((all_flat >= 5) & (all_flat <= 6)) / len(all_flat) * 100
    ct_ok = pct_in_56 < 60
    print(f"% in 5-6 range: {pct_in_56:.1f}% {'PASS (<60%)' if ct_ok else 'WARN — heavy central tendency'}")

    # GUARDRAIL 3: All-same-score check (catastrophic failure)
    for dim in DIMS:
        scores = all_scores[dim]
        if len(scores) > 10:
            unique_scores = len(set(scores))
            if unique_scores <= 2:
                issues.append(f"CATASTROPHIC: {dim} has only {unique_scores} unique values across {len(scores)} images!")

    # GUARDRAIL 4: Product description quality (spot-check for hallucination)
    if product_descriptions:
        empty_descs = sum(1 for d in product_descriptions if not d or len(d) < 5)
        print(f"Product descriptions: {len(product_descriptions) - empty_descs} OK, {empty_descs} empty/short")

        # Check for repeated descriptions (sign of template/hallucination)
        desc_counts = Counter(product_descriptions)
        most_common = desc_counts.most_common(3)
        for desc, count in most_common:
            if count > 2:
                issues.append(f"REPEATED description ({count}x): '{desc[:60]}...'")

    # Summary
    print(f"\n{'=' * 70}")
    if issues:
        print(f"ISSUES FOUND: {len(issues)}")
        for issue in issues[:20]:  # Show first 20
            print(f"  - {issue}")
        if len(issues) > 20:
            print(f"  ... and {len(issues) - 20} more")
    else:
        print("ALL GUARDRAILS PASSED")
    print(f"{'=' * 70}")

    all_pass = (invalid_count == 0 and range_ok and len(issues) == 0)
    return all_pass


if __name__ == "__main__":
    run = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    result = validate_all_scores(run)
    if not result:
        print("\n*** STOP AND INVESTIGATE BEFORE CONTINUING ***")
