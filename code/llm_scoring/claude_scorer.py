#!/usr/bin/env python3
"""
Claude Scoring Pipeline for IPA Packaging Design
Scores images using Claude Code subagents (Read tool + scoring prompt).
Saves individual JSON results with checkpointing.

Usage:
    python3 claude_scorer.py --mode pilot     # Score 10 pilot images
    python3 claude_scorer.py --mode full      # Score all 844 images
    python3 claude_scorer.py --run 1          # Run number (1 or 2)
    python3 claude_scorer.py --check-progress # Show progress stats
"""

import json
import os
import random
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
IMAGE_DIR = PROJECT_ROOT / "data" / "raw" / "images_all"
SCORES_DIR = PROJECT_ROOT / "data" / "llm_scores" / "claude_raw"
MANIFEST_PATH = PROJECT_ROOT / "data" / "llm_scores" / "scoring_manifest.csv"
PROMPT_PATH = PROJECT_ROOT / "code" / "llm_scoring" / "scoring_prompt.txt"
PROGRESS_PATH = PROJECT_ROOT / "data" / "llm_scores" / "claude_progress.csv"

# Pilot anchor images (object_ids) - selected based on visual inspection in planning
PILOT_ANCHORS = {
    "low": None,       # Hailstorm Prairie Madness - will resolve from manifest
    "below_mid": None, # Sierra Nevada Torpedo
    "mid": None,       # Goose Island IPA
    "above_mid": None, # 4 Hands Incarnation
    "high": None,      # Phase Three Soft Skies
}

# Search patterns for anchor images
ANCHOR_PATTERNS = {
    "low": "Hailstorm",
    "below_mid": "Sierra_Nevada_Torpedo",
    "mid": "Goose_Island_IPA",
    "above_mid": "4_Hands",
    "high": "Phase_Three",
}


def load_manifest():
    """Load scoring manifest (844 images mapped to dataset)."""
    return pd.read_csv(MANIFEST_PATH)


def load_prompt():
    """Load the master scoring prompt."""
    with open(PROMPT_PATH, "r") as f:
        return f.read()


def get_pilot_images(manifest_df, seed=42):
    """Select 10 pilot images: 5 anchors + 5 random."""
    # Find anchor images by pattern matching on filename
    anchors = []
    for level, pattern in ANCHOR_PATTERNS.items():
        matches = manifest_df[manifest_df["filename"].str.contains(pattern, case=False)]
        if len(matches) > 0:
            anchors.append(matches.iloc[0])
            print(f"  Anchor ({level}): {matches.iloc[0]['filename']}")
        else:
            print(f"  WARNING: No match for anchor pattern '{pattern}'")

    anchor_ids = set(row["object_id"] for row in anchors)

    # Select 5 random non-anchor images
    non_anchors = manifest_df[~manifest_df["object_id"].isin(anchor_ids)]
    random.seed(seed)
    random_picks = non_anchors.sample(n=5, random_state=seed)

    pilot_df = pd.concat([pd.DataFrame(anchors), random_picks], ignore_index=True)
    return pilot_df


def get_completed_ids(run_num):
    """Get set of object_ids already scored for this run."""
    completed = set()
    for json_file in SCORES_DIR.glob(f"*_run{run_num}.json"):
        try:
            with open(json_file) as f:
                data = json.load(f)
            # Verify it has all 8 dimensions
            if "evaluations" in data and len(data["evaluations"]) == 8:
                obj_id = json_file.stem.replace(f"_run{run_num}", "")
                completed.add(obj_id)
        except (json.JSONDecodeError, KeyError):
            pass  # Invalid file, will be re-scored
    return completed


def validate_score_json(data):
    """Validate that a scoring JSON has all required fields."""
    required_dims = [
        "color_harmony", "typography", "artwork", "premiumness",
        "modernity", "complexity", "brand_identity", "professional_polish"
    ]

    if "evaluations" not in data:
        return False, "Missing 'evaluations' key"

    evals = data["evaluations"]
    for dim in required_dims:
        if dim not in evals:
            return False, f"Missing dimension '{dim}'"
        if "score" not in evals[dim]:
            return False, f"Missing 'score' in dimension '{dim}'"
        score = evals[dim]["score"]
        if not isinstance(score, int) or score < 1 or score > 10:
            return False, f"Invalid score {score} in dimension '{dim}'"

    return True, "OK"


def check_progress():
    """Display current scoring progress."""
    manifest = load_manifest()
    total = len(manifest)

    for run_num in [1, 2]:
        completed = get_completed_ids(run_num)
        pct = len(completed) / total * 100 if total > 0 else 0
        print(f"Run {run_num}: {len(completed)}/{total} ({pct:.1f}%) completed")

    # Check for any invalid files
    invalid = 0
    for json_file in SCORES_DIR.glob("*.json"):
        try:
            with open(json_file) as f:
                data = json.load(f)
            valid, msg = validate_score_json(data)
            if not valid:
                invalid += 1
                print(f"  Invalid: {json_file.name} — {msg}")
        except json.JSONDecodeError:
            invalid += 1
            print(f"  Invalid JSON: {json_file.name}")

    if invalid > 0:
        print(f"\n{invalid} invalid score files found")
    else:
        print(f"\nAll score files are valid")


def consolidate_scores(run_num=None):
    """Consolidate individual JSON scores into a single CSV."""
    rows = []
    pattern = f"*_run{run_num}.json" if run_num else "*.json"

    for json_file in sorted(SCORES_DIR.glob(pattern)):
        try:
            with open(json_file) as f:
                data = json.load(f)

            valid, msg = validate_score_json(data)
            if not valid:
                continue

            # Parse run number and object_id from filename
            stem = json_file.stem
            run = int(stem.split("_run")[1]) if "_run" in stem else 0
            obj_id = stem.replace(f"_run{run}", "")

            row = {
                "object_id": obj_id,
                "run": run,
                "model": "claude",
                "product_description": data.get("product_description", ""),
            }

            for dim, eval_data in data["evaluations"].items():
                row[f"{dim}_score"] = eval_data["score"]
                row[f"{dim}_weakness"] = eval_data.get("weakness", eval_data.get("description", ""))
                row[f"{dim}_strength"] = eval_data.get("strength", "")

            rows.append(row)
        except (json.JSONDecodeError, KeyError) as e:
            print(f"Error reading {json_file.name}: {e}")

    if rows:
        df = pd.DataFrame(rows)
        output_path = PROJECT_ROOT / "data" / "llm_scores" / "claude_scores_all.csv"
        df.to_csv(output_path, index=False)
        print(f"Consolidated {len(df)} scores to {output_path}")
        return df
    else:
        print("No valid scores to consolidate")
        return pd.DataFrame()


def print_pilot_summary(pilot_df):
    """Print summary statistics for pilot scores."""
    dims = [
        "color_harmony", "typography", "artwork", "premiumness",
        "modernity", "complexity", "brand_identity", "professional_polish"
    ]

    # Load all pilot scores
    rows = []
    for _, img in pilot_df.iterrows():
        for run in [1, 2]:
            json_path = SCORES_DIR / f"{img['object_id']}_run{run}.json"
            if json_path.exists():
                with open(json_path) as f:
                    data = json.load(f)
                row = {"object_id": str(img["object_id"]), "run": run, "filename": img["filename"]}
                for dim in dims:
                    row[f"{dim}_score"] = data["evaluations"][dim]["score"]
                rows.append(row)

    if not rows:
        print("No pilot scores found")
        return

    score_df = pd.DataFrame(rows)
    score_cols = [f"{d}_score" for d in dims]

    print("\n" + "=" * 70)
    print("PILOT SCORING SUMMARY")
    print("=" * 70)

    # Per-image scores
    print("\n--- Per-Image Scores (Run 1 | Run 2) ---")
    for obj_id in pilot_df["object_id"].astype(str).values:
        r1 = score_df[(score_df["object_id"] == obj_id) & (score_df["run"] == 1)]
        r2 = score_df[(score_df["object_id"] == obj_id) & (score_df["run"] == 2)]
        fname = pilot_df[pilot_df["object_id"].astype(str) == obj_id]["filename"].iloc[0]
        short_name = fname.replace(".jpg", "")[:40]

        if len(r1) > 0 and len(r2) > 0:
            scores1 = [r1.iloc[0][c] for c in score_cols]
            scores2 = [r2.iloc[0][c] for c in score_cols]
            avg1 = sum(scores1) / len(scores1)
            avg2 = sum(scores2) / len(scores2)
            print(f"  {short_name:<40}  R1 avg: {avg1:.1f}  R2 avg: {avg2:.1f}  |  {scores1} | {scores2}")

    # Per-dimension statistics
    print("\n--- Per-Dimension Statistics ---")
    print(f"  {'Dimension':<22} {'Mean':>6} {'SD':>6} {'Min':>5} {'Max':>5} {'Range':>6}")
    for dim in dims:
        col = f"{dim}_score"
        vals = score_df[col]
        print(f"  {dim:<22} {vals.mean():>6.2f} {vals.std():>6.2f} {vals.min():>5} {vals.max():>5} {vals.max()-vals.min():>6}")

    # Test-retest reliability
    print("\n--- Test-Retest Reliability ---")
    from scipy import stats
    r1_scores = score_df[score_df["run"] == 1].sort_values("object_id")
    r2_scores = score_df[score_df["run"] == 2].sort_values("object_id")

    if len(r1_scores) == len(r2_scores) and len(r1_scores) > 2:
        for dim in dims:
            col = f"{dim}_score"
            r, p = stats.pearsonr(r1_scores[col].values, r2_scores[col].values)
            status = "✓" if r > 0.80 else "⚠" if r > 0.60 else "✗"
            print(f"  {dim:<22} r = {r:.3f}  (p = {p:.4f}) {status}")

    print("\n" + "=" * 70)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["pilot", "full"], default="pilot")
    parser.add_argument("--run", type=int, default=1)
    parser.add_argument("--check-progress", action="store_true")
    parser.add_argument("--consolidate", action="store_true")
    parser.add_argument("--pilot-summary", action="store_true")
    args = parser.parse_args()

    if args.check_progress:
        check_progress()
    elif args.consolidate:
        consolidate_scores(args.run if args.run else None)
    elif args.pilot_summary:
        manifest = load_manifest()
        pilot_images = get_pilot_images(manifest)
        print_pilot_summary(pilot_images)
    else:
        manifest = load_manifest()
        if args.mode == "pilot":
            images = get_pilot_images(manifest)
        else:
            images = manifest

        print(f"\nMode: {args.mode}, Run: {args.run}")
        print(f"Images to score: {len(images)}")

        completed = get_completed_ids(args.run)
        remaining = images[~images["object_id"].astype(str).isin(completed)]
        print(f"Already completed: {len(images) - len(remaining)}")
        print(f"Remaining: {len(remaining)}")

        # Output the list of images to score (for the orchestrating process)
        for _, row in remaining.iterrows():
            print(f"SCORE: {row['filename']} {row['object_id']}")
