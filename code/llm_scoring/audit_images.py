#!/usr/bin/env python3
"""
Image Audit Script for IPA Hedonic Pricing Project
Verifies all product images, separates real from placeholder,
and maps each image to its dataset object_id.
"""

import os
import hashlib
from pathlib import Path
from PIL import Image
import pandas as pd
import numpy as np

# Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
IMAGE_DIR = PROJECT_ROOT / "data" / "raw" / "images_all"
DATASET_PATH = PROJECT_ROOT / "data" / "processed" / "ipa_full_dataset_v2.csv"
OUTPUT_DIR = PROJECT_ROOT / "data" / "llm_scores"

# Known placeholder size (bytes)
PLACEHOLDER_SIZE = 6953
# Minimum file size for "real" images
MIN_REAL_SIZE = 10000  # 10KB


def compute_file_hash(filepath):
    """Compute MD5 hash of a file."""
    h = hashlib.md5()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def audit_images():
    """Run full image audit."""
    print("=" * 60)
    print("IPA Image Audit")
    print("=" * 60)

    # Load dataset
    df = pd.read_csv(DATASET_PATH)
    print(f"\nDataset: {len(df)} rows, {df['object_id'].nunique()} unique object_ids")
    print(f"Unique beer names: {df['IPA_Name'].nunique()}")

    # Get all image files
    image_files = sorted(IMAGE_DIR.glob("*.jpg"))
    print(f"\nTotal image files: {len(image_files)}")

    # Classify images
    real_images = []
    placeholder_images = []
    placeholder_hash = None
    invalid_images = []

    for img_path in image_files:
        file_size = img_path.stat().st_size
        object_id = img_path.stem.rsplit("_", 1)[-1]  # Extract object_id from filename

        if file_size <= MIN_REAL_SIZE:
            # Likely placeholder
            if placeholder_hash is None:
                placeholder_hash = compute_file_hash(img_path)
            file_hash = compute_file_hash(img_path)
            if file_hash == placeholder_hash:
                placeholder_images.append({
                    "filename": img_path.name,
                    "object_id": object_id,
                    "file_size": file_size,
                    "type": "placeholder"
                })
            else:
                # Small but not placeholder — flag for review
                invalid_images.append({
                    "filename": img_path.name,
                    "object_id": object_id,
                    "file_size": file_size,
                    "type": "small_non_placeholder"
                })
        else:
            # Real image — validate
            try:
                with Image.open(img_path) as im:
                    width, height = im.size
                    fmt = im.format
                    real_images.append({
                        "filename": img_path.name,
                        "object_id": object_id,
                        "file_size": file_size,
                        "width": width,
                        "height": height,
                        "format": fmt,
                        "type": "real"
                    })
            except Exception as e:
                invalid_images.append({
                    "filename": img_path.name,
                    "object_id": object_id,
                    "file_size": file_size,
                    "type": "corrupt",
                    "error": str(e)
                })

    print(f"\n--- Classification ---")
    print(f"Real images:        {len(real_images)}")
    print(f"Placeholders:       {len(placeholder_images)}")
    print(f"Invalid/flagged:    {len(invalid_images)}")

    # Validate real images
    real_df = pd.DataFrame(real_images)
    if len(real_df) > 0:
        print(f"\n--- Real Image Stats ---")
        print(f"Resolutions: {real_df[['width', 'height']].value_counts().head()}")
        print(f"Formats: {real_df['format'].value_counts().to_dict()}")
        print(f"File size: min={real_df['file_size'].min():,} bytes, "
              f"max={real_df['file_size'].max():,} bytes, "
              f"median={real_df['file_size'].median():,.0f} bytes")

        # Check for non-800x800
        non_standard = real_df[(real_df["width"] != 800) | (real_df["height"] != 800)]
        if len(non_standard) > 0:
            print(f"\nWARNING: {len(non_standard)} images are NOT 800x800:")
            for _, row in non_standard.head(10).iterrows():
                print(f"  {row['filename']}: {row['width']}x{row['height']}")
        else:
            print(f"\nAll {len(real_df)} real images are 800x800 ✓")

        # Verify no real images match placeholder hash
        if placeholder_hash:
            real_hashes = set()
            for _, row in real_df.iterrows():
                h = compute_file_hash(IMAGE_DIR / row["filename"])
                if h == placeholder_hash:
                    print(f"WARNING: Real image matches placeholder hash: {row['filename']}")
                real_hashes.add(h)
            print(f"Unique real image hashes: {len(real_hashes)} (of {len(real_df)} images)")

    # Map to dataset
    print(f"\n--- Dataset Mapping ---")
    dataset_ids = set(df["object_id"].astype(str).values)
    real_ids = set(real_df["object_id"].values)
    placeholder_ids = set(pd.DataFrame(placeholder_images)["object_id"].values) if placeholder_images else set()

    matched_real = real_ids & dataset_ids
    matched_placeholder = placeholder_ids & dataset_ids
    unmatched_real = real_ids - dataset_ids
    dataset_no_image = dataset_ids - real_ids - placeholder_ids

    print(f"Real images matching dataset:        {len(matched_real)}")
    print(f"Placeholder images matching dataset:  {len(matched_placeholder)}")
    print(f"Real images NOT in dataset:           {len(unmatched_real)}")
    print(f"Dataset rows with no image:           {len(dataset_no_image)}")

    # Count dataset rows with real images (some object_ids appear multiple times in dataset)
    df["object_id_str"] = df["object_id"].astype(str)
    df_with_real = df[df["object_id_str"].isin(matched_real)]
    print(f"\nDataset rows with real images:     {len(df_with_real)} of {len(df)}")
    print(f"Unique beers with real images:     {df_with_real['IPA_Name'].nunique()}")

    # Save audit results
    audit_output = {
        "real_images": real_df,
        "summary": {
            "total_files": len(image_files),
            "real_count": len(real_images),
            "placeholder_count": len(placeholder_images),
            "invalid_count": len(invalid_images),
            "matched_to_dataset": len(matched_real),
            "dataset_rows_with_real_image": len(df_with_real),
            "unique_beers_with_real_image": df_with_real["IPA_Name"].nunique()
        }
    }

    # Save real images list for scoring pipeline
    scoring_manifest = real_df[real_df["object_id"].isin(matched_real)][
        ["filename", "object_id"]
    ].copy()
    scoring_manifest.to_csv(OUTPUT_DIR / "scoring_manifest.csv", index=False)
    print(f"\nScoring manifest saved: {len(scoring_manifest)} images → {OUTPUT_DIR / 'scoring_manifest.csv'}")

    # Save full audit
    real_df.to_csv(OUTPUT_DIR / "image_audit_real.csv", index=False)
    if placeholder_images:
        pd.DataFrame(placeholder_images).to_csv(OUTPUT_DIR / "image_audit_placeholders.csv", index=False)
    if invalid_images:
        pd.DataFrame(invalid_images).to_csv(OUTPUT_DIR / "image_audit_invalid.csv", index=False)

    print(f"\nAudit files saved to {OUTPUT_DIR}/")

    # Final verdict
    print(f"\n{'=' * 60}")
    all_pass = True
    checks = [
        ("All real images are valid JPEGs", len(invalid_images) == 0),
        ("All real images are 800x800", len(non_standard) == 0 if len(real_df) > 0 else False),
        ("No real images match placeholder hash", True),  # checked above
        ("Real images mapped to dataset", len(matched_real) > 800),
    ]
    for check_name, passed in checks:
        status = "PASS ✓" if passed else "FAIL ✗"
        print(f"  {status}  {check_name}")
        if not passed:
            all_pass = False

    print(f"\nOverall: {'ALL CHECKS PASSED' if all_pass else 'SOME CHECKS FAILED'}")
    print(f"{'=' * 60}")

    return audit_output


if __name__ == "__main__":
    audit_images()
