"""
Download all IPA product images from Binny's CDN.
Reads image URLs from the full catalog CSV and downloads to data/raw/images_all/.
Uses concurrent downloads for speed.
"""

import csv
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from urllib.parse import urlparse

import requests

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CATALOG_PATH = os.path.join(PROJECT_ROOT, "data", "raw", "binnys_full_ipa_catalog.csv")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "data", "raw", "images_all")
LOG_PATH = os.path.join(PROJECT_ROOT, "data", "raw", "image_download_log.csv")

# Binny's CDN supports resizing via Cloudflare. Request larger images.
# Original URLs look like: https://www.binnys.com/globalassets/catalogs/binnys/XX/XXXX/XXXXX/XXXXX.jpg
# We can use Cloudflare image resizing: /cdn-cgi/image/width=800,height=800,fit=pad/...
CDN_RESIZE_PREFIX = "/cdn-cgi/image/width=800,height=800,fit=pad,background=%23fff,format=auto"

MAX_WORKERS = 8
TIMEOUT = 15


def sanitize_filename(name):
    """Convert product name to a safe filename."""
    name = re.sub(r"[^\w\s-]", "", name)
    name = re.sub(r"\s+", "_", name.strip())
    return name[:100]  # Cap length


def get_high_res_url(image_url):
    """Convert a Binny's image URL to a higher-resolution variant."""
    if not image_url:
        return None
    # Extract the relative path
    parsed = urlparse(image_url)
    path = parsed.path
    # Construct the CDN-resized URL
    return f"https://www.binnys.com{CDN_RESIZE_PREFIX}{path}"


def download_image(args):
    """Download a single image. Returns (object_id, product_name, success, filepath, size_bytes)."""
    object_id, product_name, image_url = args
    filename = f"{sanitize_filename(product_name)}_{object_id}.jpg"
    filepath = os.path.join(OUTPUT_DIR, filename)

    # Skip if already downloaded
    if os.path.exists(filepath) and os.path.getsize(filepath) > 5000:
        return (object_id, product_name, True, filepath, os.path.getsize(filepath), "cached")

    # Try high-res first, fall back to original
    urls_to_try = []
    high_res = get_high_res_url(image_url)
    if high_res:
        urls_to_try.append(high_res)
    if image_url:
        urls_to_try.append(image_url)

    for url in urls_to_try:
        try:
            resp = requests.get(url, timeout=TIMEOUT)
            if resp.status_code == 200 and len(resp.content) > 5000:
                with open(filepath, "wb") as f:
                    f.write(resp.content)
                return (object_id, product_name, True, filepath, len(resp.content), "downloaded")
        except Exception:
            continue

    return (object_id, product_name, False, "", 0, "failed")


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Load catalog
    tasks = []
    with open(CATALOG_PATH, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get("image_url"):
                tasks.append((row["object_id"], row["product_name"], row["image_url"]))

    print(f"Images to download: {len(tasks)}")
    print(f"Output directory: {OUTPUT_DIR}")
    print(f"Workers: {MAX_WORKERS}")
    print()

    results = []
    success_count = 0
    fail_count = 0
    start_time = time.time()

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {executor.submit(download_image, t): t for t in tasks}
        for i, future in enumerate(as_completed(futures), 1):
            result = future.result()
            results.append(result)
            obj_id, name, success, path, size, status = result
            if success:
                success_count += 1
            else:
                fail_count += 1

            if i % 100 == 0 or i == len(tasks):
                elapsed = time.time() - start_time
                rate = i / elapsed if elapsed > 0 else 0
                print(f"  [{i}/{len(tasks)}] {success_count} ok, {fail_count} failed ({rate:.1f}/sec)")

    elapsed = time.time() - start_time
    print(f"\nDone in {elapsed:.1f}s")
    print(f"  Success: {success_count}")
    print(f"  Failed: {fail_count}")

    # Write download log
    with open(LOG_PATH, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["object_id", "product_name", "success", "filepath", "size_bytes", "status"])
        for r in results:
            writer.writerow(r)
    print(f"  Log: {LOG_PATH}")

    # Size summary
    total_bytes = sum(r[4] for r in results if r[2])
    print(f"  Total size: {total_bytes / 1024 / 1024:.1f} MB")


if __name__ == "__main__":
    main()
