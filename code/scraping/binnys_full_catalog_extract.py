"""
Binny's Full IPA Catalog Extraction via Algolia API
=====================================================
Extracts ALL IPAs from Binny's Algolia search index (~1,533 products).
Uses the hierarchical category filter "Beer > Ales > IPA" and paginates.

Collection date: 2026-02-14
Source: Binny's Algolia API (search-only key, client-side)
"""

import csv
import json
import os
import re
import sys
from datetime import datetime

import requests

# --- Configuration ---
APP_ID = os.environ.get("BINNYS_ALGOLIA_APP_ID", "")  # Binny's public search app id
API_KEY = os.environ.get("BINNYS_ALGOLIA_KEY", "")  # Binny's public search-only key
INDEX = "Products_Production"
ALGOLIA_URL = f"https://{APP_ID}-dsn.algolia.net/1/indexes/{INDEX}/query"
HEADERS = {
    "X-Algolia-Application-Id": APP_ID,
    "X-Algolia-API-Key": API_KEY,
    "Content-Type": "application/json",
}
IPA_FILTER = 'hierarchicalCategories.lvl2:"Beer > Ales > IPA"'
HITS_PER_PAGE = 1000

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUTPUT_PATH = os.path.join(PROJECT_ROOT, "data", "raw", "binnys_full_ipa_catalog.csv")
OUTPUT_JSON = os.path.join(PROJECT_ROOT, "data", "raw", "binnys_full_ipa_catalog.json")


def fetch_all_ipas():
    """Fetch all IPA products from Binny's Algolia index."""
    all_hits = []
    page = 0

    while True:
        payload = {
            "query": "",
            "hitsPerPage": HITS_PER_PAGE,
            "page": page,
            "filters": IPA_FILTER,
        }
        resp = requests.post(ALGOLIA_URL, headers=HEADERS, json=payload, timeout=30)
        resp.raise_for_status()
        data = resp.json()

        hits = data.get("hits", [])
        all_hits.extend(hits)

        nb_pages = data.get("nbPages", 0)
        nb_hits = data.get("nbHits", 0)
        print(f"  Page {page}: fetched {len(hits)} hits (total so far: {len(all_hits)}/{nb_hits})")

        page += 1
        if page >= nb_pages:
            break

    return all_hits


def parse_item_size(item_size_str):
    """Parse Algolia itemSize like '6 x 12Z' into (qty, size_oz).
    Returns (qty, size_oz) or (None, None) if unparseable.
    """
    if not item_size_str:
        return None, None
    # Multi-pack: "6 x 12Z", "4 x 16Z", "12 x 12Z"
    m = re.match(r"(\d+)\s*x\s*([\d.]+)Z", item_size_str)
    if m:
        return int(m.group(1)), float(m.group(2))
    # Single unit: "19.2Z", "16.9Z"
    m2 = re.match(r"([\d.]+)Z", item_size_str)
    if m2:
        return 1, float(m2.group(1))
    # Keg/barrel sizes
    if "GAL" in item_size_str or "BL" in item_size_str:
        return None, None
    return None, None


def extract_abv_ibu(description):
    """Extract ABV and IBU from product description text."""
    abv, ibu = None, None
    if not description:
        return abv, ibu

    # ABV patterns: "7% ABV", "7.5% ABV", "ABV: 7%", "7% Alc/Vol"
    abv_patterns = [
        r"([\d.]+)%?\s*ABV",
        r"ABV[:\s]*([\d.]+)%?",
        r"([\d.]+)%\s*(?:Alc|alcohol)",
        r"([\d.]+)\s*percent\s*(?:ABV|alcohol)",
    ]
    for pat in abv_patterns:
        m = re.search(pat, description, re.IGNORECASE)
        if m:
            val = float(m.group(1))
            # Sanity check: ABV should be between 2 and 15 for beer
            if 2.0 <= val <= 15.0:
                abv = val
                break

    # IBU patterns: "55 IBU", "IBU: 55", "IBUs: 55"
    ibu_patterns = [
        r"(\d+)\s*IBU",
        r"IBU[s]?[:\s]*(\d+)",
    ]
    for pat in ibu_patterns:
        m = re.search(pat, description, re.IGNORECASE)
        if m:
            val = int(m.group(1))
            if 0 <= val <= 200:
                ibu = val
                break

    return abv, ibu


def extract_product_record(hit):
    """Extract a flat record from an Algolia hit for CSV output."""
    item_size = hit.get("itemSize", "")
    qty, size_oz = parse_item_size(item_size)

    desc = hit.get("productDescriptionLong", "")
    abv, ibu = extract_abv_ibu(desc)

    # Price: use onlineStoreBestPrice as the primary
    price = hit.get("onlineStoreBestPrice")

    # In-stock stores count
    in_stock = hit.get("inStockStores", [])
    in_stock_count = len(in_stock) if isinstance(in_stock, list) else 0

    # Designations (seasonal, new, limited, etc.)
    designations = hit.get("designations", [])
    designations_str = "|".join(designations) if designations else ""

    # Hierarchical categories for substyle hints
    hier = hit.get("hierarchicalCategories", {})
    lvl2_cats = hier.get("lvl2", []) if isinstance(hier, dict) else []
    category_path = "|".join(lvl2_cats) if isinstance(lvl2_cats, list) else str(lvl2_cats)

    # Style from Algolia (Hazy IPA, IPA, Double IPA)
    style_hints = hier.get("lvl3", []) if isinstance(hier, dict) else []
    algolia_style = "|".join(style_hints) if isinstance(style_hints, list) else str(style_hints)

    return {
        "object_id": hit.get("objectID", ""),
        "product_name": hit.get("productName", ""),
        "brand_name": hit.get("productBrandName", ""),
        "price": price,
        "qty": qty,
        "size_oz": size_oz,
        "item_size_raw": item_size,
        "price_unit_label": hit.get("priceUnitLabel", ""),
        "abv": abv,
        "ibu": ibu,
        "product_varietal": hit.get("productVarietal", ""),
        "product_type": hit.get("productType", ""),
        "product_department": hit.get("productDepartment", ""),
        "category_path": category_path,
        "algolia_style": algolia_style,
        "country": hit.get("country", ""),
        "area": hit.get("area", ""),
        "region": hit.get("region", ""),
        "designations": designations_str,
        "image_url": hit.get("imageUrl", ""),
        "product_url": hit.get("productUrl", ""),
        "in_stock_store_count": in_stock_count,
        "is_sold_out": hit.get("isSoldOut", False),
        "is_in_store_only": hit.get("isInStoreOnly", False),
        "rating_number": hit.get("ratingNumber", ""),
        "reviews_amount": hit.get("reviewsAmount", ""),
        "description": desc[:500] if desc else "",  # Truncate long descriptions
        "collection_date": "2026-02-14",
    }


def compute_derived_fields(records):
    """Add computed fields to each record."""
    for rec in records:
        qty = rec.get("qty")
        size_oz = rec.get("size_oz")
        price = rec.get("price")

        if qty and size_oz and price:
            total_oz = qty * size_oz
            price_per_oz = price / total_oz if total_oz > 0 else None
            rec["total_oz"] = total_oz
            rec["price_per_oz"] = round(price_per_oz, 8) if price_per_oz else None
        else:
            rec["total_oz"] = None
            rec["price_per_oz"] = None

    return records


def print_summary(records):
    """Print summary statistics."""
    print("\n" + "=" * 70)
    print("EXTRACTION SUMMARY")
    print("=" * 70)
    print(f"Total products extracted: {len(records)}")

    # Price stats
    prices = [r["price"] for r in records if r["price"] is not None]
    print(f"\nPrice: {len(prices)} with data, {len(records) - len(prices)} missing")
    if prices:
        print(f"  Range: ${min(prices):.2f} - ${max(prices):.2f}")
        print(f"  Mean: ${sum(prices)/len(prices):.2f}")

    # ABV stats
    abvs = [r["abv"] for r in records if r["abv"] is not None]
    print(f"\nABV: {len(abvs)} with data ({len(abvs)/len(records)*100:.0f}%), {len(records) - len(abvs)} missing")
    if abvs:
        print(f"  Range: {min(abvs):.1f}% - {max(abvs):.1f}%")

    # IBU stats
    ibus = [r["ibu"] for r in records if r["ibu"] is not None]
    print(f"\nIBU: {len(ibus)} with data ({len(ibus)/len(records)*100:.0f}%), {len(records) - len(ibus)} missing")

    # Pack size distribution
    from collections import Counter
    sizes = Counter(r["item_size_raw"] for r in records if r["item_size_raw"])
    print(f"\nPack size distribution (top 10):")
    for size, count in sizes.most_common(10):
        print(f"  {size}: {count}")

    # Brand distribution
    brands = Counter(r["brand_name"] for r in records if r["brand_name"])
    print(f"\nUnique brands: {len(brands)}")
    print(f"Top 15 brands:")
    for brand, count in brands.most_common(15):
        print(f"  {brand}: {count}")

    # Varietal distribution
    varietals = Counter(r["product_varietal"] for r in records if r["product_varietal"])
    print(f"\nProduct varietal distribution:")
    for v, count in varietals.most_common():
        print(f"  {v}: {count}")

    # Designations
    all_desig = []
    for r in records:
        if r["designations"]:
            all_desig.extend(r["designations"].split("|"))
    desig_counts = Counter(all_desig)
    if desig_counts:
        print(f"\nDesignations:")
        for d, count in desig_counts.most_common():
            print(f"  {d}: {count}")

    # Image availability
    has_image = sum(1 for r in records if r["image_url"])
    print(f"\nImages: {has_image} with URLs ({has_image/len(records)*100:.0f}%)")

    # Sold out / availability
    sold_out = sum(1 for r in records if r["is_sold_out"])
    in_store = sum(1 for r in records if r["is_in_store_only"])
    print(f"\nAvailability: {sold_out} sold out, {in_store} in-store only")


def main():
    print("Binny's Full IPA Catalog Extraction")
    print(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Source: Algolia API ({APP_ID})")
    print(f"Filter: {IPA_FILTER}")
    print("=" * 70)

    # Fetch all hits
    print("\nFetching all IPA products...")
    raw_hits = fetch_all_ipas()
    print(f"\nTotal raw hits: {len(raw_hits)}")

    # Extract structured records
    print("\nExtracting structured data...")
    records = [extract_product_record(h) for h in raw_hits]

    # Compute derived fields
    records = compute_derived_fields(records)

    # Print summary
    print_summary(records)

    # Save CSV
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    fieldnames = [
        "object_id", "product_name", "brand_name",
        "price", "qty", "size_oz", "total_oz", "price_per_oz",
        "item_size_raw", "price_unit_label",
        "abv", "ibu",
        "product_varietal", "product_type", "product_department",
        "category_path", "algolia_style",
        "country", "area", "region",
        "designations",
        "image_url", "product_url",
        "in_stock_store_count", "is_sold_out", "is_in_store_only",
        "rating_number", "reviews_amount",
        "description", "collection_date",
    ]

    with open(OUTPUT_PATH, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)

    print(f"\nCSV saved: {OUTPUT_PATH}")

    # Also save raw JSON for reference
    with open(OUTPUT_JSON, "w") as f:
        json.dump(raw_hits, f, indent=2, default=str)
    print(f"JSON saved: {OUTPUT_JSON}")


if __name__ == "__main__":
    main()
