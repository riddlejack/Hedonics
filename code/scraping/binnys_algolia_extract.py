"""
Binny's Algolia Data Extraction for IPA Hedonic Pricing Study
==============================================================
Queries Binny's Algolia search index to extract pricing and product data
for expansion candidate IPAs.

Credentials extracted from Binny's client-side JavaScript (search-only key).
Collection date: 2026-02-14
"""

import csv
import json
import os
import re
import time

import requests

# --- Algolia Configuration ---
APP_ID = os.environ.get("BINNYS_ALGOLIA_APP_ID", "")  # Binny's public search app id
API_KEY = os.environ.get("BINNYS_ALGOLIA_KEY", "")  # Binny's public search-only key
INDEX = "Products_Production"
ALGOLIA_URL = f"https://{APP_ID}-dsn.algolia.net/1/indexes/{INDEX}/query"
HEADERS = {
    "X-Algolia-Application-Id": APP_ID,
    "X-Algolia-API-Key": API_KEY,
    "Content-Type": "application/json",
}

# Preferred pack sizes (in order of preference, matching existing data distribution)
# Existing data: 6x12oz (46 obs), 4x16oz (32 obs), 12x12oz (16 obs), 15x12oz (4 obs)
PREFERRED_SIZES = ["6 x 12Z", "4 x 16Z", "12 x 12Z", "15 x 12Z", "4 x 12Z"]

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CANDIDATES_PATH = os.path.join(PROJECT_ROOT, "data", "raw", "expansion_candidates.csv")
OUTPUT_PATH = os.path.join(PROJECT_ROOT, "data", "raw", "binnys_expansion_data.csv")


def query_algolia(search_query, hits_per_page=10):
    """Query Binny's Algolia index. Returns list of hits."""
    payload = {"query": search_query, "hitsPerPage": hits_per_page}
    try:
        resp = requests.post(ALGOLIA_URL, headers=HEADERS, json=payload, timeout=15)
        resp.raise_for_status()
        return resp.json().get("hits", [])
    except Exception as e:
        print(f"  ERROR querying Algolia: {e}")
        return []


def parse_item_size(item_size_str):
    """Parse Algolia itemSize like '6 x 12Z' into (qty, size_oz)."""
    if not item_size_str:
        return None, None
    m = re.match(r"(\d+)\s*x\s*([\d.]+)Z", item_size_str)
    if m:
        return int(m.group(1)), float(m.group(2))
    # Single unit like "19.2Z"
    m2 = re.match(r"([\d.]+)Z", item_size_str)
    if m2:
        return 1, float(m2.group(1))
    return None, None


def extract_abv_ibu(description):
    """Extract ABV and IBU from product description text."""
    abv, ibu = None, None
    if not description:
        return abv, ibu
    abv_match = re.search(r"([\d.]+)%?\s*ABV", description, re.IGNORECASE)
    ibu_match = re.search(r"(\d+)\s*IBU", description, re.IGNORECASE)
    if abv_match:
        abv = float(abv_match.group(1))
    if ibu_match:
        ibu = int(ibu_match.group(1))
    return abv, ibu


def is_beer(hit):
    """Check if a hit is a beer product (not wine/spirits/accessories)."""
    dept = (hit.get("productDepartment") or "").lower()
    varietal = (hit.get("productVarietal") or "").lower()
    categories = str(hit.get("hierarchicalCategories", {}))
    return dept == "beer" or "ipa" in varietal or "ale" in varietal or "beer" in categories.lower()


def pick_best_hit(hits, target_name, target_brewery):
    """From multiple Algolia hits, pick the best match for our candidate.

    Strategy:
    1. Filter to beer products only
    2. Filter by brand name similarity to target brewery
    3. Prefer pack sizes matching existing data distribution
    4. Among equal matches, prefer higher price (larger packs) for price variation
    """
    beer_hits = [h for h in hits if is_beer(h)]
    if not beer_hits:
        return None, "not_found"

    # Score each hit
    scored = []
    target_name_lower = target_name.lower()
    target_brewery_lower = target_brewery.lower()

    for h in beer_hits:
        score = 0
        name = (h.get("productName") or "").lower()
        brand = (h.get("productBrandName") or "").lower()
        item_size = h.get("itemSize", "")

        # Name similarity
        target_words = set(target_name_lower.split())
        name_words = set(name.split())
        overlap = len(target_words & name_words)
        score += overlap * 10

        # Brand match
        if target_brewery_lower in brand or brand in target_brewery_lower:
            score += 50
        # Partial brand match
        elif any(w in brand for w in target_brewery_lower.split() if len(w) > 3):
            score += 25

        # Pack size preference
        for i, pref in enumerate(PREFERRED_SIZES):
            if item_size == pref:
                score += (len(PREFERRED_SIZES) - i) * 5
                break

        # Penalize non-IPA items
        varietal = (h.get("productVarietal") or "").lower()
        if "ipa" not in varietal and "ale" not in varietal:
            score -= 20

        scored.append((score, h))

    scored.sort(key=lambda x: x[0], reverse=True)
    best_score, best_hit = scored[0]

    # Determine match quality
    best_name = (best_hit.get("productName") or "").lower()
    best_brand = (best_hit.get("productBrandName") or "").lower()

    if best_score >= 60:
        match_quality = "exact"
    elif best_score >= 30:
        match_quality = "partial"
    else:
        match_quality = "weak"

    return best_hit, match_quality


def extract_product_data(hit):
    """Extract structured data from an Algolia hit."""
    item_size = hit.get("itemSize", "")
    qty, size_oz = parse_item_size(item_size)

    # Get price: use onlineStoreBestPrice
    price = hit.get("onlineStoreBestPrice")

    # Extract ABV/IBU from description
    desc = hit.get("productDescriptionLong", "")
    abv, ibu = extract_abv_ibu(desc)

    return {
        "binnys_name": hit.get("productName", ""),
        "binnys_brand": hit.get("productBrandName", ""),
        "price": price,
        "qty": qty,
        "size_oz": size_oz,
        "item_size_raw": item_size,
        "price_unit_label": hit.get("priceUnitLabel", ""),
        "abv_from_binnys": abv,
        "ibu_from_binnys": ibu,
        "image_url": hit.get("imageUrl", ""),
        "product_url": hit.get("productUrl", ""),
        "object_id": hit.get("objectID", ""),
        "product_varietal": hit.get("productVarietal", ""),
        "in_stock_stores": len(hit.get("inStockStores", [])),
        "is_sold_out": hit.get("isSoldOut", False),
    }


def generate_search_queries(ipa_name, brewery):
    """Generate multiple search queries for a beer, from most to least specific."""
    queries = []

    # Full name as-is
    queries.append(ipa_name)

    # Remove common suffixes
    simplified = ipa_name
    for suffix in [" IPA", " Pale Ale", " India Pale Ale"]:
        simplified = simplified.replace(suffix, "")
    if simplified != ipa_name:
        queries.append(simplified)

    # Brewery + key words from name
    name_without_brewery = ipa_name
    for bw in brewery.split():
        name_without_brewery = name_without_brewery.replace(bw, "").strip()
    if name_without_brewery:
        queries.append(f"{brewery} {name_without_brewery}")

    # Just the brewery + first distinctive word
    words = [w for w in name_without_brewery.split() if len(w) > 3]
    if words:
        queries.append(f"{brewery} {words[0]}")

    return queries


def main():
    # Load candidates
    candidates = []
    with open(CANDIDATES_PATH, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            candidates.append(row)

    print(f"Loaded {len(candidates)} expansion candidates")
    print(f"Collection date: 2026-02-14")
    print(f"Source: Binny's Algolia API (search-only key)")
    print("=" * 70)

    results = []
    found_count = 0
    not_found = []

    for i, cand in enumerate(candidates):
        ipa_name = cand["IPA_Name"]
        brewery = cand["brewery"]
        substyle = cand["estimated_substyle"]
        brewery_size = cand["estimated_brewery_size"]

        print(f"\n[{i+1}/{len(candidates)}] {ipa_name} ({brewery})")

        # Try multiple search queries
        queries = generate_search_queries(ipa_name, brewery)
        best_hit = None
        match_quality = "not_found"

        for q in queries:
            hits = query_algolia(q)
            if hits:
                best_hit, match_quality = pick_best_hit(hits, ipa_name, brewery)
                if best_hit and match_quality in ("exact", "partial"):
                    print(f"  Query: '{q}' → {match_quality} match: {best_hit.get('productName')}")
                    break
            time.sleep(0.2)  # Rate limit

        if best_hit and match_quality != "not_found":
            data = extract_product_data(best_hit)
            found_count += 1
            result = {
                "candidate_name": ipa_name,
                "candidate_brewery": brewery,
                "estimated_substyle": substyle,
                "estimated_brewery_size": brewery_size,
                "match_quality": match_quality,
                **data,
            }
            results.append(result)
            print(f"  → {data['binnys_name']} | ${data['price']} | {data['item_size_raw']} | ABV={data['abv_from_binnys']} | IBU={data['ibu_from_binnys']}")
        else:
            print(f"  → NOT FOUND on Binny's")
            not_found.append(cand)
            results.append({
                "candidate_name": ipa_name,
                "candidate_brewery": brewery,
                "estimated_substyle": substyle,
                "estimated_brewery_size": brewery_size,
                "match_quality": "not_found",
                "binnys_name": "",
                "binnys_brand": "",
                "price": "",
                "qty": "",
                "size_oz": "",
                "item_size_raw": "",
                "price_unit_label": "",
                "abv_from_binnys": "",
                "ibu_from_binnys": "",
                "image_url": "",
                "product_url": "",
                "object_id": "",
                "product_varietal": "",
                "in_stock_stores": 0,
                "is_sold_out": "",
            })

        time.sleep(0.3)  # Rate limit between candidates

    # Write results
    fieldnames = [
        "candidate_name", "candidate_brewery", "estimated_substyle", "estimated_brewery_size",
        "match_quality", "binnys_name", "binnys_brand", "price", "qty", "size_oz",
        "item_size_raw", "price_unit_label", "abv_from_binnys", "ibu_from_binnys",
        "image_url", "product_url", "object_id", "product_varietal",
        "in_stock_stores", "is_sold_out",
    ]

    with open(OUTPUT_PATH, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    print("\n" + "=" * 70)
    print(f"SUMMARY")
    print(f"  Total candidates: {len(candidates)}")
    print(f"  Found on Binny's: {found_count}")
    print(f"  Not found: {len(not_found)}")
    print(f"  Output: {OUTPUT_PATH}")

    if not_found:
        print(f"\nNot found beers:")
        for nf in not_found:
            print(f"  - {nf['IPA_Name']} ({nf['estimated_substyle']}, {nf['estimated_brewery_size']})")

    # Gap analysis of what we found
    print(f"\nFound beers by substyle:")
    from collections import Counter
    found_results = [r for r in results if r["match_quality"] != "not_found"]
    substyle_counts = Counter(r["estimated_substyle"] for r in found_results)
    for s, c in sorted(substyle_counts.items()):
        print(f"  {s}: {c}")

    print(f"\nFound beers by brewery size:")
    size_counts = Counter(r["estimated_brewery_size"] for r in found_results)
    for s, c in sorted(size_counts.items()):
        print(f"  {s}: {c}")


if __name__ == "__main__":
    main()
