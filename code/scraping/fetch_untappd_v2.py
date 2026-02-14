"""
Untappd scraper v2 — Fixes the Guinness mismatch bug from v1.
=============================================================
Root cause in v1: search_untappd() extracted the first /b/ URL from the full HTML
page, which was always a sidebar "Global Top Beers" entry (Guinness Draught).
Actual search results live in <div class="results-container">.

v2 fixes:
  1. Parses only the results-container section for beer data
  2. Extracts ALL data (name, brewery, style, ABV, IBU, rating) from search results
     — no detail page needed for most fields
  3. Validates brewery name against expected brand via fuzzy matching
  4. Tries multiple query strategies (with/without "IPA", brand+name, name only)
  5. Returns None (not Guinness) when no valid match is found
  6. Adds data quality assertions (style, ABV range)

Usage:
  python code/scraping/fetch_untappd_v2.py                  # scrape all
  python code/scraping/fetch_untappd_v2.py --rescrape-bad   # only re-scrape Guinness matches
"""

import argparse
import csv
import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from difflib import SequenceMatcher
from threading import Lock

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CATALOG_PATH = os.path.join(PROJECT_ROOT, "data", "raw", "binnys_full_ipa_catalog.csv")
OUTPUT_PATH = os.path.join(PROJECT_ROOT, "data", "raw", "untappd_ratings_v2.csv")
PROGRESS_PATH = os.path.join(PROJECT_ROOT, "data", "raw", "untappd_progress_v2.json")
OLD_OUTPUT_PATH = os.path.join(PROJECT_ROOT, "data", "raw", "untappd_ratings_all.csv")

NUM_WORKERS = 4
REQUEST_DELAY = 0.5  # seconds between requests per worker
BREWERY_MATCH_THRESHOLD = 0.45  # fuzzy match threshold for brewery name

# --- Circuit breaker thresholds ---
MISS_RATE_HALT_THRESHOLD = 0.15  # Halt if miss rate exceeds 15% over rolling window
ROLLING_WINDOW = 100  # Window size for rolling miss rate check
URL_DUPLICATION_HALT_PCT = 0.02  # Halt if any single URL appears in >2% of results
ABV_CLUSTER_HALT_PCT = 0.20  # Halt if any single ABV value appears in >20% of results
# Note: 10% was too tight — IPAs naturally cluster around 6.0/6.5/7.0% ABV.
# The Guinness contamination was 73% at 4.2%. 20% catches real contamination
# while allowing natural ABV distributions.
MONITORING_INTERVAL = 50  # Print health report every N beers

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                  "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
}

progress_lock = Lock()
progress_data = {}
counter = {"done": 0, "found": 0, "missed": 0, "errors": 0}
mismatch_log = []
# Rolling health trackers
recent_results = []  # Last ROLLING_WINDOW results for circuit breaker checks
url_counts = {}  # Track URL frequency for duplication detection
abv_counts = {}  # Track ABV frequency for cluster detection
halt_requested = False  # Circuit breaker flag


def fetch_url(url, retries=2):
    """Fetch URL with retries. Returns HTML string or empty string on failure."""
    for attempt in range(retries + 1):
        req = urllib.request.Request(url, headers=HEADERS)
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                return resp.read().decode("utf-8", errors="replace")
        except Exception:
            if attempt < retries:
                time.sleep(1.5)
            continue
    return ""


def fuzzy_match_brewery(expected, actual):
    """Check if expected brewery name fuzzy-matches actual Untappd brewery name.

    Handles common variations:
      - "Hop Butcher" vs "Hop Butcher for the World"
      - "Goose Island" vs "Goose Island Beer Co."
      - "Sierra Nevada" vs "Sierra Nevada Brewing Co."
    """
    if not expected or not actual:
        return False

    exp_lower = expected.lower().strip()
    act_lower = actual.lower().strip()

    # Remove common suffixes for comparison
    suffixes = [
        " brewing company", " brewing co.", " brewing co", " brewing",
        " beer company", " beer co.", " beer co", " beer",
        " brewery", " brew co", " craft brewery",
        " for the world",
    ]
    exp_clean = exp_lower
    act_clean = act_lower
    for suffix in suffixes:
        if exp_clean.endswith(suffix):
            exp_clean = exp_clean[: -len(suffix)]
        if act_clean.endswith(suffix):
            act_clean = act_clean[: -len(suffix)]

    # Direct match after cleaning
    if exp_clean == act_clean:
        return True

    # One contains the other
    if exp_clean in act_clean or act_clean in exp_clean:
        return True

    # Fuzzy ratio
    ratio = SequenceMatcher(None, exp_clean, act_clean).ratio()
    return ratio >= BREWERY_MATCH_THRESHOLD


def parse_search_results(html):
    """Parse beer results from the results-container section only.

    Returns list of dicts with keys:
      url, name, brewery, style, abv, ibu, rating
    """
    results = []
    idx = html.find("results-container")
    if idx < 0:
        return results

    results_html = html[idx:]
    items = results_html.split('<div class="beer-item')
    items = items[1:]  # skip text before first beer-item

    for item in items:
        beer = {}
        name_m = re.search(
            r'<p class="name"><a href="(/b/[^"]+)">([^<]+)</a>', item
        )
        brewery_m = re.search(
            r'<p class="brewery"><a [^>]+>([^<]+)</a>', item
        )
        style_m = re.search(r'<p class="style">([^<]+)</p>', item)
        abv_m = re.search(r'([\d.]+)%?\s*ABV', item)
        ibu_m = re.search(r'(\d+)\s*IBU', item)
        rating_m = re.search(r'data-rating="([\d.]+)"', item)
        num_m = re.search(r'<span class="num">\(([\d.]+)\)</span>', item)

        if name_m:
            beer["url"] = "https://untappd.com" + name_m.group(1)
            beer["name"] = name_m.group(2).strip()
        if brewery_m:
            beer["brewery"] = brewery_m.group(1).strip()
        if style_m:
            beer["style"] = style_m.group(1).strip()
        if abv_m:
            beer["abv"] = float(abv_m.group(1))
        if ibu_m:
            beer["ibu"] = int(ibu_m.group(1))
        if rating_m:
            beer["rating"] = float(rating_m.group(1))
        elif num_m:
            beer["rating"] = float(num_m.group(1))

        if beer.get("name"):
            results.append(beer)

    return results


def get_review_count(beer_url):
    """Fetch the detail page to get review count (not available on search page)."""
    html = fetch_url(beer_url)
    if not html:
        return None

    count_match = re.search(r'"reviewCount"\s*:\s*(\d+)', html)
    if count_match:
        return int(count_match.group(1))

    # Fallback: look for ratings/checkins count
    count_match2 = re.search(r'([\d,]+)\s*(?:Ratings|Check-ins|Total)', html)
    if count_match2:
        return int(count_match2.group(1).replace(",", ""))

    return None


def build_query_variants(product_name, brand_name):
    """Generate multiple search query variants to maximize match chances.

    Includes truncation fallbacks for long product names (fixes SweetWater-type misses
    where "Sweetwater High Light Lo-Cal Easy IPA" fails but "SweetWater High Light" works).

    Returns list of (query_string, description) tuples in priority order.
    """
    name = product_name.strip()
    brand = (brand_name or "").strip()
    variants = []

    # Strategy 1: Full product name as-is (often includes brand)
    variants.append((name, "product_name"))

    # Strategy 2: Brand + product name (if brand not already in name)
    if brand and not name.lower().startswith(brand.lower()):
        variants.append((f"{brand} {name}", "brand+name"))

    # Strategy 3: Product name without "IPA" suffix (Untappd often omits it)
    name_no_ipa = re.sub(r'\s+IPA\s*$', '', name, flags=re.IGNORECASE).strip()
    if name_no_ipa != name:
        variants.append((name_no_ipa, "name_no_ipa"))
        if brand and not name_no_ipa.lower().startswith(brand.lower()):
            variants.append((f"{brand} {name_no_ipa}", "brand+name_no_ipa"))

    # Strategy 4: Just the beer name part (remove brand prefix if present)
    if brand and name.lower().startswith(brand.lower()):
        beer_only = name[len(brand):].strip()
        if beer_only and len(beer_only) > 3:
            variants.append((f"{brand} {beer_only}", "brand+beer_only"))

    # Strategy 5: Truncated queries for long names
    # Many beers have descriptors like "Lo-Cal Easy IPA" that break Untappd search
    words = name.split()
    if len(words) > 4:
        # Try first 3 words (often brand + core name)
        truncated_3 = " ".join(words[:3])
        variants.append((truncated_3, "truncated_3w"))
        # Try brand + first 2 non-brand words
        if brand and name.lower().startswith(brand.lower()):
            beer_words = name[len(brand):].strip().split()
            if len(beer_words) > 2:
                short_name = f"{brand} {' '.join(beer_words[:2])}"
                variants.append((short_name, "brand+2w"))

    # Deduplicate while preserving order
    seen = set()
    unique = []
    for q, desc in variants:
        q_lower = q.lower().strip()
        if q_lower not in seen:
            seen.add(q_lower)
            unique.append((q, desc))

    return unique


def search_and_match(product_name, brand_name):
    """Search Untappd with multiple query strategies and find best brewery-matched result.

    Returns (best_result_dict, query_used, match_quality) or (None, None, None).
    """
    variants = build_query_variants(product_name, brand_name)

    for query, query_type in variants:
        encoded = urllib.parse.quote(query)
        url = f"https://untappd.com/search?q={encoded}"
        html = fetch_url(url)
        time.sleep(REQUEST_DELAY)

        if not html:
            continue

        results = parse_search_results(html)
        if not results:
            continue

        # Find best brewery-matched result
        for r in results:
            if fuzzy_match_brewery(brand_name, r.get("brewery", "")):
                return r, query, "brewery_match"

        # If no brewery match but first result exists, check name similarity
        first = results[0]
        name_clean = re.sub(r'\s+IPA\s*$', '', product_name, flags=re.IGNORECASE).strip().lower()
        result_name = first.get("name", "").lower()
        name_ratio = SequenceMatcher(None, name_clean, result_name).ratio()
        if name_ratio > 0.5:
            return first, query, f"name_match({name_ratio:.2f})"

    return None, None, None


def validate_result(result, product_name):
    """Run data quality checks on a matched result. Returns list of warnings."""
    warnings = []

    style = result.get("style", "")
    if style and not any(kw in style.lower() for kw in ["ipa", "pale ale", "bitter"]):
        warnings.append(f"style_not_ipa: {style}")

    abv = result.get("abv")
    if abv is not None and (abv < 3.0 or abv > 15.0):
        warnings.append(f"abv_out_of_range: {abv}")

    rating = result.get("rating")
    if rating is not None and (rating < 1.0 or rating > 5.0):
        warnings.append(f"rating_out_of_range: {rating}")

    # Check for Guinness contamination
    if "guinness" in result.get("url", "").lower():
        warnings.append("GUINNESS_MATCH")
    if "guinness" in result.get("brewery", "").lower():
        warnings.append("GUINNESS_BREWERY")

    return warnings


def process_beer(beer):
    """Process one beer: search, validate, optionally fetch review count."""
    obj_id = beer["object_id"]
    product_name = beer["product_name"]
    brand_name = beer["brand_name"]

    result, query_used, match_quality = search_and_match(product_name, brand_name)

    if result is None:
        output = {
            "object_id": obj_id,
            "product_name": product_name,
            "brand_name": brand_name,
            "untappd_rating": "NA",
            "untappd_num_ratings": "NA",
            "untappd_abv": "NA",
            "untappd_ibu": "NA",
            "untappd_style": "NA",
            "untappd_url": "NA",
            "untappd_brewery": "NA",
            "search_query": query_used or "NA",
            "match_quality": "not_found",
            "warnings": "",
        }
        with progress_lock:
            progress_data[obj_id] = output
            counter["done"] += 1
            counter["missed"] += 1
            recent_results.append(output)
            url_counts["NA"] = url_counts.get("NA", 0) + 1
        return output

    # Validate
    warnings = validate_result(result, product_name)

    # Optionally get review count from detail page
    review_count = None
    beer_url = result.get("url", "")
    if beer_url and not warnings:
        review_count = get_review_count(beer_url)
        time.sleep(REQUEST_DELAY)

    rating = result.get("rating")
    output = {
        "object_id": obj_id,
        "product_name": product_name,
        "brand_name": brand_name,
        "untappd_rating": f"{rating:.3f}" if rating else "NA",
        "untappd_num_ratings": str(review_count) if review_count else "NA",
        "untappd_abv": str(result.get("abv", "NA")),
        "untappd_ibu": str(result.get("ibu", "NA")),
        "untappd_style": result.get("style", "NA"),
        "untappd_url": beer_url or "NA",
        "untappd_brewery": result.get("brewery", "NA"),
        "search_query": query_used or "NA",
        "match_quality": match_quality or "NA",
        "warnings": "|".join(warnings) if warnings else "",
    }

    with progress_lock:
        progress_data[obj_id] = output
        counter["done"] += 1
        if rating:
            counter["found"] += 1
        else:
            counter["missed"] += 1

        # Feed circuit breaker trackers
        recent_results.append(output)
        beer_url = output.get("untappd_url", "NA")
        url_counts[beer_url] = url_counts.get(beer_url, 0) + 1
        abv_str = output.get("untappd_abv", "NA")
        if abv_str not in ("NA", None, "None"):
            try:
                abv_rounded = str(round(float(abv_str), 1))
                abv_counts[abv_rounded] = abv_counts.get(abv_rounded, 0) + 1
            except (ValueError, TypeError):
                pass

        # Periodic save
        if counter["done"] % 25 == 0:
            _save_progress()

    return output


def _save_progress():
    """Save progress to JSON file."""
    with open(PROGRESS_PATH, "w") as f:
        json.dump(progress_data, f)


def check_circuit_breakers():
    """Check health metrics and halt if something looks wrong.

    Returns (should_halt: bool, reason: str).

    Circuit breakers:
    1. Rolling miss rate > 15% over last 100 beers
    2. Any single URL appears in >2% of all results (Guinness-type bug)
    3. Any single ABV value appears in >10% of all results (contamination)
    """
    global halt_requested

    total_done = counter["done"]
    if total_done < 20:
        return False, ""

    # Check 1: Rolling miss rate
    if len(recent_results) >= ROLLING_WINDOW:
        recent_misses = sum(1 for r in recent_results[-ROLLING_WINDOW:]
                           if r.get("untappd_rating") in ("NA", None))
        recent_miss_rate = recent_misses / ROLLING_WINDOW
        if recent_miss_rate > MISS_RATE_HALT_THRESHOLD:
            return True, (f"HALT: Rolling miss rate {recent_miss_rate:.1%} exceeds "
                         f"{MISS_RATE_HALT_THRESHOLD:.0%} threshold over last {ROLLING_WINDOW} beers")

    # Check 2: URL duplication (catches Guinness-type systematic mismatch)
    # Require both percentage threshold AND minimum absolute count (>=5) to avoid
    # false positives on small samples where 1/25 = 4% triggers incorrectly
    total_with_url = sum(v for v in url_counts.values())
    if total_with_url > 50:
        for url, count in url_counts.items():
            if url == "NA":
                continue
            pct = count / total_with_url
            if pct > URL_DUPLICATION_HALT_PCT and count >= 5:
                return True, (f"HALT: URL '{url}' appears in {pct:.1%} of results "
                             f"({count}/{total_with_url}). Possible systematic mismatch!")

    # Check 3: ABV clustering (catches contamination from a single beer)
    total_with_abv = sum(v for v in abv_counts.values())
    if total_with_abv > 50:
        for abv_val, count in abv_counts.items():
            pct = count / total_with_abv
            if pct > ABV_CLUSTER_HALT_PCT:
                return True, (f"HALT: ABV={abv_val}% appears in {pct:.1%} of results "
                             f"({count}/{total_with_abv}). Possible contamination!")

    return False, ""


def print_health_report():
    """Print a real-time health dashboard for monitoring."""
    total = counter["done"]
    found = counter["found"]
    missed = counter["missed"]
    errors = counter["errors"]

    if total == 0:
        return

    miss_rate = missed / total * 100
    find_rate = found / total * 100

    # ABV stats
    abv_values = []
    for r in recent_results[-200:]:
        abv = r.get("untappd_abv", "NA")
        if abv not in ("NA", None, "None"):
            try:
                abv_values.append(float(abv))
            except (ValueError, TypeError):
                pass

    # Style stats
    style_cats = {}
    for r in recent_results[-200:]:
        style = r.get("untappd_style", "NA")
        if style not in ("NA", None):
            is_ipa = any(kw in style.lower() for kw in ["ipa", "pale ale"])
            key = "IPA/Pale Ale" if is_ipa else "Other"
            style_cats[key] = style_cats.get(key, 0) + 1

    # Top duplicate URLs
    top_urls = sorted(url_counts.items(), key=lambda x: -x[1])[:3]
    top_urls = [(u, c) for u, c in top_urls if u != "NA" and c > 1]

    print(f"\n  {'─'*55}")
    print(f"  HEALTH: {total} done | found={found} ({find_rate:.1f}%) | "
          f"missed={missed} ({miss_rate:.1f}%) | errors={errors}")

    if abv_values:
        from statistics import mean, mode
        try:
            abv_mode = mode(round(v, 1) for v in abv_values)
        except Exception:
            abv_mode = "?"
        print(f"  ABV: mean={mean(abv_values):.1f}%, mode={abv_mode}%, "
              f"N={len(abv_values)}")

    if style_cats:
        ipa_pct = style_cats.get("IPA/Pale Ale", 0) / sum(style_cats.values()) * 100
        print(f"  Styles: {ipa_pct:.0f}% IPA/Pale Ale")

    if top_urls:
        print(f"  Top repeated URLs: {', '.join(f'{u.split('/')[-1]}({c}x)' for u, c in top_urls)}")

    # Circuit breaker status
    should_halt, reason = check_circuit_breakers()
    if should_halt:
        print(f"  *** {reason} ***")
    else:
        print(f"  Circuit breakers: ALL OK")
    print(f"  {'─'*55}")


def load_catalog():
    """Load and deduplicate the Binny's catalog."""
    all_beers = []
    seen_names = set()
    with open(CATALOG_PATH, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            name = row["product_name"]
            if name not in seen_names:
                seen_names.add(name)
                all_beers.append(row)

    # Exclude kegs/barrels
    all_beers = [
        b for b in all_beers
        if b.get("item_size_raw", "") not in ("5GAL", "1/4BL", "1/2BL")
    ]
    return all_beers


def identify_rescrape_targets():
    """Identify beers from v1 that matched Guinness and need re-scraping."""
    if not os.path.exists(OLD_OUTPUT_PATH):
        print("No v1 output found — will scrape all beers")
        return None

    bad_ids = set()
    with open(OLD_OUTPUT_PATH, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            url = row.get("untappd_url", "")
            style = row.get("untappd_style", "")
            abv = row.get("untappd_abv", "")

            is_bad = (
                "guinness" in url.lower()
                or style.lower() in ("stout - irish dry", "stout")
                or abv == "4.2"
                or url == "NA"
            )
            if is_bad:
                bad_ids.add(row["object_id"])

    return bad_ids


def main():
    global progress_data

    parser = argparse.ArgumentParser(description="Untappd scraper v2")
    parser.add_argument("--rescrape-bad", action="store_true",
                        help="Only re-scrape beers that matched Guinness in v1")
    parser.add_argument("--workers", type=int, default=NUM_WORKERS,
                        help=f"Number of parallel workers (default: {NUM_WORKERS})")
    parser.add_argument("--limit", type=int, default=0,
                        help="Limit number of beers to scrape (0=all)")
    args = parser.parse_args()

    all_beers = load_catalog()
    print(f"Total unique beers in catalog: {len(all_beers)}")

    # Determine which beers to scrape
    if args.rescrape_bad:
        bad_ids = identify_rescrape_targets()
        if bad_ids:
            print(f"Identified {len(bad_ids)} beers needing re-scrape (Guinness/bad matches)")
            all_beers = [b for b in all_beers if b["object_id"] in bad_ids]
        else:
            print("No v1 data found, scraping all beers")

    # Load existing v2 progress
    if os.path.exists(PROGRESS_PATH):
        with open(PROGRESS_PATH, "r") as f:
            progress_data = json.load(f)
    already_done = set(progress_data.keys())

    remaining = [b for b in all_beers if b["object_id"] not in already_done]

    if args.limit > 0:
        remaining = remaining[:args.limit]

    print(f"Already completed (v2): {len(already_done)}")
    print(f"Remaining to scrape: {len(remaining)}")
    print(f"Workers: {args.workers}")
    est_time = len(remaining) * REQUEST_DELAY * 3 / args.workers / 60  # ~3 requests per beer
    print(f"Estimated time: ~{est_time:.0f} minutes")
    print("=" * 60)

    if not remaining:
        print("Nothing to scrape!")
        return

    counter["done"] = 0
    counter["found"] = sum(1 for v in progress_data.values() if v.get("untappd_rating") != "NA")
    counter["missed"] = sum(1 for v in progress_data.values() if v.get("untappd_rating") == "NA")

    start_time = time.time()

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(process_beer, beer): beer for beer in remaining}

        for i, future in enumerate(as_completed(futures), 1):
            try:
                result = future.result()
            except Exception as e:
                beer = futures[future]
                print(f"  ERROR processing {beer.get('product_name', '?')}: {e}")
                counter["errors"] += 1
                continue

            if i % MONITORING_INTERVAL == 0 or i == len(remaining):
                elapsed = time.time() - start_time
                rate = i / elapsed if elapsed > 0 else 0
                eta = (len(remaining) - i) / rate / 60 if rate > 0 else 0
                print(
                    f"  [{i}/{len(remaining)}] "
                    f"found={counter['found']}, missed={counter['missed']}, "
                    f"errors={counter['errors']} "
                    f"({rate:.1f}/sec, ~{eta:.0f}m left)"
                )
                # Print health dashboard
                print_health_report()

            # Check circuit breakers periodically
            if i % 25 == 0:
                should_halt, reason = check_circuit_breakers()
                if should_halt:
                    print(f"\n{'!'*60}")
                    print(f"CIRCUIT BREAKER TRIGGERED")
                    print(f"{reason}")
                    print(f"Stopping scraper. {counter['done']} beers processed so far.")
                    print(f"Progress saved. Re-run to continue after investigating.")
                    print(f"{'!'*60}")
                    halt_requested = True
                    # Cancel remaining futures
                    for f in futures:
                        f.cancel()
                    break

    # Final save
    _save_progress()

    # Write full CSV
    all_results = list(progress_data.values())
    fieldnames = [
        "object_id", "product_name", "brand_name",
        "untappd_rating", "untappd_num_ratings",
        "untappd_abv", "untappd_ibu", "untappd_style",
        "untappd_url", "untappd_brewery",
        "search_query", "match_quality", "warnings",
    ]
    with open(OUTPUT_PATH, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_results)

    elapsed = time.time() - start_time

    # Summary report
    print(f"\n{'='*60}")
    print(f"SCRAPING COMPLETE")
    print(f"{'='*60}")
    print(f"Time: {elapsed/60:.1f} minutes")
    print(f"Total processed: {len(all_results)}")
    print(f"Found (with rating): {counter['found']}")
    print(f"Missed (no match): {counter['missed']}")
    print(f"Errors: {counter['errors']}")
    print(f"Output: {OUTPUT_PATH}")

    # Quality report
    styles = {}
    abvs = []
    warnings_count = 0
    for r in all_results:
        style = r.get("untappd_style", "NA")
        if style != "NA":
            styles[style] = styles.get(style, 0) + 1
        abv = r.get("untappd_abv", "NA")
        if abv != "NA":
            try:
                abvs.append(float(abv))
            except ValueError:
                pass
        if r.get("warnings"):
            warnings_count += 1

    print(f"\nResults with warnings: {warnings_count}")
    print(f"ABV distribution: N={len(abvs)}", end="")
    if abvs:
        print(f", mean={sum(abvs)/len(abvs):.1f}%, "
              f"min={min(abvs):.1f}%, max={max(abvs):.1f}%")
        abv_42 = sum(1 for a in abvs if abs(a - 4.2) < 0.01)
        print(f"  ABV == 4.2%: {abv_42} ({abv_42/len(abvs)*100:.1f}%) — should be ~0%")
    else:
        print()

    print(f"\nTop 10 styles:")
    for style, count in sorted(styles.items(), key=lambda x: -x[1])[:10]:
        ipa_flag = " ✓" if any(kw in style.lower() for kw in ["ipa", "pale ale"]) else " ✗"
        print(f"  {style}: {count}{ipa_flag}")

    ipa_styles = sum(v for k, v in styles.items()
                     if any(kw in k.lower() for kw in ["ipa", "pale ale"]))
    total_styles = sum(styles.values())
    if total_styles > 0:
        print(f"\nIPA/Pale Ale styles: {ipa_styles}/{total_styles} ({ipa_styles/total_styles*100:.0f}%)")

    # Match quality breakdown
    match_types = {}
    for r in all_results:
        mq = r.get("match_quality", "unknown")
        match_types[mq] = match_types.get(mq, 0) + 1
    print(f"\nMatch quality:")
    for mq, count in sorted(match_types.items(), key=lambda x: -x[1]):
        print(f"  {mq}: {count}")


if __name__ == "__main__":
    main()
