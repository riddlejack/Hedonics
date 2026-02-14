"""
Build Full IPA Dataset for Hedonic Pricing Analysis — v2
=========================================================
Session 4 rewrite. Changes from v1:
  - Uses v2 Untappd data (fixes Guinness mismatch bug)
  - Keeps ALL pack-size listings (no deduplication)
  - Adds pack_type categorical variable
  - Includes 19.2oz and 16.9oz singles
  - Better keg/barrel exclusion
  - Strips whitespace from all string columns
  - Improved seasonal detection
  - Substyle classification now works with clean ABV data
"""

import os
import re
import sys

import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CATALOG_PATH = os.path.join(PROJECT_ROOT, "data", "raw", "binnys_full_ipa_catalog.csv")
UNTAPPD_V2_PATH = os.path.join(PROJECT_ROOT, "data", "raw", "untappd_ratings_v2.csv")
UNTAPPD_V1_PATH = os.path.join(PROJECT_ROOT, "data", "raw", "untappd_ratings_all.csv")
ORIGINAL_PATH = os.path.join(PROJECT_ROOT, "data", "processed", "ipa_analysis_ready.csv")
OUTPUT_PATH = os.path.join(PROJECT_ROOT, "data", "processed", "ipa_full_dataset_v2.csv")

# --- Excluded pack formats ---
# Only kegs and barrels — singles are now included with pack_type control
EXCLUDED_SIZES = {"5GAL", "1/4BL", "1/2BL"}

# --- Pack type mapping ---
PACK_TYPE_MAP = {
    "4 x 16Z": "4-pack",
    "6 x 12Z": "6-pack",
    "12 x 12Z": "12-pack",
    "15 x 12Z": "15-pack",
    "4 x 12Z": "4-pack",
    "8 x 7.5Z": "8-pack",
    "6 x 16Z": "6-pack",
    "8 x 16Z": "8-pack",
    "4 x 11.2Z": "4-pack",
    "6 x 11.2Z": "6-pack",
    "19.2Z": "single",
    "16.9Z": "single",
    "12Z": "single",
}

# --- Brewery size classification ---
# Based on Brewers Association definitions:
#   Micro: < 15,000 bbl/year
#   Regional: 15,000 - 6,000,000 bbl/year
#   Large: > 6,000,000 bbl/year (or owned by large conglomerate)
BREWERY_SIZE_MAP = {
    # === Large (>6M bbl or major conglomerate-owned) ===
    "Goose Island": "Large",      # AB InBev
    "Elysian": "Large",           # AB InBev
    "10 Barrel": "Large",         # AB InBev
    "Blue Point": "Large",        # AB InBev
    "Wicked Weed": "Large",       # AB InBev
    "Breckenridge": "Large",      # AB InBev
    "Four Peaks": "Large",        # AB InBev
    "Golden Road": "Large",       # AB InBev
    "Kona": "Large",              # AB InBev
    "Platform Beer Co.": "Large", # AB InBev
    "Lagunitas": "Large",         # Heineken
    "Sam Adams": "Large",         # Boston Beer Co
    "Samuel Adams": "Large",      # Boston Beer Co
    "Angry Orchard": "Large",     # Boston Beer Co
    "Dogfish Head": "Large",      # Boston Beer Co (merged 2019)
    "Hop Valley": "Large",        # Molson Coors

    # === Regional (15K - 6M bbl) ===
    "Sierra Nevada": "Regional",
    "New Belgium": "Regional",
    "Stone": "Regional",
    "Bell's": "Regional",         # Kirin
    "Deschutes": "Regional",
    "Founders": "Regional",       # Mahou San Miguel
    "Firestone Walker": "Regional",  # Duvel Moortgat
    "Revolution": "Regional",
    "Cigar City": "Regional",
    "Oskar Blues": "Regional",
    "Three Floyds": "Regional",
    "Great Lakes": "Regional",
    "Odell": "Regional",
    "Boulevard": "Regional",      # Duvel Moortgat
    "Rhinegeist": "Regional",
    "Victory": "Regional",
    "Flying Dog": "Regional",
    "Sweetwater": "Regional",     # Tilray
    "SweetWater": "Regional",
    "Avery": "Regional",
    "Surly": "Regional",
    "Harpoon": "Regional",
    "Alaskan": "Regional",
    "Brew Dog": "Regional",
    "BrewDog": "Regional",
    "Terrapin": "Regional",
    "Uinta": "Regional",
    "Bear Republic": "Regional",
    "Green Flash": "Regional",
    "Anchor": "Regional",
    "Schlafly": "Regional",
    "Sixpoint": "Regional",
    "Smuttynose": "Regional",
    "SanTan": "Regional",
    "Montucky": "Regional",
    "Left Hand": "Regional",
    "Tröegs": "Regional",
    "Ska": "Regional",
    "Ninkasi": "Regional",
    "Half Acre": "Regional",
    "Coronado": "Regional",
    "Karl Strauss": "Regional",
    "Fat Head's": "Regional",
    "Short's": "Regional",
    "4 Hands": "Regional",
    "Ballast Point": "Regional",  # Kings & Convicts
    "Other Half Brewing": "Regional",

    # === Micro (< 15K bbl) ===
    # Chicago/IL micros
    "Phase Three": "Micro",
    "More Brewing Co.": "Micro",
    "More Brewing": "Micro",
    "Maplewood": "Micro",
    "Pipeworks": "Micro",
    "Mikerphone": "Micro",
    "Riverlands Brewing Co": "Micro",
    "Blind Corner": "Micro",
    "Werk Force": "Micro",
    "Triptych": "Micro",
    "Hop Butcher": "Micro",
    "Hop Butcher for the World": "Micro",
    "Old Irving": "Micro",
    "Noon Whistle": "Micro",
    "Begyle": "Micro",
    "Solemn Oath": "Micro",
    "BrickStone": "Micro",
    "Pollyanna": "Micro",
    "Alarmist": "Micro",
    "Crystal Lake": "Micro",
    "Scorched Earth": "Micro",
    "Tighthead": "Micro",
    "Destihl": "Micro",
    "Art History": "Micro",
    "Brothership": "Micro",
    "Lil Beaver": "Micro",
    "Urban Chestnut": "Micro",
    "Roaring Table": "Micro",
    "Illuminated Brew Works": "Micro",
    "White Oak": "Micro",
    "Penrose": "Micro",
    "Saint Errant": "Micro",
    "Drekker": "Micro",
    "Marz": "Micro",
    "Keg Grove": "Micro",
    "Hubbard's Cave": "Micro",
    "Eagle Park": "Micro",
    "Weldwerks Brewing": "Regional",  # ~20K bbl, exceeds Micro threshold
    "Soundgrowler": "Micro",
    "Outer Range Brewing Co.": "Micro",
    "Hopewell": "Micro",
    "Sketchbook": "Micro",
    "Fair State": "Micro",
    "Equilibrium": "Micro",
    "Radiant Beer Co": "Micro",
    "Hailstorm": "Micro",
    "Abomination Beer": "Micro",

    # Regional/national micros
    "Toppling Goliath": "Micro",
    "Old Nation": "Micro",
    "Offshoot": "Micro",
    "Heretic": "Micro",
    "Martin House": "Micro",
    "Lakefront": "Micro",
    "Two Brothers": "Micro",
    "Flying Monkeys": "Micro",
    "Green's": "Micro",
    "Big Sky": "Micro",
    "Maui": "Micro",
    "Tyranena": "Micro",
    "Tallgrass": "Micro",
}


def classify_substyle(row):
    """Classify IPA substyle using name, ABV, IBU, Algolia varietal, and Untappd style.

    Priority order:
    1. Session (session keywords first, then ABV < 5.0%)
    2. Imperial/Double (ABV >= 8.5% or imperial keywords — but NOT if also hazy)
    3. Hazy/NEIPA (hazy keywords, Algolia varietal, Untappd style incl. hazy doubles)
    4. West Coast (west coast keywords or Untappd style)
    5. Fruit-Infused (fruit keywords or Untappd style "Fruited")
    6. Standard (default)

    Key design decision: "IPA - Imperial / Double New England / Hazy" beers are
    classified as Hazy/NEIPA unless ABV >= 8.5% (then Imperial/Double). The ABV
    continuous variable captures the strength premium separately. This prevents
    conflating "haze premium" and "imperial premium" in the regression.
    """
    name = str(row.get("product_name", "")).lower()
    abv = row.get("abv_final")
    ibu = row.get("ibu_final")
    algolia_varietal = str(row.get("product_varietal", "")).lower()
    untappd_style = str(row.get("untappd_style", "")).lower()

    # Helper: is this a hazy beer per Untappd?
    is_hazy_style = ("hazy" in untappd_style or "new england" in untappd_style)

    # --- Session IPAs ---
    session_kw = ["session", "light ipa", "lo-cal", "daytime", "day time",
                  "30 minute light", "slightly mighty", "easy ipa",
                  "light hearted", "crushable"]
    if any(kw in name for kw in session_kw):
        return "Session"
    if "session" in untappd_style:
        return "Session"
    # ABV-based session only if no keyword indicators of other styles
    if abv is not None and not np.isnan(abv) and abv < 5.0:
        if not any(kw in name for kw in ["hazy", "juicy", "tropical", "fruit"]):
            return "Session"

    # --- Imperial/Double ---
    # Key fix: if Untappd says "Imperial / Double New England / Hazy",
    # only classify as Imperial if ABV actually justifies it (>= 8.5%).
    # Otherwise let it fall through to Hazy/NEIPA.
    imperial_kw = ["imperial", "dipa", "90 min", "90 minute",
                   "hopslam", "maharaja", "death by viking", "triple",
                   "trpl", "juice force"]
    # "double" in name: exclude "double dry hopped" / "ddh" (hopping technique)
    name_has_imperial = any(kw in name for kw in imperial_kw)
    name_has_double = ("double" in name and "double dry" not in name and "ddh" not in name)

    # Untappd style says imperial but NOT also hazy — clear Imperial
    if ("imperial" in untappd_style or "triple" in untappd_style) and not is_hazy_style:
        return "Imperial/Double"
    # Algolia says double IPA and NOT also hazy — clear Imperial
    if "double" in algolia_varietal and algolia_varietal != "hazy ipa":
        if not is_hazy_style:
            return "Imperial/Double"
    # ABV >= 8.5% — Imperial regardless of haze
    if abv is not None and not np.isnan(abv) and abv >= 8.5:
        return "Imperial/Double"
    # Name keywords indicate Imperial (and it's not also hazy-named)
    if name_has_imperial or name_has_double:
        return "Imperial/Double"

    # --- Hazy/NEIPA ---
    # Now catches hazy doubles with ABV < 8.5% that fell through above
    hazy_kw = ["hazy", "juicy", "haze", "neipa", "ddh", "new england",
               "turbid", "unfiltered", "cloudy", "double dry hopped"]
    known_hazies = ["king sue", "m-43", "le jus", "mind haze", "contact haze",
                    "make america juicy", "little thing", "deadhead tourbus",
                    "boss tweed", "space camper"]
    if algolia_varietal == "hazy ipa":
        return "Hazy/NEIPA"
    if any(kw in name for kw in hazy_kw) or any(kw in name for kw in known_hazies):
        return "Hazy/NEIPA"
    if is_hazy_style:
        return "Hazy/NEIPA"

    # --- West Coast ---
    wc_kw = ["west coast", "wc ipa"]
    if any(kw in name for kw in wc_kw):
        return "West Coast"
    if "west coast" in untappd_style:
        return "West Coast"

    # --- Fruit-Infused ---
    fruit_kw = ["tropical", "pineapple", "strawberry", "grapefruit", "mango",
                "citrus", "fruit", "passion fruit", "guava", "tangerine",
                "orange", "raspberry", "peach", "coconut", "lime",
                "blood orange", "pomegranate", "watermelon", "cherry",
                "beer hug", "elvis juice", "tart", "scorpion bowl",
                "buenaveza", "hanalei", "wild little thing"]
    if any(kw in name for kw in fruit_kw):
        return "Fruit-Infused"
    if "fruit" in untappd_style:
        return "Fruit-Infused"

    return "Standard"


def assign_brewery_size(brand_name):
    """Assign brewery size tier. Returns 'Micro', 'Regional', or 'Large'."""
    if not brand_name or (isinstance(brand_name, float) and np.isnan(brand_name)):
        return "Micro"  # Default for missing brand names

    brand_name = str(brand_name).strip()

    # Direct lookup
    if brand_name in BREWERY_SIZE_MAP:
        return BREWERY_SIZE_MAP[brand_name]

    # Try partial matches
    brand_lower = brand_name.lower()
    for known_brand, size in BREWERY_SIZE_MAP.items():
        if known_brand.lower() in brand_lower or brand_lower in known_brand.lower():
            return size

    # Default: assume Micro (most Binny's IPAs are from small craft breweries)
    return "Micro"


def classify_pack_type(item_size_raw):
    """Map item_size_raw to pack_type categorical."""
    if not item_size_raw or (isinstance(item_size_raw, float) and np.isnan(item_size_raw)):
        return "unknown"

    item_size_raw = str(item_size_raw).strip()

    # Direct lookup
    if item_size_raw in PACK_TYPE_MAP:
        return PACK_TYPE_MAP[item_size_raw]

    # Pattern-based fallback
    if re.match(r"\d+\s*x\s*[\d.]+Z", item_size_raw):
        qty = int(re.match(r"(\d+)", item_size_raw).group(1))
        return f"{qty}-pack"
    if re.match(r"[\d.]+Z$", item_size_raw):
        return "single"

    return "unknown"


def flag_seasonal(name, designations):
    """Flag seasonal/limited release beers."""
    seasonal_kw = ["celebration", "springfest", "oktoberfest", "winter",
                   "summer", "fall", "spring", "seasonal", "harvest",
                   "holiday", "fresh hop", "wet hop"]
    limited_kw = ["limited", "special release", "reserve", "barrel aged",
                  "barrel-aged", "ba ", "anniversary"]
    name_lower = str(name).lower()
    desig_lower = str(designations).lower()

    if any(kw in name_lower for kw in seasonal_kw):
        return 1
    if any(kw in name_lower for kw in limited_kw):
        return 1
    if "seasonal" in desig_lower or "limited" in desig_lower:
        return 1
    if "new" in desig_lower:  # "New" designation on Binny's often means limited/new release
        return 1
    return 0


def main():
    print("Building Full IPA Dataset v2")
    print("=" * 60)

    # --- Load Binny's catalog ---
    catalog = pd.read_csv(CATALOG_PATH)
    print(f"Loaded catalog: {len(catalog)} listings")

    # --- Strip whitespace from all string columns ---
    str_cols = catalog.select_dtypes(include=["object", "string"]).columns
    for col in str_cols:
        catalog[col] = catalog[col].str.strip()
    print(f"Stripped whitespace from {len(str_cols)} string columns")

    # --- Exclude only kegs and barrels ---
    catalog = catalog[~catalog["item_size_raw"].isin(EXCLUDED_SIZES)]
    print(f"After excluding kegs/barrels: {len(catalog)}")

    # --- Additional keg exclusion: high price + missing qty/size ---
    keg_mask = (
        (catalog["price"] > 80) &
        (catalog["qty"].isna() | catalog["size_oz"].isna())
    )
    kegs_removed = keg_mask.sum()
    catalog = catalog[~keg_mask]
    print(f"After removing residual kegs (price>$80 + missing size): {kegs_removed} removed, {len(catalog)} remaining")

    # --- NO deduplication — keep all pack-size listings ---
    print(f"Keeping all pack-size listings (no dedup): {len(catalog)}")

    # --- Add pack_type variable ---
    catalog["pack_type"] = catalog["item_size_raw"].apply(classify_pack_type)
    print(f"\nPack type distribution:")
    print(catalog["pack_type"].value_counts().to_string())

    # --- Load Untappd v2 data (or fall back to v1) ---
    untappd_path = UNTAPPD_V2_PATH if os.path.exists(UNTAPPD_V2_PATH) else UNTAPPD_V1_PATH
    if os.path.exists(untappd_path):
        untappd = pd.read_csv(untappd_path)
        print(f"\nLoaded Untappd data from {os.path.basename(untappd_path)}: {len(untappd)} rows")

        # Clean Untappd columns
        for col in ["untappd_rating", "untappd_abv", "untappd_ibu", "untappd_num_ratings"]:
            if col in untappd.columns:
                untappd[col] = pd.to_numeric(untappd[col], errors="coerce")

        # Merge columns available
        merge_cols = ["object_id", "untappd_rating", "untappd_num_ratings",
                      "untappd_abv", "untappd_ibu", "untappd_style", "untappd_url"]
        # Add v2-specific columns if present
        for extra in ["untappd_brewery", "match_quality", "warnings"]:
            if extra in untappd.columns:
                merge_cols.append(extra)
        merge_cols = [c for c in merge_cols if c in untappd.columns]

        # Deduplicate Untappd by object_id (keep first — each beer scraped once)
        untappd_dedup = untappd.drop_duplicates(subset=["object_id"], keep="first")

        catalog = catalog.merge(
            untappd_dedup[merge_cols],
            on="object_id",
            how="left",
        )
        print(f"After Untappd merge: {len(catalog)} rows")

        # Report match quality if available
        if "match_quality" in catalog.columns:
            print(f"\nUntappd match quality:")
            print(catalog["match_quality"].value_counts(dropna=False).to_string())
    else:
        print(f"WARNING: No Untappd data found")
        for col in ["untappd_rating", "untappd_num_ratings", "untappd_abv",
                     "untappd_ibu", "untappd_style", "untappd_url"]:
            catalog[col] = np.nan

    # --- Resolve ABV: prefer Untappd, fallback to Binny's description ---
    catalog["abv_final"] = catalog["untappd_abv"].fillna(catalog["abv"])
    abv_count = catalog["abv_final"].notna().sum()
    print(f"\nABV coverage: {abv_count}/{len(catalog)} ({abv_count/len(catalog)*100:.0f}%)")

    # --- Resolve IBU: prefer Untappd, fallback to Binny's description ---
    catalog["ibu_final"] = catalog["untappd_ibu"].fillna(catalog["ibu"])
    # Cap IBU at 200 — anything higher is a scraping error (e.g., 750)
    ibu_outliers = (catalog["ibu_final"] > 200).sum()
    if ibu_outliers > 0:
        print(f"  Capping {ibu_outliers} IBU values > 200 to NaN (scraping errors)")
        catalog.loc[catalog["ibu_final"] > 200, "ibu_final"] = np.nan
    ibu_count = catalog["ibu_final"].notna().sum()
    print(f"IBU coverage: {ibu_count}/{len(catalog)} ({ibu_count/len(catalog)*100:.0f}%)")

    # --- Classify substyle ---
    catalog["ipa_substyle"] = catalog.apply(classify_substyle, axis=1)
    print(f"\nSubstyle distribution:")
    substyle_vc = catalog["ipa_substyle"].value_counts()
    total = len(catalog)
    for style, count in substyle_vc.items():
        print(f"  {style}: {count} ({count/total*100:.1f}%)")

    # --- Assign brewery size ---
    catalog["brewery_size"] = catalog["brand_name"].apply(assign_brewery_size)
    print(f"\nBrewery size distribution:")
    print(catalog["brewery_size"].value_counts().to_string())

    # --- Compute derived variables ---
    catalog["total_oz"] = catalog["qty"] * catalog["size_oz"]
    catalog["price_per_oz"] = catalog["price"] / catalog["total_oz"]
    catalog["ln_price_per_oz"] = np.log(catalog["price_per_oz"])

    # --- Flag seasonal ---
    catalog["is_seasonal"] = catalog.apply(
        lambda r: flag_seasonal(r["product_name"], r.get("designations", "")), axis=1
    )
    print(f"\nSeasonal beers: {catalog['is_seasonal'].sum()} ({catalog['is_seasonal'].mean()*100:.1f}%)")

    # --- Flag original 99 beers ---
    if os.path.exists(ORIGINAL_PATH):
        original = pd.read_csv(ORIGINAL_PATH)
        original_names = set(original["IPA_Name"].str.lower().str.strip())
        catalog["in_original_100"] = catalog["product_name"].str.lower().str.strip().isin(original_names).astype(int)
        print(f"Matched to original dataset: {catalog['in_original_100'].sum()}")

    # --- Validation ---
    print("\n" + "=" * 60)
    print("VALIDATION")
    print("=" * 60)

    # Required fields
    for col in ["price", "qty", "size_oz"]:
        missing = catalog[col].isna().sum()
        pct = missing / len(catalog) * 100
        status = "OK" if missing == 0 else "WARNING"
        print(f"  {col}: {missing} missing ({pct:.1f}%) [{status}]")

    # Drop rows with missing price/qty/size (can't compute price_per_oz)
    before = len(catalog)
    catalog = catalog.dropna(subset=["price", "qty", "size_oz"])
    dropped = before - len(catalog)
    if dropped > 0:
        print(f"  Dropped {dropped} rows with missing price/qty/size")

    # Range checks
    if catalog["abv_final"].notna().any():
        abv_range = catalog["abv_final"].dropna()
        print(f"  ABV range: {abv_range.min():.1f} - {abv_range.max():.1f}")
        outliers = ((abv_range < 2) | (abv_range > 15)).sum()
        if outliers:
            print(f"  WARNING: {outliers} ABV outliers outside [2, 15]")

    if catalog["price"].notna().any():
        print(f"  Price range: ${catalog['price'].min():.2f} - ${catalog['price'].max():.2f}")

    if catalog["price_per_oz"].notna().any():
        ppo = catalog["price_per_oz"].dropna()
        extreme_low = (ppo < 0.05).sum()
        extreme_high = (ppo > 1.00).sum()
        print(f"  Price per oz range: ${ppo.min():.4f} - ${ppo.max():.4f}")
        if extreme_low or extreme_high:
            print(f"  WARNING: {extreme_low} below $0.05/oz, {extreme_high} above $1.00/oz")

    # Derived field validation
    check = catalog.dropna(subset=["price", "qty", "size_oz"])
    expected_ppo = check["price"] / (check["qty"] * check["size_oz"])
    diff = (check["price_per_oz"] - expected_ppo).abs().max()
    print(f"  price_per_oz formula check (max diff): {diff:.10f}")

    # ln_price_per_oz validation
    inf_count = np.isinf(catalog["ln_price_per_oz"]).sum()
    nan_count = catalog["ln_price_per_oz"].isna().sum()
    print(f"  ln_price_per_oz: {inf_count} inf, {nan_count} NaN")

    # Untappd style check (should be mostly IPA/Pale Ale now)
    if "untappd_style" in catalog.columns:
        styles = catalog["untappd_style"].dropna()
        styles = styles[styles != "NA"]
        ipa_styles = styles.str.contains("IPA|Pale Ale", case=False, na=False).sum()
        print(f"  Untappd IPA/Pale Ale styles: {ipa_styles}/{len(styles)} ({ipa_styles/len(styles)*100:.0f}% — target >85%)")

    # ABV distribution check (should NOT cluster at 4.2%)
    if catalog["abv_final"].notna().any():
        abv_42 = (catalog["abv_final"].dropna().round(1) == 4.2).sum()
        abv_total = catalog["abv_final"].notna().sum()
        print(f"  ABV == 4.2%: {abv_42}/{abv_total} ({abv_42/abv_total*100:.1f}% — should be ~0-2%)")

    # Cross-tab
    print(f"\nSubstyle x Brewery Size:")
    xtab = pd.crosstab(catalog["ipa_substyle"], catalog["brewery_size"])
    print(xtab.to_string())

    # --- Select and order output columns ---
    output_cols = [
        "object_id", "product_name", "brand_name",
        "brewery_size", "ipa_substyle", "pack_type",
        "price", "qty", "size_oz", "total_oz", "price_per_oz", "ln_price_per_oz",
        "item_size_raw", "price_unit_label",
        "abv_final", "ibu_final",
        "untappd_rating", "untappd_num_ratings", "untappd_style",
        "untappd_brewery", "match_quality",
        "product_varietal", "designations",
        "is_seasonal", "in_original_100",
        "image_url", "product_url", "untappd_url",
        "country", "area",
        "collection_date",
    ]
    # Only include columns that exist
    output_cols = [c for c in output_cols if c in catalog.columns]
    df_out = catalog[output_cols].copy()

    # Rename for consistency with regression spec
    df_out = df_out.rename(columns={
        "product_name": "IPA_Name",
        "brand_name": "brewery",
        "abv_final": "ABV_pct",
        "ibu_final": "IBU",
    })

    # Save
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    df_out.to_csv(OUTPUT_PATH, index=False)
    print(f"\nDataset saved: {OUTPUT_PATH}")
    print(f"Shape: {df_out.shape}")
    print(f"Columns: {list(df_out.columns)}")

    # Summary stats
    print(f"\n=== SUMMARY STATISTICS ===")
    for col in ["price", "price_per_oz", "ABV_pct", "IBU", "untappd_rating", "total_oz"]:
        if col in df_out.columns:
            series = df_out[col].dropna()
            print(f"\n{col}:")
            print(f"  N={len(series)}, Mean={series.mean():.3f}, SD={series.std():.3f}")
            print(f"  Min={series.min():.3f}, Median={series.median():.3f}, Max={series.max():.3f}")

    # Unique observations
    print(f"\n=== OBSERVATION COUNTS ===")
    print(f"Total observations: {len(df_out)}")
    print(f"Unique beer names: {df_out['IPA_Name'].nunique()}")
    print(f"Unique brands: {df_out['brewery'].nunique()}")
    print(f"Unique prices: {df_out['price'].nunique()}")
    print(f"Unique price_per_oz: {df_out['price_per_oz'].nunique()}")


if __name__ == "__main__":
    main()
