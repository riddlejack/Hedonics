# Hedonics

Can you judge a beer by its label? This is the code and results from our capstone for G400, the economic consulting course at Indiana University's Kelley School of Business, in February 2026. There were three of us on it.

We pulled every IPA in Binny's online catalog, 1,520 of them, matched 91% to their Untappd ratings, and scored the packaging of 844 on an eight-part rubric with Claude. Then we ran a semi-log hedonic price regression: the log of price per ounce on ABV, volume, IPA style, rating, brewery size and design, built up over six columns.

## What we found

- Ratings carry most of the price. A tenth of a point on Untappd is worth about $1.21 on a six-pack.
- Hazy IPAs cost about 2.8% more once ratings and brewery size are in, and that premium is fragile.
- Design on its own predicts nothing (p = 0.36). Split by brewery size, it does. For regional and large breweries a label one standard deviation better goes with a price 4.4% lower; for micro breweries the interaction adds 6.1% (p = 0.003), so about 1.7% higher. A label seems to work like advertising for a brewery nobody has heard of.

It's one retailer in one city at one point in time, so these are associations, not causes. Each can was scored twice, and the two passes agreed only moderately (r = 0.56).

## What's here

| Path | What it is |
|---|---|
| `code/scraping/` | Binny's catalog, the product images and the Untappd ratings |
| `code/llm_scoring/` | The scoring prompt, the scorer and the aggregation into one design score |
| `code/analysis/` | The dataset build, the six columns, 17 robustness checks, three prediction models, tables and figures |
| `stata/hedonics.do` | Reproduces the regression table from the regression dataset |
| `results/` | The regression table and the technical appendix |

The appendix has the rubric, the data dictionary, summary statistics, the diagnostics and the supplementary tables.

## Running it

The regression dataset isn't in this repository: it is Binny's catalog and Untappd's ratings, row by row, with our design scores. The scripts read it from `data/processed/ipa_regression_ready.csv` (1,520 rows, 60 columns; the appendix's data dictionary lists them). With a dataset there:

```bash
pip install pandas numpy scipy statsmodels scikit-learn matplotlib seaborn
python code/analysis/run_regressions.py
python code/analysis/robustness_checks.py
python code/analysis/prediction_track.py
python code/analysis/generate_tables.py
python code/analysis/generate_figures.py
```

Everything lands in `output/`. In Stata 15 or later, with `estout` installed, run the do-file from `data/processed/`: `do ../../stata/hedonics.do`.

The collection and scoring steps don't rerun as they are. Binny's prices and catalog have moved on since February 2026; the scrapers read Binny's public search key from `BINNYS_ALGOLIA_APP_ID` and `BINNYS_ALGOLIA_KEY`; the product images aren't in this repository; and the scorer handed each image and the prompt to Claude Code subagents rather than calling an API.

## Data

Prices and product details are from Binny's website and ratings from Untappd, both as of February 14, 2026. The brands, cans and product photographs belong to their breweries and to Binny's.
