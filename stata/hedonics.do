/*============================================================================
  IPA Hedonic Pricing Regression
  Course: G400 Capstone in Economic Consulting, IU Kelley School of Business
  Date: February 2026
  Data: Binny's Beverage Depot IPA catalog (cross-section, Feb 14, 2026)

  This .do file reproduces all regression results from the analysis.
  Requires: estout package (ssc install estout)

  Dataset: 1,520 IPA listings from Binny's Beverage Depot
  Main sample (Cols 1-4): N = 1,387 (non-missing ABV and Untappd rating)
  Design subsample (Cols 5-6): N = 748 (additionally requires LLM design scores)
============================================================================*/

clear all
set more off
set matsize 2000

* ── Install required packages (uncomment if needed) ──────────────────────
* ssc install estout, replace
* ssc install coefplot, replace

* ── Data Loading ──────────────────────────────────────────────────────────
* Import CSV and save as .dta if not already converted
capture confirm file "ipa_regression_ready.dta"
if _rc != 0 {
    import delimited "ipa_regression_ready.csv", clear
    save "ipa_regression_ready.dta", replace
}
else {
    use "ipa_regression_ready.dta", clear
}

* ── Variable Labels ───────────────────────────────────────────────────────
label variable ln_price_per_oz   "ln(Price per oz)"
label variable price_per_oz      "Price per oz ($)"
label variable ABV_c             "ABV (%, centered)"
label variable ABV_pct           "ABV (%)"
label variable ln_total_oz       "ln(Total Volume)"
label variable total_oz          "Total Volume (oz)"
label variable is_hazy           "Hazy/NEIPA"
label variable is_imperial       "Imperial/Double"
label variable is_session        "Session"
label variable untappd_rating    "Untappd Rating"
label variable is_regional       "Regional Brewery"
label variable is_large          "Large Brewery"
label variable is_micro          "Micro Brewery"
label variable visual_appeal_z   "Visual Appeal (z-score)"
label variable ABV_c_x_hazy     "ABV x Hazy"
label variable design_z_x_micro "Design x Micro"
label variable is_seasonal       "Seasonal/Limited"
label variable IBU               "IBU"

* ── Summary Statistics ────────────────────────────────────────────────────

* Panel A: Full Sample (continuous variables)
estpost tabstat price_per_oz ln_price_per_oz ABV_pct IBU untappd_rating ///
    total_oz visual_appeal_z ///
    if 1==1, statistics(count mean sd min p50 max) columns(statistics)
esttab using "table2_panel_a.tex", replace ///
    cells("count(fmt(%9.0fc)) mean(fmt(%9.3f)) sd(fmt(%9.3f)) min(fmt(%9.3f)) p50(fmt(%9.3f)) max(fmt(%9.3f))") ///
    noobs nonumber nomtitle booktabs

* Panel B: Main Sample (continuous variables)
estpost tabstat price_per_oz ln_price_per_oz ABV_pct IBU untappd_rating ///
    total_oz ///
    if in_main_sample==1, statistics(count mean sd min p50 max) columns(statistics)
esttab using "table2_panel_b.tex", replace ///
    cells("count(fmt(%9.0fc)) mean(fmt(%9.3f)) sd(fmt(%9.3f)) min(fmt(%9.3f)) p50(fmt(%9.3f)) max(fmt(%9.3f))") ///
    noobs nonumber nomtitle booktabs

* Panel C: Design Subsample (continuous variables)
estpost tabstat price_per_oz ln_price_per_oz ABV_pct IBU untappd_rating ///
    total_oz visual_appeal_z ///
    if in_design_sample==1, statistics(count mean sd min p50 max) columns(statistics)
esttab using "table2_panel_c.tex", replace ///
    cells("count(fmt(%9.0fc)) mean(fmt(%9.3f)) sd(fmt(%9.3f)) min(fmt(%9.3f)) p50(fmt(%9.3f)) max(fmt(%9.3f))") ///
    noobs nonumber nomtitle booktabs

* Dummy variable proportions (N and mean only, per assignment requirements)
estpost tabstat is_hazy is_imperial is_session is_regional is_large ///
    is_seasonal ///
    if 1==1, statistics(count mean) columns(statistics)
esttab using "table2_dummies.tex", replace ///
    cells("count(fmt(%9.0fc)) mean(fmt(%9.3f))") ///
    noobs nonumber nomtitle booktabs

* ── Regression Specifications ─────────────────────────────────────────────

* Col 1: ABV + Volume
* Python verification: N=1387, R2=0.266519, Adj R2=0.265459
*   ABV_c: b=0.063929, se=0.005534, p=0.0000***
*   ln_total_oz: b=-0.448761, se=0.069152, p=0.0000***
eststo col1: reg ln_price_per_oz ABV_c ln_total_oz ///
    if in_main_sample==1, vce(robust)
estat ovtest  // Ramsey RESET
estat vif


* Col 2: + Substyles
* Python verification: N=1387, R2=0.339100, Adj R2=0.336707
*   ABV_c: b=0.065080, se=0.006757, p=0.0000***
*   ln_total_oz: b=-0.440651, se=0.066269, p=0.0000***
*   is_hazy: b=0.142823, se=0.013315, p=0.0000***
*   is_imperial: b=0.020316, se=0.021660, p=0.3483
*   is_session: b=-0.019179, se=0.037723, p=0.6112
eststo col2: reg ln_price_per_oz ABV_c ln_total_oz is_hazy is_imperial is_session ///
    if in_main_sample==1, vce(robust)
estat ovtest  // Ramsey RESET
estat vif


* Col 3: + Rating
* Python verification: N=1387, R2=0.556090, Adj R2=0.554160
*   ABV_c: b=0.013196, se=0.006918, p=0.0565*
*   ln_total_oz: b=-0.401716, se=0.049709, p=0.0000***
*   is_hazy: b=0.025491, se=0.013443, p=0.0579*
*   is_imperial: b=-0.000244, se=0.018964, p=0.9897
*   is_session: b=-0.038237, se=0.030563, p=0.2109
*   untappd_rating: b=0.761117, se=0.042287, p=0.0000***
eststo col3: reg ln_price_per_oz ABV_c ln_total_oz is_hazy is_imperial is_session ///
    untappd_rating ///
    if in_main_sample==1, vce(robust)
estat ovtest  // Ramsey RESET
estat vif


* Col 4: + Brewery Size
* Python verification: N=1387, R2=0.580901, Adj R2=0.578468
*   ABV_c: b=0.020318, se=0.007339, p=0.0056***
*   ln_total_oz: b=-0.368208, se=0.046641, p=0.0000***
*   is_hazy: b=0.027914, se=0.012683, p=0.0277**
*   is_imperial: b=0.009191, se=0.018932, p=0.6273
*   is_session: b=-0.014135, se=0.029107, p=0.6272
*   untappd_rating: b=0.688431, se=0.043213, p=0.0000***
*   is_regional: b=-0.109157, se=0.019472, p=0.0000***
*   is_large: b=-0.144681, se=0.032774, p=0.0000***
eststo col4: reg ln_price_per_oz ABV_c ln_total_oz is_hazy is_imperial is_session ///
    untappd_rating is_regional is_large ///
    if in_main_sample==1, vce(robust)
estat ovtest  // Ramsey RESET
estat vif


* Col 5: + Design
* Python verification: N=748, R2=0.639395, Adj R2=0.634997
*   ABV_c: b=0.031331, se=0.010356, p=0.0025***
*   ln_total_oz: b=-0.322862, se=0.048272, p=0.0000***
*   is_hazy: b=0.044818, se=0.016396, p=0.0063***
*   is_imperial: b=0.011736, se=0.025930, p=0.6508
*   is_session: b=0.012198, se=0.038901, p=0.7539
*   untappd_rating: b=0.558089, se=0.062696, p=0.0000***
*   is_regional: b=-0.159176, se=0.021410, p=0.0000***
*   is_large: b=-0.142899, se=0.036300, p=0.0001***
*   visual_appeal_z: b=0.006734, se=0.007331, p=0.3583
eststo col5: reg ln_price_per_oz ABV_c ln_total_oz is_hazy is_imperial is_session ///
    untappd_rating is_regional is_large visual_appeal_z ///
    if in_design_sample==1, vce(robust)
estat ovtest  // Ramsey RESET
estat vif


* Col 6: + Interactions
* Python verification: N=748, R2=0.648459, Adj R2=0.643205
*   ABV_c: b=0.020987, se=0.016007, p=0.1898
*   ln_total_oz: b=-0.324587, se=0.048588, p=0.0000***
*   is_hazy: b=0.053592, se=0.018877, p=0.0045***
*   is_imperial: b=0.032170, se=0.037392, p=0.3896
*   is_session: b=-0.014308, se=0.047017, p=0.7609
*   untappd_rating: b=0.554283, se=0.058680, p=0.0000***
*   is_regional: b=-0.143564, se=0.022091, p=0.0000***
*   is_large: b=-0.137301, se=0.035772, p=0.0001***
*   visual_appeal_z: b=-0.044136, se=0.019288, p=0.0221**
*   ABV_c_x_hazy: b=0.032066, se=0.019748, p=0.1044
*   design_z_x_micro: b=0.061330, se=0.020513, p=0.0028***
eststo col6: reg ln_price_per_oz ABV_c ln_total_oz is_hazy is_imperial is_session ///
    untappd_rating is_regional is_large visual_appeal_z ABV_c_x_hazy design_z_x_micro ///
    if in_design_sample==1, vce(robust)
estat ovtest  // Ramsey RESET
estat vif


* ── Output Regression Table ───────────────────────────────────────────────
esttab col1 col2 col3 col4 col5 col6 using "table1_regression.tex", ///
    replace booktabs alignment(D{.}{.}{-1}) ///
    b(4) se(4) star(* 0.10 ** 0.05 *** 0.01) ///
    title("Hedonic Price Regression: IPA Market") ///
    mtitles("(1)" "(2)" "(3)" "(4)" "(5)" "(6)") ///
    label ///
    stats(N r2 r2_a F, ///
        labels("Observations" "\(R^{2}\)" "Adjusted \(R^{2}\)" "\(F\)-statistic") ///
        fmt(%9.0fc %9.4f %9.4f %9.2f)) ///
    addnotes("Robust standard errors in parentheses." ///
             "Columns 1--4: Main sample (N=1,387). Columns 5--6: Design subsample (N=748)." ///
             "Base categories: Standard IPA (substyle), Micro brewery (size)." ///
             "ABV is centered at the sample mean.")

* Also export as CSV for reference
esttab col1 col2 col3 col4 col5 col6 using "table1_regression.csv", ///
    replace csv ///
    b(4) se(4) star(* 0.10 ** 0.05 *** 0.01) ///
    label stats(N r2 r2_a F, fmt(%9.0fc %9.4f %9.4f %9.2f))

* ── Diagnostics ───────────────────────────────────────────────────────────

* White's test for heteroskedasticity (Col 4)
quietly reg ln_price_per_oz ABV_c ln_total_oz ///
    is_hazy is_imperial is_session untappd_rating ///
    is_regional is_large ///
    if in_main_sample==1
estat imtest, white

* Cook's Distance for Col 6
quietly reg ln_price_per_oz ABV_c ln_total_oz ///
    is_hazy is_imperial is_session untappd_rating ///
    is_regional is_large visual_appeal_z ///
    ABV_c_x_hazy design_z_x_micro ///
    if in_design_sample==1, vce(robust)
predict cooksd6, cooksd
summarize cooksd6, detail
display "Obs with Cook's D > 4/N: " _N
count if cooksd6 > 4/e(N)

* Jarque-Bera test on residuals (Col 6)
predict resid6, residuals
sktest resid6

* ── Robustness: Cluster-Robust SEs ───────────────────────────────────────

* Cluster on price_per_oz (addresses price discreteness)
eststo col6_cl_price: reg ln_price_per_oz ABV_c ln_total_oz ///
    is_hazy is_imperial is_session untappd_rating ///
    is_regional is_large visual_appeal_z ///
    ABV_c_x_hazy design_z_x_micro ///
    if in_design_sample==1, vce(cluster price_per_oz)

* Cluster on brewery (addresses within-brewery correlation)
encode brewery, gen(brewery_id)
eststo col6_cl_brew: reg ln_price_per_oz ABV_c ln_total_oz ///
    is_hazy is_imperial is_session untappd_rating ///
    is_regional is_large visual_appeal_z ///
    ABV_c_x_hazy design_z_x_micro ///
    if in_design_sample==1, vce(cluster brewery_id)

* Comparison table: HC1 vs Clustered SEs
esttab col6 col6_cl_price col6_cl_brew using "robustness_clustering.tex", ///
    replace booktabs ///
    b(4) se(4) star(* 0.10 ** 0.05 *** 0.01) ///
    title("Robustness: Alternative Standard Error Estimates") ///
    mtitles("HC1 Robust" "Cluster: Price" "Cluster: Brewery") ///
    label ///
    stats(N r2_a, labels("Observations" "Adjusted \(R^{2}\)") fmt(%9.0fc %9.4f)) ///
    addnotes("All models estimated on design subsample (N=748)." ///
             "Column 1: HC1 robust SEs. Column 2: Clustered on price per oz." ///
             "Column 3: Clustered on brewery.")

* ── Coefficient Plot ──────────────────────────────────────────────────────
coefplot col4 col5 col6, drop(_cons ln_total_oz) ///
    xline(0) ///
    title("Coefficient Estimates with 95% CI") ///
    legend(order(2 "Col 4" 4 "Col 5" 6 "Col 6"))
graph export "fig2_coefficient_plot_stata.png", replace width(2400)

* ── End of .do file ───────────────────────────────────────────────────────
capture log close _all

