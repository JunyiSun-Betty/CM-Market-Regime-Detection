# Cryptocurrency Price Analysis and HMM Data Preparation Report

Generated on 2026-11-27.

## 1. Data Source & Sample Period

This analysis reads the existing cleaned Crypto Matter (CM) files in data_preparation/clean and uses Close as the price variable. Close values missing from CM were filled from Yahoo Finance during data preparation; no forward fill is used. The sample checks summarize coverage and price validity before transformation.
Inclusive sample period: 2014-03-29 to 2026-10-31. Unless set manually, it is the latest unbroken window of valid daily closes shared by all selected assets.
One calendar day before the requested start is loaded only to calculate the first in-sample difference when its Close is valid.

### Valid data window

| item | bitcoin |
|---|---|
| first date in file | 2013-04-29 |
| last date in file | 2026-10-31 |
| unusable calendar days | 20 |
| latest unbroken valid start | 2014-03-29 |
| latest unbroken valid end | 2026-10-31 |
| valid days in block | 4600 |

### Sample and data-quality checks

| item | bitcoin |
|---|---|
| input file | data_preparation/clean/btc_daily_date_fixed_filled.csv |
| source rows | 4934 |
| source order ascending | True |
| invalid-date rows excluded | 0 |
| requested start | 2014-03-29 |
| requested end | 2026-10-31 |
| requested calendar days | 4600 |
| available Close values | 4600 |
| first valid Close date in sample | 2014-03-29 |
| last valid Close date in sample | 2026-10-31 |
| previous-day Close date used for first difference | 2014-03-28 |
| missing calendar dates in load window | 0 |
| invalid Close values in sample | 0 |
| Close values filled from Yahoo in sample | 125 |
| previous-day Close available | False |

## 2. Price Transformation

Daily price differences: d_t = P_t - P_(t-1).
Daily simple returns: R_t = P_t / P_(t-1) - 1.
Daily logarithmic price differences: r_t = log(P_t) - log(P_(t-1)).
Each change is assigned to its ending date and is computed only when both prices are valid and the dates are consecutive. No scaling, winsorization, or outlier deletion is applied. The observation counts and date ranges below show the resulting coverage.

### Transformation sample counts

| item | bitcoin |
|---|---|
| price-difference observations | 4599 |
| first price-difference date | 2014-03-30 |
| last price-difference date | 2026-10-31 |
| simple-return observations | 4599 |
| first simple-return date | 2014-03-30 |
| last simple-return date | 2026-10-31 |
| log-difference observations | 4599 |
| first log-difference date | 2014-03-30 |
| last log-difference date | 2026-10-31 |

## 3. Descriptive Statistics

These statistics describe the location, spread, and shape of each series. Quartiles use linear interpolation, standard deviation uses ddof=1, skewness is bias-corrected, and kurtosis is unbiased Fisher excess kurtosis.

### Daily Price Differences — Descriptive Statistics

| statistic | bitcoin |
|---|---|
| Minimum | -11093.00 |
| 25th Percentile (Q1) | -144.01 |
| Median | 1.22 |
| Mean | 16.74 |
| 75th Percentile (Q3) | 174.73 |
| Maximum | 8186.00 |
| Standard Deviation | 1138.44 |
| Skewness | -0.09 |
| Excess Kurtosis | 12.40 |

### Daily Simple Returns — Descriptive Statistics

| statistic | bitcoin |
|---|---|
| Minimum | -0.3015 |
| 25th Percentile (Q1) | -0.0123 |
| Median | 0.0009 |
| Mean | 0.0017 |
| 75th Percentile (Q3) | 0.0154 |
| Maximum | 0.5189 |
| Standard Deviation | 0.0352 |
| Skewness | 0.6214 |
| Excess Kurtosis | 15.5754 |

### Daily Logarithmic Price Differences — Descriptive Statistics

| statistic | bitcoin |
|---|---|
| Minimum | -0.3588 |
| 25th Percentile (Q1) | -0.0124 |
| Median | 0.0009 |
| Mean | 0.0011 |
| 75th Percentile (Q3) | 0.0153 |
| Maximum | 0.4180 |
| Standard Deviation | 0.0351 |
| Skewness | -0.1417 |
| Excess Kurtosis | 11.4737 |

## 4. Stationarity Test Results

ADF tests the null of a unit root; KPSS tests the null of trend stationarity. ADF uses regression=c, autolag=AIC, and the default maximum lag; KPSS uses regression=ct and nlags=auto. These are implementation choices because the source study does not specify these settings. Conclusions use alpha=0.05: a series is stationary when ADF rejects a unit root and KPSS does not reject stationarity, and inconclusive when the two tests disagree. KPSS p-values outside the statsmodels look-up table are shown as bounds (for example, > 0.10). The full test output is listed in the appendix.

### ADF and KPSS summary

| coin | variable | ADF stat | ADF p-value | KPSS stat | KPSS p-value | Conclusion (5%) |
|---|---|---|---|---|---|---|
| bitcoin | Daily Price Differences | -10.438 | < 0.001 | 0.045 | > 0.10 | Stationary |
| bitcoin | Daily Simple Returns | -67.776 | < 0.001 | 0.109 | > 0.10 | Stationary |
| bitcoin | Daily Logarithmic Price Differences | -67.852 | < 0.001 | 0.090 | > 0.10 | Stationary |

## 5. Yahoo Fill Impact

Close values filled from Yahoo Finance are retained as provided in the cleaned input. The table reports their count, how many price differences involve a Yahoo-filled value, and whether any of those differences are zero.

| item | bitcoin |
|---|---|
| Close filled from Yahoo in price sample | 125 |
| valid price differences | 4599 |
| differences involving a Yahoo-filled Close | 246 |
| zero price differences | 2 |
| zero differences involving a Yahoo-filled Close | 0 |
| first-day difference available | False |

## 6. Model Input Summary

The exported file contains the daily Close and finite daily price differences, simple returns, and logarithmic price differences per date, with no lagged AR(1) field. The summary records the final observation counts and date coverage.

| item | bitcoin |
|---|---|
| input file | data_preparation/model_input_data/bitcoin_model_input.csv |
| exported columns | date, coin, close, price_diff, simple_return, log_return |
| observations | 4599 |
| first date | 2014-03-30 |
| last date | 2026-10-31 |
| duplicate dates | 0 |
| invalid input values | 0 |

## 7. Data Quality Considerations and Limitations

- The reference study analyzes Bitcoin, Ethereum, Litecoin, and Monero prices from CoinMarketCap over January 1, 2016–October 15, 2019. This notebook defaults to bitcoin, reads the project's cleaned CM data, and uses the detected data window, which can extend beyond the paper's period; add coin IDs to coins to extend coverage.
- The input has already undergone the project's date correction and cleaning. Close values missing from CM were filled from Yahoo Finance and are retained and counted; mixing two price sources may differ from the paper's single-source CoinMarketCap series.
- Daily price differences (the paper's model variable) and logarithmic price differences are both carried forward as candidate inputs for the GWN-HMM and AR(1)-HMM models because all three transformed series are stationary; simple returns are exported for reference only. The input is chosen on the validation set in the model notebook, and this notebook does not estimate either model.
- The daily Close P_t is exported on each row only to convert return forecasts into price-difference forecasts and to compute trading-strategy gains; it is not a model input variable.
- The reference does not report all test implementation settings. The ADF and KPSS trend and lag settings documented above are explicit implementation choices, so results may not reproduce the published values exactly.
- Quartiles use standard definitions and are not adjusted to match reported values. The input is already cleaned, which may differ from the original source series. No train/test split, model fitting, parameter optimization, or return standardization is performed.
- Stationarity results use the full sample and describe the data only. The train/validation/test split and the final model input are chosen in the model notebook.

## Appendix: Detailed Stationarity Test Output

| coin | variable | test | statistic | p-value | p-value bound | used lag | observations | null hypothesis | reject null (5%) | unexpected warnings |
|---|---|---|---|---|---|---|---|---|---|---|
| bitcoin | Daily Price Differences | ADF | -10.438 | 1.54e-18 | None | 30 | 4599 | Unit root | True | None |
| bitcoin | Daily Price Differences | KPSS | 0.045 | 0.1 | > | 1 | 4599 | Trend stationarity | False | None |
| bitcoin | Daily Simple Returns | ADF | -67.776 | 0 | None | 0 | 4599 | Unit root | True | None |
| bitcoin | Daily Simple Returns | KPSS | 0.109 | 0.1 | > | 7 | 4599 | Trend stationarity | False | None |
| bitcoin | Daily Logarithmic Price Differences | ADF | -67.852 | 0 | None | 0 | 4599 | Unit root | True | None |
| bitcoin | Daily Logarithmic Price Differences | KPSS | 0.090 | 0.1 | > | 7 | 4599 | Trend stationarity | False | None |
