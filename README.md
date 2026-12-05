# Paper 2: Market Regimes from Co-movement (Covariance + PCA + Clustering)

This branch contains the Paper 2 model of the Crypto Matter × Frankfurt School project "AI-Driven Market Regime
Detection" (owner: Mainak). It follows Bucci and Ciciretti (2022), "Market regime detection via realized
covariances", *Economic Modelling* 111 (preprint: arXiv 2104.03667). All code and results are in the
[`paper2`](paper2) folder.

The idea: in a crisis, assets swing harder **and** start moving together. The model measures that in four steps:

* **Covariance:** rolling 21-day covariance of daily returns for a small basket (BTC, ETH, S&P 500, gold,
  US 10Y yield, VIX), turned into volatilities and correlations.
* **PCA:** compresses these features into 3 principal components.
* **Ward clustering:** splits the days into 2 regimes, **calm** and **high volatility**.
* **Probabilities:** the distance to each cluster centre gives the probability of high volatility, smoothed and
  written in the team's standard output format (`date, p_bull, p_bear, p_low_vol, p_high_vol`).

The model is refitted every month on past data only, so no label uses the future. It is a daily adaptation of
the paper, not a replication of its hourly realized covariance (Crypto Matter provides daily data only).

## Results (updated 27 Nov 2026, data up to 31 Oct 2026)

* **Full analysis:** [`paper2/paper2_analysis.ipynb`](paper2/paper2_analysis.ipynb) (all tables, charts,
  observations and conclusion are visible on GitHub without running anything)
* **Team output for the combiner:** [`paper2/outputs_notebook/paper2_output_cm.csv`](paper2/outputs_notebook/paper2_output_cm.csv)
  (retrained monthly, Dec 2019 to Oct 2026)

BTC comes from the team's common file `btc_daily_date_fixed_filled.csv`, all data ends on 31 Oct 2026, and the
results are shown on the team split (**train up to 2021, validation 2022–23, test 2024 to Oct 2026**) for two
ways of training: **retrained every month** and **trained once** and then frozen.

**Key test: BTC volatility over the next month, after a HIGH label vs after a CALM label**

| Period | Retrained monthly | Trained once | Benchmark (BTC's own volatility) |
|---|---|---|---|
| Full period, Dec 2019 to Oct 2026 | 56% vs 52% (+4 pts), AUC 0.50 | – | 63% vs 51% (+12 pts), AUC 0.63 |
| Validation 2022–23 | 58% vs 43% (+15 pts), AUC 0.68 | 58% vs 42% (+15 pts), AUC 0.69 | 56% vs 52% (+4 pts), AUC 0.58 |
| Test 2024 to Oct 2026 | 43% vs 49% (−7 pts), AUC 0.38 | 42% vs 54% (−13 pts), AUC 0.34 | 51% vs 44% (+8 pts), AUC 0.61 |

AUC is scored against the same "truth" for every version: was BTC's volatility over the next 20 trading days
above its median of the past 2 years? 0.5 = coin flip.

![Next-month BTC volatility after HIGH vs CALM, validation and test](paper2/outputs_notebook/chart_split_validation_test.png)

**In short:** Paper 2 measures market-wide stress across crypto and traditional markets. That worked in
2022–23 (Terra, FTX) and beat the benchmark, but in 2024–26 it points the wrong way: it labelled most days HIGH
while Bitcoin's own volatility was at its lowest of the sample, because stock-market volatility and the
BTC–S&P 500 correlation were higher. Retraining monthly vs training once makes no clear difference.
**Recommended use:** not a standalone Bitcoin regime model; at most one low-weight input to the combiner, next to
the simple benchmark, which is the stronger volatility signal here.

## Folder contents (`paper2/`)
| File | What it does |
|---|---|
| `paper2_analysis.ipynb` | **Main analysis notebook**: Paper 2 on the team BTC file + Crypto Matter data vs a Yahoo version, a crypto-only basket and a simple benchmark, on the full period and on the team split, with observations and conclusion |
| `config.py` | Every setting: basket, window, refit schedule, smoothing, costs |
| `fetch_data.py` | Downloads daily prices from Yahoo Finance (BTC, ETH, S&P 500, gold, US 10Y yield, VIX) into `data/` |
| `cm_data.py` | Downloads Crypto Matter data (Close, Market_cap, Trade_volume) and writes a data-quality check |
| `check_cm_dates.py` | Compares Crypto Matter's dates with Yahoo, year by year, for each coin |
| `data_prep.py` | Loads, checks and aligns prices; turns them into daily returns |
| `features.py` | Rolling 21-day covariance, turned into volatilities + correlations |
| `model.py` | PCA + Ward clustering, monthly walk-forward, probabilities, smoothing |
| `backtest.py` | Regime vs. what the price did, transitions, crash-period check, trading test |
| `plots.py` | Charts |
| `run_paper2.py` | Runs the Yahoo version end to end and writes `outputs/` |
| `experiments.py` | Optional: model variants vs. a simple BTC-volatility benchmark |
| `simulate_data.py` | Optional: fake data with known calm/stress periods (a test of the code) |
| `docs/` | Architecture diagrams of the team pipeline and the Paper 2 model |

## Configure and run

Install the packages and download the Yahoo market data (no key needed):

```powershell
cd paper2
pip install -r requirements.txt
python fetch_data.py
```

Put the Crypto Matter key in the terminal, never in code, then download the coins:

```powershell
$env:CM_API_KEY = "your-key"
python cm_data.py --coins bitcoin ethereum litecoin binancecoin monero
```

Put the team BTC file `btc_daily_date_fixed_filled.csv` (shared by Betty) in `paper2/data/`. Then open
`paper2_analysis.ipynb` in Jupyter or VS Code and click **Run All** (about 1 minute; the notebook needs no key).
Results are saved in `paper2/outputs_notebook/`.

Optional checks:

```powershell
python check_cm_dates.py --coins bitcoin ethereum litecoin binancecoin monero
python run_paper2.py --compare
```

`data/` is not in Git (Crypto Matter data stays private): the scripts recreate it, and the team BTC file comes
from Betty.

## Data notes
* **BTC (team file):** equals my own date-fixed Crypto Matter series on all 4,789 Crypto Matter days; the other
  125 missing or zero days are filled from Yahoo's daily moves. Complete from Apr 2014 to 31 Oct 2026.
* **Dates:** from 28 Jan 2018 to 22 Nov 2023, Crypto Matter's CreationDate is one day after the closing day
  (checked against Yahoo for BTC, ETH, LTC, BNB, XMR). The notebook moves those dates back one day for ETH, LTC,
  BNB and XMR (approved by Tobias, 21 Nov 2026). After the fix, BTC matches Yahoo on the same date in every year
  from 2018 (correlation 0.95–1.00).
* **Zeros:** zero prices (same month-end dates for every coin, e.g. 31 Dec 2014, 29 Feb 2016) are treated as missing.
* **Gaps:** gaps of up to 3 days are filled with the last price.

## Outputs (`paper2/outputs_notebook/`)
| File | Meaning |
|---|---|
| `paper2_output_cm.csv` | **Team table** (the official Paper 2 output): CM version, retrained monthly, Dec 2019 to Oct 2026 |
| `paper2_output_cm_trained_once_test.csv` | Team table, CM version trained once on data up to 2023, test period only |
| `paper2_output_crypto_only.csv` | Team table, crypto-only version (for reference) |
| `comparison.csv` | All metrics for the four versions, full period |
| `comparison_split.csv` | All metrics on validation 2022–23 and test 2024 to Oct 2026, retrained monthly vs trained once |
| `chart_next_month_volatility.png` | The key test, full period: BTC volatility next month after HIGH vs CALM labels |
| `chart_split_validation_test.png` | The same test on validation and test |
| `chart_regimes_cm.png`, `chart_regimes_crypto_only.png` | BTC price with the high-volatility periods shaded |

## What we kept and what we changed
| Paper | Ours | Why |
|---|---|---|
| Hourly prices, monthly realized covariance | Daily prices, rolling 21-day covariance, updated daily | We only have daily data, and we need a daily answer |
| 9 (preprint) / 7 (published) futures | BTC, ETH, S&P 500, gold, US 10Y yield, VIX | Crypto plus the market around it |
| 3 principal components, Ward clustering, 2 regimes | Same | Faithful to the paper |
| Hard labels | Probability from distance to each cluster centre | The team output needs probabilities |
| Clusters fitted once | Refitted monthly on past data only (trained once also shown on the team split) | No look-ahead in the backtest |
| Manhattan distance | Euclidean (scikit-learn's Ward only supports Euclidean) | Library limit |

## Known limits
- No bull/bear: the model only separates calm from highly volatile markets.
- It captures market-wide stress rather than Bitcoin's own volatility: it worked in 2022–23 but failed in the test period 2024–26.
- Too many HIGH labels: 69–77% of days, against 16–28% for the benchmark.
- Very sensitive to small data differences: switching to the team BTC file changed BTC's daily return by more than 0.1%
  on only 76 days, yet 21% of the labels changed.
- The regime filter lowers the trend rule's Sharpe ratio (full period 0.78 → 0.19, test 0.51 → 0.35).
- The rolling window reacts with a delay, so regimes start and end a little late; the first fits have only about 2 years of history.
- The published paper (clustering best) and the preprint (VLSTAR best) disagree; VLSTAR exists only in R (`starvars`) and is not included here.
