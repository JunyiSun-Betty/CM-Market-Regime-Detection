# Paper 2: Market Regimes from Co-movement (Covariance + PCA + Clustering)

This branch contains the Paper 2 model of the Crypto Matter × Frankfurt School project "AI-Driven Market Regime
Detection" (owner: Mainak). It follows Bucci and Ciciretti (2022), "Market regime detection via realized
covariances", *Economic Modelling* 111 (preprint: arXiv 2104.03667). All code and results are in the
[`paper2`](paper2) folder.

The idea: in a crisis, assets swing harder **and** start moving together. The model measures that in four steps:

* **Covariance:** rolling 21-day covariance of daily returns for a small basket (BTC, ETH, S&P 500, gold,
  US 10Y yield, VIX), turned into volatilities and correlations. The final version uses the volatilities only.
* **PCA:** compresses these features into 3 principal components.
* **Ward clustering:** splits the days into 2 regimes, **calm** and **high volatility**.
* **Probabilities:** the distance to each cluster centre gives the probability of high volatility, smoothed and
  written in the team's standard output format (`date, p_bull, p_bear, p_low_vol, p_high_vol`).

It is a daily adaptation of the paper, not a replication of its hourly realized covariance (Crypto Matter provides
daily data only).

## Results (updated 27 Dec 2026)

* **Output for the combiner:** [`paper2/outputs_notebook/paper2_output_team_split.csv`](paper2/outputs_notebook/paper2_output_team_split.csv)
  (`date, coin, seed, set, p_bull, p_bear, p_low_vol, p_high_vol`)
* **Full analysis:** [`paper2/paper2_analysis.ipynb`](paper2/paper2_analysis.ipynb), sections 10 to 12 (all tables are
  visible on GitHub without running anything)
* **Shared test for all papers (proposal):** [`paper2/team_test.py`](paper2/team_test.py)

**Setup:** the team's random split (90-day blocks, seven seeds, 60% train / 20% validation / 20% test), four coins
(BTC, ETH, LTC, XMR) and **one model per coin**: the coin + BTC (ETH for the BTC model) + S&P 500, gold, US 10Y yield
and VIX.

**Question of the test:** when the model says HIGH, are the coin's next 20 days really volatile (above the median of the
training days)?

**Test days, average over the four coins and seven seeds**

| Model | Macro F1 | Accuracy | AUC | Volatility after HIGH minus after CALM |
|---|---|---|---|---|
| Benchmark: the coin's own volatility, last 30 days | 0.65 | 68% | 0.73 | +25 pts |
| **Paper 2, volatility only (final version)** | **0.56** | **58%** | **0.60** | **+12 pts** |
| Paper 2, original | 0.42 | 43% | 0.45 | −8 pts |

**AUC per coin on the test days** (0.5 = coin flip, 1 = perfect)

| Coin | Paper 2 original | Paper 2 volatility only | Benchmark |
|---|---|---|---|
| Bitcoin | 0.43 | **0.62** | 0.76 |
| Ethereum | 0.46 | **0.60** | 0.72 |
| Litecoin | 0.46 | **0.60** | 0.73 |
| Monero | 0.44 | **0.58** | 0.73 |

**What changed:** 16 of the 22 original features describe how the markets move *together* (15 correlations and one common
factor), so the original clusters split the days mostly by co-movement and not by how volatile they are. The final version
clusters on the 6 volatilities only. It was chosen on the validation days (macro F1 0.53 vs 0.43), not on the test days.

**In short:** the final version has some skill on all four coins, but it is weaker than the simple benchmark on every
coin, and its results change with the random split (AUC 0.36 to 0.77 across coins and seeds).
**Recommended use:** a small extra input to the combiner, next to the coin's own volatility.

## Combiner of all four papers (first version)

The combiner puts the team's plan (branch `combiner`) into practice: all four models on the same 90-day blocks, seven seeds and
four coins, translated into one language (`p_high_vol`, `p_bull`) and scored with one test against simple rules.

* **Results:** [`paper2/outputs_combiner/RESULTS.md`](paper2/outputs_combiner/RESULTS.md)
* **Notebook:** [`paper2/combiner.ipynb`](paper2/combiner.ipynb)
* **Combined signal:** [`paper2/outputs_combiner/combiner_output.csv`](paper2/outputs_combiner/combiner_output.csv)

The papers use different splits in Git, so the notebook runs each owner's method again on the common split
(`team_models.py`). The results for Papers 1, 3 and 4 are therefore **re-runs, to be confirmed by their owners**.

## Earlier results on the time split (Bitcoin, original version, 27 Nov 2026)

Train up to 2021, validation 2022–23, test 2024 to Oct 2026. The truth was defined differently here (next 20 trading days
above the median of the past 2 years), so these numbers cannot be compared with the tables above.

| Period | Retrained monthly | Benchmark (BTC's own volatility) |
|---|---|---|
| Validation 2022–23 | 58% vs 43% (+15 pts), AUC 0.68 | 56% vs 52% (+4 pts), AUC 0.58 |
| Test 2024 to Oct 2026 | 43% vs 49% (−7 pts), AUC 0.38 | 51% vs 44% (+8 pts), AUC 0.61 |

The numbers are BTC's volatility in the next month after a HIGH vs after a CALM label. The original version worked in
2022–23 (Terra, FTX) but pointed the wrong way in 2024–26. Details are in sections 3 to 9 of the notebook.

![BTC with the high-volatility periods of the original version](paper2/outputs_notebook/chart_regimes_cm.png)

## Folder contents (`paper2/`)
| File | What it does |
|---|---|
| `paper2_analysis.ipynb` | **Main analysis notebook**: sections 1 to 9 = Bitcoin and more coins on the time split; sections 10 to 12 = the team's random split, the shared test and the output for the combiner |
| `team_test.py` | **Shared test**: scores any model file on two questions, volatile (`p_high_vol`) and up (`p_bull`), against the same truth and simple rules |
| `combiner.ipynb` | **Combiner of all four papers** (first version) |
| `team_models.py` | The methods of Papers 1 to 4 on the common split; used by `combiner.ipynb` |
| `FRED_7_series_merged.csv` | Macro data for Paper 1 (copy from Fabre's branch) |
| `data_split_90_days.csv` | The team's split (copy of Elsa's table from branch `paper4-yichi`, folder `data_split`) |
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
`paper2_analysis.ipynb` in Jupyter or VS Code and click **Run All** (about 3 minutes; the notebook needs no key).
Results are saved in `paper2/outputs_notebook/`.

For the combiner, run `paper2_analysis.ipynb` first, then open `combiner.ipynb` and click **Run All** (about 10 minutes).
Results are saved in `paper2/outputs_combiner/`.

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
| `paper2_output_team_split.csv` | **The Paper 2 output for the combiner**: final version, four coins, seven seeds, with the set (train / validation / test) of each day |
| `team_test_paper2_summary.csv` | Shared test, test days, per coin: original, volatility only and benchmark |
| `team_test_paper2_all_runs.csv` | Shared test, every coin, seed and set |
| `comparison_coins.csv` | Original version on four coins, time split |
| `paper2_output_cm.csv` | Original version, Bitcoin only, retrained monthly, Dec 2019 to Oct 2026 |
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
| Volatilities and correlations | Volatilities only in the final version | The correlations hid the volatility signal |
| Hard labels | Probability from distance to each cluster centre | The team output needs probabilities |
| Clusters fitted once | Time split: refitted monthly on past data only. Team split: trained once per seed on the training days | No look-ahead on the time split; same days for all papers on the team split |
| Manhattan distance | Euclidean (scikit-learn's Ward only supports Euclidean) | Library limit |

## Known limits
- No bull/bear: the model only separates calm from highly volatile markets.
- The simple benchmark, the coin's own volatility, is better on every coin.
- The results change with the random split: AUC 0.36 to 0.77 across coins and seeds.
- On a random split the training days can lie after the test days, so it shows whether the model works across different
  market periods, not how it would have performed live.
- Original version: too many HIGH labels on the time split (69% of days) and very sensitive to small data differences
  (small price changes on 76 days changed 21% of the labels).
- Original version: the regime filter lowers the trend rule's Sharpe ratio (full period 0.78 → 0.19, test 0.51 → 0.35).
- The rolling window reacts with a delay, so regimes start and end a little late; the first fits have only about 2 years of history.
- The published paper (clustering best) and the preprint (VLSTAR best) disagree; VLSTAR exists only in R (`starvars`) and is not included here.
