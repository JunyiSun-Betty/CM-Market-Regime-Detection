# LSTM regime forecasting (BTC, ETH, LTC, XMR)

Following Agakishiev, Härdle, Becker & Zuo (2025), *Regime switching forecasting for
cryptocurrencies*, Digital Finance 7:107–131 (`literature/` folder). This folder
covers step 1 of the paper (regime forecasting); the reinforcement-learning trader is
out of scope.

## Run

From the repo root (`CM-Market-Regime-Detection/`), with the project `.venv`
(`pip install -r paper3_regime_lstm/requirements.txt`):

```powershell
# Data, once per coin (btc, eth, ltc, xmr): see data_preprocessing/coins.json
.venv\Scripts\python data_preprocessing/prepare_coin.py --coin eth

# Model: every step in order; finished steps are skipped (--force redoes them, --dry-run lists them)
.venv\Scripts\python paper3_regime_lstm/run.py --coin eth --jobs 7     # one run
.venv\Scripts\python paper3_regime_lstm/run.py --all --jobs 7          # every run + comparison tables
```

The runs are defined in `runs.json`: `btc`, `eth`, `ltc`, `xmr`, `pooled` (chronological split);
`btc_common` (BTC from the ETH/XMR start date); `btc_before` (the first BTC analysis, on the team file before
the snapshot-day fix; outputs directly in `outputs/`); `<coin>_blocks`, `pooled_blocks` (random 90-day blocks);
`<coin>_team90_s<seed>` (the team's split with a Rally regime, in `runs_team90.json`; see the section below).
Each step is also a script that runs on its own, e.g. `python paper3_regime_lstm/train_lstm.py --coin eth
--features regime --jobs 7`.

## Code structure

| Script | Step | Reads | Writes (in the run's `outputs/...` folder) |
| --- | --- | --- | --- |
| `run.py` | runs the steps below in order | `runs.json` | (calls the scripts) |
| `config.py` | settings of every run; `--make-block-split` builds the random-block calendar | `runs.json`, `../data_preprocessing/coins.json` | `outputs/blocks90/split.csv` |
| `label_regimes.py` | 1. regime labels (paper Table 2), cutoffs from the training period | the coin's data file | `<coin>_regimes.csv/.png`, `regime_summary.txt` |
| `build_dataset.py` | 2. LSTM inputs: 3-day windows, standardisation, Eq. 2 weights; pooled runs stack the four coins | regimes CSV (+ forecaster CSV for `mech`) | `lstm_dataset_<set>.npz`, `dataset_summary_<set>.txt`, `scaler.json` |
| `forecaster.py` | known-information forecaster (no training); its probabilities are the `mech` inputs | regimes CSV, coin data, `lstm_dataset_base.npz` | `mechanical_<coin>.csv`, `mechanical_test.json` |
| `train_lstm.py` | 3. train 5 λ × 5 seeds per input set, score on validation | `lstm_dataset_<set>.npz` | `step3_training_<set>/` |
| `evaluate_test.py` | 4. pick the model on validation, test it once, LIME | `step3_training_*/` | `step4_test/` (`base`, `regime`), `step4_test_base_regime_mech/` |
| `compare_coins.py` | 5. tables across coins: persistence, forecaster, own and pooled LSTM | `step4_test*/`, `mechanical_test.json` | `outputs/coin_comparison*.txt/.csv` |
| `team_split.py` | team 90-day split: one split file per seed and the 28 team runs | `team_split/data_split_90_days.csv` | `outputs/team90/split_seed_<seed>.csv`, `runs_team90.json` |
| `export_team90.py` | the team's standard files for the combiner | team runs' `mechanical_*.csv`, `step4_test_regime/` | `outputs/team90/paper3_*_team90.csv` |
| `compare_team90.py` | tomorrow's regime on the team split, 4 coins × 7 seeds | team runs | `outputs/team90/coin_comparison_team90.txt/.csv` |
| `explore_regimes.ipynb`, `explore_volume_features.ipynb` | exploration (see below) | regimes CSV, forecaster CSV, coin data | nothing |

```
data_preprocessing/prepare_coin.py -> coin data file
  -> label_regimes -> build_dataset (base, regime) -> forecaster -> build_dataset (mech)
  -> train_lstm (each set) -> evaluate_test -> compare_coins
```

## Results for all coins

Test period 2024-01-01 to 2026-10-31, 1,035 days per coin. Mean over 5 seeds. "Caught" are predicted
switches to the right regime; "false" are changes predicted on days without a switch.

| Coin | Test switches | Persistence macro-F1 | Own model: macro-F1 / caught / false | Pooled model: macro-F1 / caught / false |
| --- | --- | --- | --- | --- |
| BTC | 14 | 0.979 | 0.978 / 0.0 / 0.2 | 0.978 / 0.4 / 1.0 |
| ETH | 17 | 0.972 | 0.961 / 0.0 / 5.2 | 0.970 / 0.4 / 3.6 |
| LTC | 19 | 0.969 | 0.963 / 0.2 / 3.4 | 0.966 / 1.0 / 2.6 |
| XMR | 18 | 0.963 | 0.942 / 0.2 / 11.2 | 0.957 / 0.2 / 2.8 |
| All | 68 | | 0.4 caught / 20.0 false | 2.0 caught / 10.0 false |

- **The BTC finding holds for the other coins.** No model beats persistence on macro-F1 for any coin, and
  almost no switches are anticipated.
- **Pooling helps a little, not enough.** With 250 training switches instead of 52-76, macro-F1 is higher
  than the own model's for ETH, LTC and XMR and equal for BTC. It still catches only about 2 of 68 switches.
- **BTC from December 2017** (`btc_common`, 40 training switches): 0.977 against 0.979 for persistence,
  0 of 10 switches caught. The shorter history does not change the conclusion.
- Selected configurations: `regime`, lambda 0.75 for ETH, LTC, XMR and pooled; `regime`, lambda 0 for BTC and
  `btc_common`. For BTC, lambda 0, 0.25 and 0.5 all have validation switch F1 of 0, so the rule ended in a
  tie that it does not define how to break; this makes no difference to the conclusion.

Limits:
- Coins move together: since 2018, ETH, LTC and XMR are in the same regime as BTC on 65-72% of days. Pooled
  switches are not independent evidence, and the four tests are not four independent confirmations.
- Each coin has only 14-19 test switches, so differences of one or two switches mean little.
- "High" means high for that coin: percentile cutoffs and scaling are fitted per coin on its training period.
- ETH and XMR train on 1,488 days, about half of BTC and LTC.
- The settings and the selection rule were fixed on the first BTC analysis and not changed for the other
  coins. The BTC test period had been seen before the data fix.

### Data preparation per coin

- **Start dates:** BTC and LTC 2014-04-28; ETH and XMR 2017-12-02. Crypto Matter has ETH and XMR earlier, but
  its gaps cannot be filled before Yahoo starts (2017-11-09). Starting earlier with a gap-tolerant volatility
  was tested and rejected: the very volatile early years raise the cutoffs, leaving ETH 4 validation switches.
- **One-day-late labels:** from 2018-01-28 Crypto Matter dates its closes one day late. The end differs by
  coin: BTC 2023-11-22, ETH 11-18, LTC 11-16, XMR 11-19 (best fit to Yahoo; a few edge days are near-ties).
- **Snapshot days:** on 21 days in that period the close already belongs to its own date, so moving it put
  e.g. the crash of 2019-01-10 on 2019-01-09. These closes are treated as missing and filled from Yahoo
  (`data_preprocessing/prepare_coin.py --find-snapshot-days`). This changed 111 BTC regime labels (2.4%) and the BTC
  switches from 78/17/12 to 76/17/14 (train/validation/test).

### Exploration notebooks

All saved with their plots; they write nothing.
- `data_preprocessing/explore_coin_data.ipynb` (set `COIN`; open from `data_preprocessing/`): raw Crypto
  Matter against Yahoo, the one-day date shift and how its period is found, the 21 snapshot days, the Yahoo
  fill, the three features, and all four coins side by side (return correlations, volatility).
- `explore_regimes.ipynb` (set `COIN`; open from this folder): price shaded by regime, regime shares and
  switches per split and year, p_sigma and p_d against the Table 2 cutoffs, and how often the four coins
  share a regime or switch on the same day.
- `explore_volume_features.ipynb` (open from this folder): the volume features below.

### Volume features (exploration only)

The paper's LSTM uses on-chain data and no traded volume. `prepare_coin.volume_features` builds six volume and
range features from Crypto Matter volume and market cap and Yahoo high/low (`rel_volume`, `volume_trend`,
`rel_turnover`, `amihud_30d`, `signed_rel_volume`, `parkinson_vol_30d`). They are not used by any model and
not written to the coin files. The notebook checks them on **training and validation days only**:
- `rel_volume` and `volume_trend` carry a small, real signal: they predict a larger-than-usual move and a
  rise in volatility for every coin, and on days the forecaster predicts no switch, the switch rate rises
  from 0.8% (lowest fifth of `rel_volume`) to 2.2% (highest fifth). Added to the forecaster's P(switch) in a
  logistic check, they improve the validation log-likelihood only slightly.
- `amihud_30d`, `signed_rel_volume`: no relation with the next day; `rel_turnover` repeats `rel_volume`;
  `parkinson_vol_30d` repeats the model's volatility (rank correlation 0.95).
- Crypto Matter's BTC and LTC volume in 2015-2016 is 10 to 150 times Yahoo's and falls back abruptly in
  early 2017; XMR spikes in late 2018. Volume levels are not comparable across these breaks.
- A 2.2% switch rate rarely lifts a forecast above 0.5, so a `vol` LSTM (`mech` + `rel_volume` +
  `volume_trend`) would hardly catch more switches; it should be judged against `mech` on top 3n and Brier.
  It has not been trained.

## Why the LSTM catches no switches, and a forecaster that does

Tomorrow's regime is a fixed formula (Table 2) of tomorrow's 30-day volatility, tomorrow's return
and today's regime (which a buffer zone keeps). 29 of the 30 returns in tomorrow's volatility window are already known today, so many switches
are decided before tomorrow's return comes in. The return that drops out of the window decides
them, and the `base` and `regime` inputs show neither it nor how close today's percentiles are to
the Table 2 thresholds.

### The known-information forecaster (`forecaster.py`)

The forecaster applies the regime rules to
every plausible value of the one unknown, tomorrow's return, and counts the outcomes. For each day t:

1. Keep the 29 returns t−28..t. They stay in tomorrow's 30-day window; the return of day t−29 drops out.
2. Take every training-period daily log return of the coin (about 2,800 for BTC and LTC, 1,500 for
   ETH and XMR) as a candidate for tomorrow's return r.
3. For each candidate, compute what tomorrow's labels would be, the same way `label_regimes.py` does:
   - volatility = sample std of the 30 returns (the 29 plus r) × √365;
   - p_σ = its percentile among the training-period volatilities, p_r = r's percentile among the
     training returns, p_d = (p_σ + 1 − p_r) / 2;
   - Table 2 zone. In a buffer zone tomorrow keeps today's regime.
4. P(Low), P(High), P(Distress) = the share of candidates that give each regime. All candidates have
   equal weight. P(switch) = 1 − P(today's regime). The forecast is the regime with the highest P.

Two variants of the candidates:
- **unconditional:** the training returns as they are;
- **scaled:** each training return divided by the previous day's daily volatility, then multiplied
  by today's daily volatility, since returns are larger in turbulent periods.

The variant is chosen on validation with the same selection rule as the LSTM. Scaled was chosen for
ETH; the other coins use unconditional, since the two tie on validation and the simpler one is kept.

**Example, BTC on 2024-04-19.** Today's volatility is 0.512 and p_σ is 0.311, in Buffer 1 (0.3–0.4),
so the regime stays High. Tomorrow the −3.6% return of 2024-03-21 drops out of the window. With
r = 0%, the volatility falls to 0.497, below the training 30th percentile (0.504), so tomorrow is Low.
Any return between −2.5% and +2.4% gives Low; larger ones keep the volatility in Buffer 1 and the regime High.
64% of the training returns are that small, so P(Low) = 0.64 and the forecast is a switch to Low.
The actual return was +0.8%, and 2024-04-20 was Low.

**What it uses.** Only data known at the close of day t, the training returns and the training
cutoffs. Checked by changing all later non-training data, which leaves each day's forecast unchanged.
Two caveats:
- On training days, the candidates include that day's own next return, as 1 of about 2,800. This
  affects only training-day forecasts, which the `mech` LSTM uses as inputs, not the test scores.
- On the random-block split, "training returns" come from years before and after the test blocks.

The output is `mechanical_<prefix>.csv` in each run folder (P_Low, P_High, P_Distress, P_switch per day,
plus P_switch of both variants) and `mechanical_test.json` (validation table, chosen variant, test metrics).

The `mech` feature set gives the LSTM the same information. It is `regime` plus, per day, the
forecaster's three probabilities, p_sigma and p_d (11 inputs per day).

`run.py` includes the forecaster and the `mech` set for the runs that have them in `runs.json`; the
`mech` model is tested in `step4_test_base_regime_mech/` (selection among all three sets) and compared
with `compare_coins.py --set mech`.

Chronological test period (mean over 5 seeds for the LSTMs). "Top 3n" is the number of true switches
among the 3n days with the highest P(switch), where n is the number of test switches; it does not
depend on the 0.5 cutoff of argmax. Brier is the squared error of P(switch); lower is better.

| Coin | Test switches | Of these, decided even by a 0% return | Persistence macro-F1 | Forecaster: macro-F1 / caught / false | Own `mech` LSTM | Pooled `mech` LSTM |
| --- | --- | --- | --- | --- | --- | --- |
| BTC | 14 | 7 | 0.979 | 0.988 / 7 / 1 | 0.986 / 4.8 / 0.2 | 0.987 / 7.0 / 1.4 |
| ETH | 17 | 8 | 0.972 | 0.976 / 7 / 2 | 0.978 / 8.2 / 4.2 | 0.978 / 8.4 / 2.0 |
| LTC | 19 | 10 | 0.969 | 0.983 / 10 / 2 | 0.981 / 9.6 / 2.8 | 0.982 / 10.0 / 3.0 |
| XMR | 18 | 8 | 0.963 | 0.976 / 8 / 1 | 0.961 / 5.4 / 5.2 | 0.972 / 5.8 / 1.0 |
| All | 68 | 33 | | 32 caught / 6 false | 28.0 / 12.4 | 31.2 / 7.4 |

Top 3n: forecaster 8 / 11 / 13 / 12; pooled `mech` 7.6 / 11.0 / 14.2 / 13.0 (BTC / ETH / LTC / XMR).

- **Persistence is beaten for the first time.** The forecaster has a higher macro-F1 than persistence
  for every coin. It catches 32 of 68 switches with 6 false alarms, against about 2 caught with the
  `base`/`regime` LSTMs.
- **This is close to the limit for price data.** 33 of the 68 switches would happen even with a 0%
  return tomorrow. The others depend on tomorrow's return itself and are caught only occasionally.
- **The LSTM learns the forecaster, nothing more.** With `mech` the selection rule picks `mech` for every
  coin and the pooled model. Its results are close to the forecaster's, without beating it: pooled 31.2
  caught and 7.4 false. LIME ranks the forecaster's `next_P_Low_t-0` first for Low and High on every coin,
  and current volatility for Distress.
- **Random 90-day blocks give the same picture for the forecaster** (`outputs/blocks90/coin_comparison_blocks.txt`):
  27 of 52 switches caught with 5 false alarms; the `regime` LSTMs caught 2-3. The `mech` LSTM was not run
  on the block split.
- **The forecaster is the model to use:** it is simpler, needs no training and can be read directly.
  It forecasts the arithmetic of the regime definition; the return-driven switches would need other
  information, such as the paper's on-chain data, or a longer horizon.

## Random 90-day blocks (extra experiment)

The chronological split tests every coin on a single period (2024-2026). As a check, the same
pipeline was also run with random blocks (`config.py --make-block-split`, outputs in `outputs/blocks90/`):

```powershell
.venv\Scripts\python paper3_regime_lstm/run.py --coin pooled_blocks --jobs 7   # the four *_blocks runs first
.venv\Scripts\python paper3_regime_lstm/compare_coins.py --set blocks
```

- **Split:** 2014-04-28 to 2026-10-31 in 51 blocks of 90 days; 35 train, 8 validation, 8 test, chosen at
  random with seed 0. Every coin uses the same dates. A first version drew each block independently; that
  draw gave 7 validation blocks and ETH only 2 validation switches, so the counts were fixed and the new
  draw kept as it came.
- **Gap:** a training day within 33 days (30-day features + 3-day window) of a validation or test day, and a
  validation day within 33 days of a test day, is not used (825 days). Checked: no training sample has a
  validation or test day within 33 days.
- **Cutoffs and scaler:** fitted on the training blocks, which span all years.
- In this draw, validation is mostly Distress days (BTC: 382 of 621) because some held-out blocks fell in
  turbulent periods.

Test results (mean over 5 seeds; test days: BTC and LTC 720, ETH and XMR 540):

| Coin | Test switches | Persistence macro-F1 | Own model: macro-F1 / caught / false | Pooled model: macro-F1 / caught / false |
| --- | --- | --- | --- | --- |
| BTC | 16 | 0.977 | 0.961 / 1.4 / 12.6 | 0.967 / 0.8 / 8.2 |
| ETH | 11 | 0.973 | 0.970 / 0.0 / 1.4 | 0.967 / 0.4 / 2.6 |
| LTC | 13 | 0.979 | 0.971 / 1.0 / 6.4 | 0.965 / 1.2 / 11.0 |
| XMR | 12 | 0.960 | 0.936 / 0.0 / 6.6 | 0.954 / 0.2 / 2.0 |
| All | 52 | | 2.4 caught / 27.0 false | 2.6 caught / 23.8 false |

- **Same conclusion as the chronological split:** persistence has the highest macro-F1 for every coin,
  and about 2-3 of 52 switches are caught, with roughly 10 times as many false switches.
- Testing on periods spread over 2014-2026 instead of 2024-2026 does not change this, so the result is
  not specific to the calm recent period.
- Pooling does not help here: it catches as few switches as the own models.
- `regime`, lambda 0.75 was chosen for BTC, LTC, XMR and pooled. For ETH all four `regime` settings with
  lambda < 1 had validation switch F1 of 0, so the rule ended in a tie and picked lambda 0.
- Limits: one random draw of blocks; held-out blocks are not independent of nearby training blocks
  beyond the 33-day gap (regimes can last months); "Low" and "High" are defined by cutoffs from all eras.

### Chronological split vs random blocks

`base`/`regime` LSTMs (the ones run on both splits; mean over 5 seeds) and the forecaster, totals over
BTC, ETH, LTC and XMR. The two splits have different test days, so scores are compared with
persistence on the same days, not with each other.

| | Chronological (68 test switches) | Random blocks (52 test switches) |
| --- | --- | --- |
| Own LSTM, macro-F1 below persistence (mean) | −0.010 | −0.013 |
| Own LSTM: caught / false | 0.4 (0.6%) / 20.0 | 2.4 (4.6%) / 27.0 |
| Pooled LSTM, macro-F1 below persistence (mean) | −0.003 | −0.009 |
| Pooled LSTM: caught / false | 2.0 (2.9%) / 10.0 | 2.6 (5.0%) / 23.8 |
| Forecaster: caught / false | 32 (47%) / 6 | 27 (52%) / 5 |

- In both splits the LSTMs are below persistence for every coin, and the forecaster is above it.
- On the random blocks the LSTMs catch slightly more switches, but with more false alarms.
- The chronological split is the main result: it trains on the past and tests on the future. In the
  block split, the cutoffs, the scaler and the forecaster's candidate returns also come from years
  after some test days.

## Team 90-day split with a Rally regime (combiner step 1)

For the combiner (`combiner/README.md` on branch `combiner`), every paper is run on the team's split and
writes the team's standard file. Paper 3 keeps its question: **tomorrow's regime**.

```powershell
.venv\Scripts\python paper3_regime_lstm/team_split.py           # split files + runs_team90.json (28 runs)
.venv\Scripts\python paper3_regime_lstm/run.py --team90 --jobs 7  # all runs, then the export and the table
```

**Split.** `team_split/data_split_90_days.csv` is a copy of the team table (branch `paper4-yichi`, folder
`data_split`): 36 blocks of 90 days from 2017-11-04 to 2026-09-17, 60/20/20, seeds 42, 1, 2, 3, 4, 21, 78.
`team_split.py` turns each seed into a Paper 3 split file (`outputs/team90/split_seed_<seed>.csv`):
- validation and test days are the team's, unchanged;
- training days within 33 days of a validation or test day become `gap`, as in the block runs above. This leaves
  1,254 to 1,551 of the team's 1,980 training days, depending on the seed;
- days outside the team table (BTC and LTC before 2017-11-04, every coin after 2026-09-17) are `gap`: they serve only
  as history for the 30-day features and the regime carry-over.

Cutoffs, the forecaster's candidate returns, the scaler and the LSTM use the training days of that seed only.
Checked on BTC, seed 42: scrambling every validation and test return after a day t (and the 30-day volatilities
built on them) leaves the labels and both forecaster variants up to day t unchanged, for three days t.
One run per coin and seed, `<coin>_team90_s<seed>` (`runs_team90.json`): the forecaster and the `regime` LSTM
(5 λ × 5 seeds, Paper 3's selection rule on validation), no LIME.

**Rally regime (not in the paper).** The team runs add a fourth regime, the mirror of Distress:
- Rally score `p_u = (p_σ + p_r) / 2`. A day with `p_u > 0.85` is Rally: high volatility and a very large rise.
- Checked right after Distress. The two never meet, since both would need `p_σ > 1.2`.
- Buffer 2 keeps Rally, as it keeps Distress.
- Switched on by `"rally": true` in a run (`label_regimes.py`, `build_dataset.py`, `train_lstm.py`,
  `evaluate_test.py`, `forecaster.py`). All other runs are unchanged: rerunning `btc` and `btc_blocks` reproduces their
  committed outputs exactly.

What Rally does to the regimes:
- **76% of all switches** on the team days are now Distress↔Rally: in a volatile period every very large down day
  gives Distress and every very large up day gives Rally.
- Distress and Rally runs last a median of **3 days**; High lasts 20 and Low 29.
- BTC, seed 42: 45 / 11 / 14 train / validation / test switches with three regimes, 151 / 64 / 101 with Rally.
- So the new switches depend on the sign of tomorrow's large move, which the price data cannot tell. This is a
  finding, kept as it is.

**Results: tomorrow's regime** (`compare_team90.py`, `outputs/team90/coin_comparison_team90.txt`). Test days,
mean over the 7 seeds (macro-F1 range in brackets). Caught / false: totals over the 7 seeds. LSTM: the
best-validation seed of the chosen λ.

| Coin | Test switches | Persistence macro-F1 | Forecaster: macro-F1 / caught / false | LSTM: macro-F1 / caught / false |
| --- | --- | --- | --- | --- |
| BTC | 471 | 0.865 (0.834–0.888) | 0.872 (0.843–0.896) / 46 / 12 | 0.843 (0.805–0.884) / 37 / 129 |
| ETH | 506 | 0.874 (0.830–0.899) | 0.883 (0.840–0.908) / 60 / 15 | 0.846 (0.803–0.890) / 40 / 144 |
| LTC | 471 | 0.875 (0.833–0.896) | 0.883 (0.838–0.902) / 53 / 15 | 0.866 (0.822–0.894) / 31 / 68 |
| XMR | 511 | 0.857 (0.817–0.895) | 0.865 (0.822–0.899) / 39 / 4 | 0.845 (0.800–0.893) / 82 / 130 |
| All | 1,959 | | 198 caught / 46 false | 190 caught / 471 false |

Brier score of P(switch) on test days (mean): persistence 0.111, forecaster 0.076, LSTM 0.105.

- **The forecaster beats persistence in 27 of the 28 coin-and-seed tests**, as on the other splits. Its gain is
  small (+0.008 macro-F1), because most switches are now Distress↔Rally flips that it cannot see coming. It catches
  10% of the switches, against about half without Rally.
- **The LSTM is below persistence in 24 of 28 tests.** It predicts more switches than the forecaster, with about
  10 times as many false ones. Chosen λ: 0.5 in 14 runs, 0 and 0.25 in 7 each.
- Validation days give the same picture: forecaster 164 caught / 44 false, LSTM 220 / 283, of 1,911 switches.

**Output for the combiner** (`outputs/team90/`):
| File | Model |
| --- | --- |
| `paper3_forecaster_team90.csv` | known-information forecaster (variant chosen on validation: unconditional in 26 runs, scaled in 2) |
| `paper3_lstm_team90.csv` | regime LSTM, chosen on validation |

The columns are `date, coin, seed, set, p_bull, p_bear, p_low_vol, p_high_vol`, then `P_Low, P_High,
P_Distress, P_Rally, regime_today`:
- The row of day t is the forecast for day t+1, from data up to the close of day t.
- The combiner's answer key is tomorrow's regime by Table 2 + Rally: Low = low vol; High, Distress and Rally = high
  vol; Rally = bull, Distress = bear (Low and High days are neither).
- So `p_low_vol = P_Low`, `p_high_vol = P_High + P_Distress + P_Rally` (written as `1 − P_Low`),
  `p_bull = P_Rally`, `p_bear = P_Distress`. `p_bull` and `p_bear` do not sum to 1.
- `set` is the team's set of day t. All team days are included, training days too.
- `export_team90.py` checks the contract on every write: 28 coin-seed pairs, no duplicate rows, probabilities in
  [0, 1] that sum to 1, and `set` equal to the team table.

Caveats:
- "High" starts near the 30th–40th volatility percentile, so `p_high_vol` is above 0.5 on more days than "above the median".
  It is close to 0 or 1 on most days.
- ETH and XMR start on 2017-12-02, so they have no value on the first 28 days of the team table.
- The LSTM file has no row on the last day of a block whose next day is a `gap` training day (about 5 test days
  per coin and seed), and none on gap training days.
- On training days the forecaster's candidate returns include that day's own next return (1 of about 1,500). This affects
  training rows only.
- On a random split, training days can lie after test days. The result shows whether the model works across
  market periods, not how it would have done live.
- The LSTM file uses one model per run, the best-validation seed, not the average of the 5 seeds.

---

**Everything below describes the method, shared by all coins, and the first BTC analysis (`btc_before`),
made before the snapshot-day fix. Its numbers are kept as published.**

## Status

| Step | Script | Status |
| --- | --- | --- |
| 1. Label regimes | `label_regimes.py` | Done for all runs |
| 2. Build LSTM inputs and Eq. 2 weights | `build_dataset.py` | Done: `base`, `regime` for all runs; `mech` for the chronological coins and pooled |
| Known-information forecaster | `forecaster.py` | Done for the chronological and block runs of each coin |
| 3. Train LSTM for each λ, evaluate on validation | `train_lstm.py` | Done for every run and input set above |
| 4. Select on validation, final test, LIME | `evaluate_test.py` | Done; LIME for single-coin runs only |
| 5. Compare coins | `compare_coins.py` | Done: chronological, blocks, `mech` |
| Volume features | `prepare_coin.volume_features` | Explored only (notebook); no model trained |

## Decisions so far

**Data**
- Rows from 2014-04-28 to 2026-10-31 (4,570 days). Before 2014-04-28 the 30-day features have blanks.
- Splits: train to 2021-12-31, validation 2022–2023, test 2024 onward.

**Regime labels (step 1)**
- p_σ = percentile rank of `volatility_30d_annualized`; p_r = percentile rank of the 1-day `log_return`.
- Percentile cutoffs come from the training period (2014-04-28 to 2021-12-31) only and are applied to every day.
- p_d = (p_σ + 1 − p_r) / 2.
- Each day is first placed in a paper Table 2 zone, checked in this order:
  1. p_d > 0.85 → Distress
  2. p_σ < 0.3 → Low
  3. 0.3 ≤ p_σ ≤ 0.4 → Buffer 1 (Table 2 says 0.3 < p_σ; p_σ = 0.3 exactly is put here)
  4. 0.4 < p_σ ≤ 0.6 → High
  5. 0.6 < p_σ ≤ 0.7, or p_d ≤ 0.85 → Buffer 2 (the "or" covers p_σ > 0.7 without distress)
- Low, High and Distress days take that regime. A buffer zone is not a regime: on a buffer day
  the previous day's regime is kept until another regime is properly reached.
  p_d > 0.85 is only possible when p_σ > 0.7, so Distress never conflicts with Low or High.
- If the very first day is in a buffer, it gets Low when p_σ ≤ 0.5, else High.
- The zone is saved in the `zone` column next to `regime`.

**LSTM inputs (step 2)**
- Two input sets, compared on validation:
  - `base`: `log_return`, `volatility_30d_annualized`, `drawdown_from_30d_peak` (3 per day).
  - `regime`: the same 3 plus a one-hot of that day's regime (6 per day), as in the paper's Table 8
    (`Low_t-0`, `Distress_t-1`, …). The regime on day t is known at the close of day t, so no look-ahead.
  - The paper's on-chain metadata (Table 1) is not available from the CryptoMatter API and is not used.
- Window: days t−2, t−1, t → target = regime on day t+1 (paper Table 3 / Fig. 2 / Table 8).
- A sample belongs to the split of its target day.
- Standardization uses the mean and std of training rows only (`outputs/scaler.json`).
- Eq. 2 loss weights, computed on training targets for λ ∈ {0, 0.25, 0.5, 0.75, 1}:
  `w = (1−λ)·T/n_class + λ·S/n_switch_class · I{switch}`.
  The printed Eq. 2 has no switch indicator on the second term; without it switch days get no extra weight,
  which contradicts the paper's text, so the indicator is included.
- The weights are saved as computed, not rescaled. Their mean falls from 3.0 (λ = 0) to 0.08 (λ = 1);
  Adam scales each update by the gradient's own size, so this barely affects training, but
  training-loss values are not comparable across λ.

## Results so far

| Split | Days | Low | High | Distress | Switches |
| --- | --- | --- | --- | --- | --- |
| Train | 2,805 | 1,090 | 933 | 782 | 78 |
| Validation | 730 | 480 | 184 | 66 | 17 |
| Test | 1,035 | 845 | 190 | 0 | 12 |

- Typical regime run lasts 24–35 days; only 4 runs last a single day.
- Zones over all 4,570 days: Low 2,018, Buffer 2 1,158, High 747, Buffer 1 455, Distress 192.
  820 of the 1,158 Buffer 2 days have p_σ > 0.7 without distress; on those days the previous
  regime carries over, even when it is Low.
- Distress is persistent because buffer 2 keeps it while volatility stays high (e.g. much of 2017).
  This follows the paper's rule as written.
- The test period has no Distress days: BTC volatility is lower since 2024 (median 0.43 vs 0.62 in training),
  and the cutoffs are fixed on 2014–2021.
- At λ = 0.5 switch days get roughly 2× the weight of normal days (5% of total weight);
  at λ = 1 non-switch days get zero weight, so only 78 training samples count.

## Step 3 results (validation 2022–2023, 730 days, 17 switches)

Model: LSTM(18, ReLU cell) → Dense(18, ReLU) → Dropout 0.4 → Dense(3, softmax); Adam lr 3e-4,
batch 32, 100 epochs, Eq. 2 weighted cross-entropy; best epoch by validation macro-F1; 5 seeds per λ.

Metrics: macro-F1 over the classes present; switch recall = share of the 17 true switches predicted
correctly; switch precision = share of predicted switches that were correct; switch F1 combines the two
(0 for a model that never predicts a switch); false switch = share of non-switch days with a predicted change.
Mean ± std over 5 seeds.

| Model | Macro-F1 | Switch recall | Switch precision | Switch F1 | False switch |
| --- | --- | --- | --- | --- | --- |
| Persistence (tomorrow = today) | 0.966 | 0 | — | 0 | 0% |
| `base` λ = 0 | 0.865 ± 0.004 | 0.39 | 0.11 | 0.168 | 7.6% |
| `base` λ = 0.25 | 0.863 ± 0.003 | 0.44 | 0.12 | 0.184 | 7.8% |
| `base` λ = 0.5 | 0.861 ± 0.005 | 0.40 | 0.11 | 0.169 | 7.9% |
| `base` λ = 0.75 | 0.855 ± 0.008 | 0.41 | 0.10 | 0.166 | 8.4% |
| `base` λ = 1 | 0.475 ± 0.181 | 0.57 | 0.03 | 0.063 | 48.7% |
| `regime` λ = 0 | 0.966 ± 0.001 | 0.01 | 0.50* | 0.021 | 0.0% |
| `regime` λ = 0.25 | 0.966 ± 0.001 | 0.01 | 0.25* | 0.021 | 0.1% |
| `regime` λ = 0.5 | 0.967 ± 0.002 | 0.04 | 0.46* | 0.063 | 0.1% |
| `regime` λ = 0.75 | 0.966 ± 0.001 | 0.07 | 0.30 | 0.113 | 0.4% |
| `regime` λ = 1 | 0.222 ± 0.113 | 0.64 | 0.02 | 0.041 | 75.4% |

\* averaged over the seeds that predicted at least one switch.

- `base`: without the current regime the LSTM cannot tell which side of a buffer zone it is on, so it
  calls many false switches (about 54 of 713 normal days); most of its predicted switches are wrong.
- `regime`: with the regime history it learns persistence (macro-F1 equal to the baseline) and only
  rarely predicts a switch. Raising λ from 0 to 0.75 slowly trades a few false switches for a few
  caught switches (λ = 0.75: about 1.2 of 17 caught, 0.4% false switches).
- λ = 1 trains on the 78 switch samples only and is unstable for both sets.

### Selection rule for the final model (fixed before the test set is used)

Among all 10 configurations (2 feature sets × λ ∈ {0, 0.25, 0.5, 0.75, 1}), keep those whose mean
validation macro-F1 is at least persistence − 0.02 (= 0.946). Pick the one with the highest mean
validation switch F1. If none qualifies, pick the highest mean validation macro-F1.
`evaluate_test.py` applies this rule mechanically. With the results above it picks **`regime`, λ = 0.75**.
The 5 seeds of that configuration are evaluated once on the test set; the best-validation seed is used
for the confusion matrix, the plot and LIME.

## Step 4 results (test 2024-01-01 to 2026-10-31, 1,035 days, 12 switches)

Chosen model: `regime`, λ = 0.75. The 5 seeds were retrained and reproduce step 3 exactly
(same best epoch and validation macro-F1). The test period has only Low and High days, so macro-F1
is over those two classes.

| Model | Macro-F1 | Accuracy | Switches caught | Switch F1 | False switch |
| --- | --- | --- | --- | --- | --- |
| Persistence | 0.981 | 0.988 | 0 of 12 | 0 | 0% |
| LSTM `regime` λ = 0.75 (5 seeds) | 0.973 ± 0.004 | 0.983 ± 0.002 | 0 of 12 | 0 | 0.5% ± 0.2% |

- The LSTM catches none of the 12 test switches and adds a few false ones (best seed: 5 false switches,
  4 of them to Distress during the February 2026 sell-off; Distress never occurs in the test labels).
  It is slightly below persistence on every metric.
- So with the 3 price features + regime history, the model learns persistence and cannot
  anticipate switches out of sample. The paper's Table 4 F1 of 1.000 at λ = 0.5 is not reproduced;
  the paper does not define which F1 it reports, and it also used on-chain metadata.
- LIME (average |weight| rank over all test windows, 1 = most influential; `outputs/step4_test/lime_average_rank.csv`):
  - Low and High: today's regime dominates (`regime_High_t-0` average rank 1.0 for High;
    `regime_Low_t-0` 2.8 and `volatility_t-0` 3.1 for Low).
  - Distress: 30-day volatility dominates (`volatility_t-0` 1.5, `volatility_t-1` 2.5), then regime history.
  - Daily return and drawdown rank low for all classes.
  This matches the paper's Table 8, where `vol_t-0` and the regime of day t-0 also rank highest.

## Outputs

Not in git (rebuilt by `run.py`, which skips only steps whose outputs exist): the `.npz` datasets and the
`*_regimes.csv` label files (they hold Crypto Matter prices; the team keeps CM data out of git; the first
BTC analysis's files below were committed before this rule). Everything else is committed. The table
describes the first BTC analysis (`btc_before`, directly in `outputs/`); every other run has the same files in
its own folder (`outputs/<run>/`, block runs in `outputs/blocks90/<run>/`).

| File | Contents |
| --- | --- |
| `outputs/btc_regimes.csv` | Date, close, 3 features, p_σ, p_r, p_d, Table 2 zone, regime, switch flag, split |
| `outputs/btc_regimes.png` | BTC price colored by regime, split boundaries dashed |
| `outputs/regime_summary.txt` | Regime counts, switches and run lengths per split |
| `outputs/lstm_dataset_<set>.npz` | `X_*` (n×3×3 for `base`, n×3×6 for `regime`), `y_*` (0 Low, 1 High, 2 Distress), `prev_*` (regime on day t), `date_*` (target dates), `w_train_lambda_*`, `input_names` |
| `outputs/scaler.json` | Training mean and std per feature |
| `outputs/dataset_summary_<set>.txt` | Sample counts and weight table |
| `outputs/step3_training_<set>/validation_summary.txt` | Mean/std per λ, baseline, confusion matrices |
| `outputs/step3_training_<set>/runs.csv` | Best epoch and metrics for each of the 25 runs |
| `outputs/step3_training_<set>/training_curves.csv` | Loss and validation metrics per epoch per run |
| `outputs/step3_training_<set>/models/*.pt` | Best-seed weights per λ (PyTorch state_dict) |
| `outputs/step3_training_<set>/config.json` | Dataset and hyperparameters |
| `outputs/step4_test/test_summary.txt` | Selection table, chosen model, test metrics vs persistence, confusion matrices, LIME top 10 |
| `outputs/step4_test/test_runs.csv` | Test metrics per seed, with a check that each seed reproduces step 3 |
| `outputs/step4_test/test_predictions.csv` | Per test day: true, today's and predicted regime (best-validation seed) |
| `outputs/step4_test/test_regimes.png` | Test-period price coloured by defined vs predicted regime |
| `outputs/step4_test/lime_average_rank.csv` | Average LIME rank of every input × day per class (paper Table 8) |
| `outputs/step4_test/selection.json`, `*.pt` | Chosen configuration and its best-validation model |
