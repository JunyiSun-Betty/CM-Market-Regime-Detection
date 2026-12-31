# CM-Market-Regime-Detection

Crypto Matter × Frankfurt School project: four market-regime models, one per paper, and a combiner that
merges their outputs. Each model lives in its own folder; all of them read the shared data layer.

| Paper | Model | Where |
| --- | --- | --- |
| 1 | Gaussian HMM with FRED macro data | branch `FabreXUYY-PAPER1-HMM&FRED` |
| 2 | Bucci & Ciciretti (2022): realized covariance, PCA, clustering | `paper2/` (branch `paper2-mainak`) |
| 3 | Agakishiev et al. (2025): LSTM regime forecasting | [`paper3_regime_lstm/`](paper3_regime_lstm/README.md) |
| 4 | Figà-Talamanca et al. (2021): regime-switching HMMs | branch `paper4-yichi` |
| – | Combiner | to come |

## Layout and rules

```
data_preprocessing/     shared data layer: Crypto Matter client, date fix, per-coin daily files
paper3_regime_lstm/     Paper 3 (this branch); other models in their own folders
```
- The data layer never depends on a model; a model reads the data layer, never another model's folder.
- Crypto Matter data stays out of git, except the four shared coin files and the column definitions in
  `data_preprocessing/data/` (below). Raw downloads are rebuilt by each member with their own API key.
- Every model gives the combiner one daily table: `date, p_bull, p_bear, p_low_vol, p_high_vol`
  (probabilities; blank where a model has no view, e.g. no bull/bear).

## API key

Put the key in a local `.env` file at the repo root (it is in `.gitignore`):

```text
CM_API_KEY=your-key
```

or set `CM_API_KEY` in the shell (a shell value takes priority). The key is sent only in the `X-API-Key`
header. Supported series: `Close`, `Market_cap`, `Trade_volume`, each loaded as its complete history.

## Data layer (`data_preprocessing/`)

| File | What it does |
| --- | --- |
| `crypto_matter.py` | API client: `python crypto_matter.py bitcoin --column Close` |
| `preprocess_btc.ipynb` | BTC download: writes `data/btc_daily_preprocessed.csv` (one row per calendar day, raw values and quality flags, nothing filled) |
| `fix_cm_dates.py` | **Team BTC file**: `python fix_cm_dates.py --fill-from-yahoo` writes `data/btc_daily_date_fixed_filled.csv`; also the helper functions used by `prepare_coin.py` |
| `prepare_coin.py` | Per-coin files for BTC, ETH, LTC, XMR: `python prepare_coin.py --coin eth` (`--find-snapshot-days` rebuilds `data/snapshot_days.csv`) |
| `coins.json` | Per-coin settings: Crypto Matter id, Yahoo ticker, file paths, one-day-late period, start date |
| `explore_coin_data.ipynb` | Exploration of one coin's data, step by step, with plots |

What the date fix does: from 2018-01-28 until November 2023 Crypto Matter labels each close one day late
(the 00:00 UTC snapshot carries the date it was taken). The fix moves those values one day earlier and
recomputes the derived columns; a date with no valid close gets Yahoo's close, scaled to Crypto Matter's
level (dates before Yahoo's history, 2014-09-17, stay blank; `close_source` records the source).
Without `--fill-from-yahoo`, `fix_cm_dates.py` applies only the date fix (`data/btc_daily_date_fixed.csv`).
The evidence for the date shift comes from `check_cm_dates.py` on the `paper2-mainak` branch;
`explore_coin_data.ipynb` shows it per coin.

**Shared coin files (in git).** One file per coin in `data_preprocessing/data/`, all built by
`prepare_coin.py` the same way (date fix, snapshot days, Yahoo fill), all ending on 2026-10-31:

| Coin | File | First row | First usable date | Note |
| --- | --- | --- | --- | --- |
| BTC | `btc_daily_snapshot_fixed.csv` | 2013-04-29 | 2014-04-28 | |
| ETH | `eth_daily_date_fixed_filled.csv` | 2015-08-07 | 2017-12-02 | gaps before 2017-11-09 (no Yahoo history to fill them) |
| LTC | `ltc_daily_date_fixed_filled.csv` | 2013-04-29 | 2014-04-28 | |
| XMR | `xmr_daily_date_fixed_filled.csv` | 2014-05-21 | 2017-12-02 | gaps before 2017-11-09 |

Columns are defined in `btc_daily_preprocessed.metadata.json` (also in git), plus `volatility_returns_used`
(one-day returns in the 30-day volatility window) and `snapshot_removed` (1 on the snapshot days). The
snapshot days are 21 dates (2018-2021) whose Crypto Matter value already belongs to its own date, so the
date fix alone would move them one day too far (e.g. the 2019-01-10 crash onto 2019-01-09). They are found
only with all four coins (`prepare_coin.py --find-snapshot-days`, listed in `data/snapshot_days.csv`).

**The earlier team BTC file.** `btc_daily_date_fixed_filled.csv` (`fix_cm_dates.py --fill-from-yahoo`,
without the snapshot-day fix) is no longer in git on this branch; it stays on `data-preprocessing-Betty`
and in Papers 1 and 2. It differs from `btc_daily_snapshot_fixed.csv` on the 21 snapshot closes and on the
30-day features of the 30 days after each. Not in git either (local only, rebuilt from the API):
`btc_daily_preprocessed.csv`, `btc_yahoo_daily.csv`, `data/raw/`, `snapshot_days.csv`.

## Branches

Each model is developed on its own branch and merged into `main` by pull request. The shared data layer
comes from `data-preprocessing-Betty`.
