# CryptoMatter API connector

This project fetches complete daily market-data histories from CryptoMatter without putting the API key in source code.

## Configure and run

Put the key in a local `.env` file:

```text
CM_API_KEY=your-key
```

Alternatively, set `CM_API_KEY` in your shell. A shell value takes priority over `.env`.
Then run:

```powershell
$env:CM_API_KEY = "your-key"
python .\crypto_matter.py bitcoin --column Close
```

Supported columns are `Close`, `Market_cap`, and `Trade_volume`. The key is read from `CM_API_KEY` and sent only in the `X-API-Key` request header.

Run the local tests with:

```powershell
python -m unittest -v
```

The client loads the complete history, so select date ranges after the fetch. Keep the results cached and refresh no more than daily.

## Prepare BTC for regime models

From the `data_preprocessing` folder, run the notebook `preprocess_btc.ipynb` top to bottom
(it reads the API key from `.env` through `crypto_matter.py`).

This writes `data/btc_daily_preprocessed.csv` with one row per calendar day. It joins
the API's `Close`, `Market_cap`, and `Trade_volume` series by `CreationDate`.
`close_raw` preserves the API value; `close` is blank when that value is missing
or nonpositive. `invalid_close` flags nonpositive source prices. Missing calendar
dates remain blank, and `has_*` columns distinguish missing values from zero.
`zero_trade_volume` flags an observed zero without changing it.

`price_change`, `simple_return`, and `log_return` use the previous calendar day
only when both closes are valid. `volatility_30d_annualized` is the sample
standard deviation of 30 consecutive daily log returns times `sqrt(365)`.
`drawdown_from_30d_peak` is current close divided by the maximum close in
the last 30 consecutive calendar days, minus one. Rolling features stay blank
until their complete windows are available. No missing prices are filled.

## Fix dates and fill gaps (input for `regime_lstm`)

```powershell
python .\fix_cm_dates.py --fill-from-yahoo
```

This reads `data/btc_daily_preprocessed.csv` and `data/btc_yahoo_daily.csv` (a saved
Yahoo Finance BTC-USD daily history) and writes `data/btc_daily_date_fixed_filled.csv`,
the input of `regime_lstm/label_regimes.py`. It does two things:

- From 2018-01-28 to 2023-11-22, CryptoMatter labels each close one day late (the
  00:00 UTC snapshot carries the date it was taken). The script moves those values one
  day earlier and recomputes the derived columns.
- A date with no valid CryptoMatter close gets Yahoo's close for that date, scaled to
  CryptoMatter's price level. Dates before Yahoo's history (2014-09-17) stay blank.
  `close_raw` keeps the API value; `close_source` records where each close came from.

Without `--fill-from-yahoo` it applies only the date fix and writes
`data/btc_daily_date_fixed.csv`. The evidence for the date shift comes from
`check_cm_dates.py` on the `paper2-mainak` branch.
