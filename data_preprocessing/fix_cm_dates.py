"""
Fix Crypto Matter's one-day date shift for Bitcoin (2018-01-28 to 2023-11-22), and
optionally fill missing closes from Yahoo Finance.

1. Date fix (always)
In that period Crypto Matter's row for date t holds the close (and market cap and
24-hour volume) of day t-1: the 00:00 UTC snapshot is labelled with the date it was
taken, not the day it closes. Before and after, the dates match Yahoo's UTC day.
Found by comparing with Yahoo BTC-USD (return correlation and price gap, by year
and day by day); see check_cm_dates.py.

The fix moves close_raw, market_cap and trade_volume in that period one day earlier,
then recomputes every derived column exactly as in btc_daily_preprocessed.metadata.json
(no forward filling). Two dates are affected at the edges:
    2018-01-27   gets two values (its own + the one moved from 01-28): its own is kept.
    2023-11-22   has no value left (11-22 moved to 11-21, 11-23 was already correct).

2. Yahoo fill (with --fill-from-yahoo)
A date with no valid Crypto Matter close gets Yahoo's close for the same date, scaled
to Crypto Matter's price level:
    close = Yahoo close[t] * (Crypto Matter close / Yahoo close)
where the ratio is interpolated in time between the nearest earlier and later days on
which both sources have a price (at most MAX_DAYS away; if only one side is that close,
its ratio is used). So the fill follows Yahoo's move on that day without adding a jump
from the level difference between the two sources.
A missing market cap is filled as close * supply, with supply (market_cap / close)
interpolated the same way. Volume is never filled (Yahoo measures it differently).
close_raw keeps the unchanged API value; the filled price goes into close.
Dates before Yahoo's history (2014-09-17) cannot be filled and stay blank.

Run from the data_preprocessing folder:
    python fix_cm_dates.py                      -> data/btc_daily_date_fixed.csv
    python fix_cm_dates.py --fill-from-yahoo    -> data/btc_daily_date_fixed_filled.csv
or from the project root:
    python data_preprocessing/fix_cm_dates.py --fill-from-yahoo

Options: --input, --output, --yahoo (default data/btc_yahoo_daily.csv; it needs the
columns date and close). Paths you pass to these options are relative to the folder
you run the command from, like any other command-line path.

Output: the same columns as the input, plus
    date_shifted        1 when the row's values were moved here from the next date
    close_source        "cm", "yahoo" (filled) or blank (no price)    [with the fill]
    market_cap_source   "cm", "estimated" (filled) or blank           [with the fill]

In a notebook, on the raw columns before calculating features:
    from fix_cm_dates import shift_dates, fill_from_yahoo
    daily_raw = shift_dates(daily_raw)       # date index, close_raw/market_cap/trade_volume
    daily_raw = fill_from_yahoo(daily_raw, yahoo_close)   # optional; adds close_filled
    # then use close_filled instead of close_raw (positive values only) for the features
"""
import argparse
import datetime as dt
import math
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
LATE_START = pd.Timestamp("2018-01-28")    # first date labelled one day late
LATE_END = pd.Timestamp("2023-11-22")      # last date labelled one day late
RAW = ["close_raw", "market_cap", "trade_volume"]
MAX_DAYS = 7                               # furthest neighbour used for a ratio


# ---------------------------------------------------------------- 1. date fix
def shift_dates(raw, start=LATE_START, end=LATE_END):
    """Move rows dated start..end one day earlier. Keeps the full calendar of `raw`;
    on a clash the row that was already there wins. Adds a 'date_shifted' flag."""
    raw = raw[RAW]
    late = (raw.index >= start) & (raw.index <= end)
    moved = raw[late].copy()
    moved.index = moved.index - pd.Timedelta(days=1)
    kept = raw[~late]
    clash = moved.index.intersection(kept.index[kept.notna().any(axis=1)])
    moved = moved.drop(clash)
    kept = kept.drop(moved.index.intersection(kept.index))   # empty rows: replaced by moved
    out = pd.concat([kept, moved]).sort_index()
    cal = pd.date_range(raw.index.min(), raw.index.max(), freq="D", name="date")
    out = out.reindex(cal)
    out["date_shifted"] = out.index.isin(moved.index).astype(int)
    has_value = out.index[out[RAW].notna().any(axis=1)]
    out.attrs["clash"] = list(clash)
    out.attrs["emptied"] = [end] if end in out.index and end not in has_value else []
    return out


# ---------------------------------------------------------------- 2. Yahoo fill
def interpolate_nearby(known, max_days=MAX_DAYS):
    """Fill the gaps of a daily series by linear interpolation in time between the
    nearest known values, using only neighbours at most max_days away."""
    days = pd.Series(np.arange(len(known), dtype=float), index=known.index)
    has = known.notna()
    prev_day, next_day = days.where(has).ffill(), days.where(has).bfill()
    prev_val, next_val = known.ffill(), known.bfill()
    ok_prev = (days - prev_day) <= max_days
    ok_next = (next_day - days) <= max_days
    w = ((days - prev_day) / (next_day - prev_day)).fillna(0)
    both = prev_val + w * (next_val - prev_val)
    out = both.where(ok_prev & ok_next)
    out = out.fillna(prev_val.where(ok_prev & ~ok_next)).fillna(next_val.where(ok_next & ~ok_prev))
    return known.fillna(out)


def fill_from_yahoo(raw, yahoo_close, max_days=MAX_DAYS):
    """Add close_filled, market_cap_filled, close_source and market_cap_source."""
    d = raw.copy()
    cm = d["close_raw"].where(d["close_raw"] > 0)
    y = yahoo_close.where(yahoo_close > 0).reindex(d.index)
    log_ratio = np.log(cm / y)                                  # only where both exist
    est = y * np.exp(interpolate_nearby(log_ratio, max_days))
    fill = cm.isna() & est.notna()
    d["close_filled"] = cm.where(~fill, est)
    d["close_source"] = np.where(cm.notna(), "cm", np.where(fill, "yahoo", ""))

    mc = d["market_cap"]
    log_supply = np.log((mc / cm).where(mc > 0))
    mc_est = d["close_filled"] * np.exp(interpolate_nearby(log_supply, max_days))
    fill_mc = mc.isna() & mc_est.notna()
    d["market_cap_filled"] = mc.where(~fill_mc, mc_est)
    d["market_cap_source"] = np.where(mc.notna(), "cm", np.where(fill_mc, "estimated", ""))
    return d


def fill_accuracy(raw, yahoo_close, max_days=MAX_DAYS):
    """Leave-one-out test: pretend each Crypto Matter close is missing, fill it from
    Yahoo with the ratio of its neighbours, and compare with the real value."""
    cm = raw["close_raw"].where(raw["close_raw"] > 0)
    y = yahoo_close.where(yahoo_close > 0).reindex(raw.index)
    lr = np.log(cm / y).dropna()
    t = (lr.index - lr.index[0]).days.to_numpy(dtype=float)
    v = lr.to_numpy()
    prev_gap, next_gap = t[1:-1] - t[:-2], t[2:] - t[1:-1]
    ok = (prev_gap <= max_days) & (next_gap <= max_days)
    w = prev_gap / (prev_gap + next_gap)
    pred = v[:-2] + w * (v[2:] - v[:-2])
    err = np.abs(np.exp(pred - v[1:-1]) - 1)[ok]
    naive = np.abs(np.exp(-v[1:-1]) - 1)[ok]                    # raw Yahoo price, no scaling
    ffill = np.abs(cm.loc[lr.index[:-2]].to_numpy() / cm.loc[lr.index[1:-1]].to_numpy() - 1)[ok]
    return {"days tested": int(ok.sum()), "scaled Yahoo fill": np.median(err),
            "raw Yahoo price": np.median(naive), "previous day's close": np.median(ffill),
            "scaled fill, 95th percentile": np.quantile(err, 0.95)}


def load_yahoo(path):
    y = pd.read_csv(path, parse_dates=["date"], index_col="date")["close"]
    saved = dt.date.fromtimestamp(path.stat().st_mtime)
    return y[y.index.date < saved]           # the row for the day it was saved is unfinished


# ---------------------------------------------------------------- features
def add_features(daily):
    """Derived columns, as defined in btc_daily_preprocessed.metadata.json. If the Yahoo
    fill was applied, close and market_cap use the filled values."""
    d = daily.copy()
    if "close_filled" in d:
        d["close"] = d["close_filled"]
        d["market_cap"] = d["market_cap_filled"]
    else:
        d["close"] = d["close_raw"].where(d["close_raw"] > 0)
    d["has_close"] = d["close"].notna().astype(int)
    d["invalid_close"] = (d["close_raw"].notna() & (d["close_raw"] <= 0)).astype(int)
    d["has_market_cap"] = d["market_cap"].notna().astype(int)
    d["has_trade_volume"] = d["trade_volume"].notna().astype(int)
    d["zero_trade_volume"] = (d["trade_volume"] == 0).astype(int)
    prev = d["close"].shift(1)                       # calendar index: t-1 calendar day
    d["price_change"] = d["close"] - prev
    d["simple_return"] = d["close"] / prev - 1
    d["log_return"] = np.log(d["close"] / prev)
    d["volatility_30d_annualized"] = (
        d["log_return"].rolling(30, min_periods=30).std(ddof=1) * math.sqrt(365))
    d["drawdown_from_30d_peak"] = d["close"] / d["close"].rolling(30, min_periods=30).max() - 1
    return d


def yahoo_check(before, after, y):
    """Per year: same-day return correlation and median price gap vs Yahoo."""
    rows = []
    for name, d in (("before", before), ("after", after)):
        c = d["close"]
        cal = pd.date_range(max(c.index.min(), y.index.min()), min(c.index.max(), y.index.max()))
        both = pd.DataFrame({"cm": c, "y": y}).reindex(cal)
        r = np.log(both).diff()
        gap = (both.cm / both.y - 1).abs()
        for yr, g in both.groupby(both.index.year):
            rows.append({"year": yr, "version": name,
                         "corr": r.loc[g.index].corr().iloc[0, 1],
                         "gap": gap.loc[g.index].median()})
    t = pd.DataFrame(rows).pivot(index="year", columns="version", values=["corr", "gap"])
    print("\nDate check against Yahoo BTC-USD (same date): return correlation and median price gap")
    print(f"   {'year':4s}  {'corr before':>11s} {'corr after':>10s}  {'gap before':>10s} {'gap after':>9s}")
    for yr, r in t.iterrows():
        print(f"   {yr:4d}  {r[('corr', 'before')]:11.3f} {r[('corr', 'after')]:10.3f}  "
              f"{r[('gap', 'before')]:10.2%} {r[('gap', 'after')]:9.2%}")


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=HERE / "data" / "btc_daily_preprocessed.csv", type=Path)
    ap.add_argument("--output", default=None, type=Path)
    ap.add_argument("--yahoo", default=HERE / "data" / "btc_yahoo_daily.csv", type=Path)
    ap.add_argument("--fill-from-yahoo", action="store_true",
                    help="fill missing closes (and market caps) from Yahoo")
    a = ap.parse_args()
    if a.output is None:
        name = "btc_daily_date_fixed_filled.csv" if a.fill_from_yahoo else "btc_daily_date_fixed.csv"
        a.output = HERE / "data" / name

    src = pd.read_csv(a.input, parse_dates=["date"], index_col="date")
    missing = [c for c in RAW if c not in src]
    if missing:
        raise SystemExit(f"{a.input} has no column(s) {missing}: it needs the raw API columns.")
    if not (src.index.min() < LATE_START and src.index.max() > LATE_END):
        print("Note: the input does not cover the whole shifted period.")
    y = load_yahoo(a.yahoo) if a.yahoo.exists() else None
    if a.fill_from_yahoo and y is None:
        raise SystemExit(f"--fill-from-yahoo needs the Yahoo file {a.yahoo} (columns date, close).")

    fixed_raw = shift_dates(src)
    extra = ["date_shifted"]
    if a.fill_from_yahoo:
        fixed_raw = fill_from_yahoo(fixed_raw, y)
        extra += ["close_source", "market_cap_source"]
    fixed = add_features(fixed_raw)
    fixed = fixed[[c for c in src.columns if c in fixed] + extra]
    fixed.index.name = "date"
    a.output.parent.mkdir(parents=True, exist_ok=True)
    fixed.to_csv(a.output, date_format="%Y-%m-%d")

    print(f"Input : {a.input}  ({len(src):,} rows)")
    print(f"Output: {a.output}  ({len(fixed):,} rows)")
    print(f"\nDate fix: moved {LATE_START.date()} to {LATE_END.date()} one day earlier "
          f"({int(fixed['date_shifted'].sum()):,} rows)")
    for d in fixed_raw.attrs.get("clash", []):
        print(f"   {d.date()}: had its own value, kept it (the value moved from the next day was dropped)")
    for d in fixed_raw.attrs.get("emptied", []):
        print(f"   {d.date()}: no value left after the move"
              + (", filled from Yahoo if possible" if a.fill_from_yahoo else ", left blank"))

    if a.fill_from_yahoo:
        src_c = fixed["close_source"]
        no_cm = int((src_c != "cm").sum())
        n_y = int((src_c == "yahoo").sum())
        left = fixed.index[src_c == ""]
        print(f"\nYahoo fill: {no_cm} dates had no valid Crypto Matter close; {n_y} filled from Yahoo, "
              f"{len(left)} still blank")
        if len(left):
            early = left[left < y.index.min()]
            print(f"   blank: {len(early)} before Yahoo's first date ({y.index.min().date()})"
                  + (f", {len(left) - len(early)} other: "
                     + ", ".join(str(x.date()) for x in left[left >= y.index.min()][:10])
                     if len(left) > len(early) else ""))
        print(f"   market cap estimated on {int((fixed['market_cap_source'] == 'estimated').sum())} dates")
        acc = fill_accuracy(shift_dates(src), y)
        print(f"   accuracy test (hide each of {acc['days tested']:,} known closes, fill it, compare):")
        print(f"      median error, scaled Yahoo fill  {acc['scaled Yahoo fill']:.3%}"
              f"   (95% of days within {acc['scaled fill, 95th percentile']:.2%})")
        print(f"      median error, raw Yahoo price    {acc['raw Yahoo price']:.3%}")
        print(f"      median error, previous close     {acc['previous day\'s close']:.3%}  (forward fill)")
        print(f"   usable log returns: {int(add_features(shift_dates(src))['log_return'].notna().sum()):,} "
              f"without the fill, {int(fixed['log_return'].notna().sum()):,} with it")

    if y is not None:
        yahoo_check(add_features(src[RAW]), add_features(shift_dates(src)), y)
    else:
        print(f"\n(No Yahoo file at {a.yahoo}: skipped the check against Yahoo.)")


if __name__ == "__main__":
    main()
