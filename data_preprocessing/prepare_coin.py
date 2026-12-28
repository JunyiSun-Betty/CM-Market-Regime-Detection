"""The data pipeline: build one coin's daily file from Crypto Matter and Yahoo.

Settings per coin (Crypto Matter id, Yahoo ticker, paths, late period, start) are in
coins.json next to this file; paths there are relative to this folder.

1. Download Crypto Matter (close, market cap, volume) and Yahoo closes, and keep both
   in data/raw/. Later runs reuse these files; --refresh downloads again.
2. Find the period in which Crypto Matter labels its closes one day late: the start and
   end that make the closes fit Yahoo best, day by day. On BTC this gives exactly the
   known period (2018-01-28 to 2023-11-22). The end differs by coin. The period actually
   used is the one in coins.json; the report shows both.
3. Blank the closes listed in data/snapshot_days.csv (--find-snapshot-days): they
   already belong to their own date, so moving them would misdate them. Step 4 fills them.
4. Move that period one day earlier, fill missing closes from Yahoo, compute the features
   (all three with the functions of fix_cm_dates.py).
5. Recompute volatility and drawdown so they tolerate the gaps Yahoo cannot fill
   (ETH and XMR before 2017-11-09):
     volatility: sample std of the valid one-day log returns in the last 30 calendar
                 days, times sqrt(365), when at least VOL_MIN_RETURNS of the 30 exist
                 (2014-2017 gaps leave 19 or more). A return across a gap (a two-day
                 return) is never computed, so none enters the window.
     drawdown:   close / highest available close in the last 30 calendar days - 1,
                 when at least DD_MIN_CLOSES of those 30 closes exist.
   Where the window is complete, both equal the strict definitions in
   btc_daily_preprocessed.metadata.json exactly. Missing days themselves, and the day
   after one (no one-day return), keep blank features: they get no regime label.
6. Cut at END, the last date of the BTC file, so every coin has the same test period.

Usage (from the repo root):
    python data_preprocessing/prepare_coin.py --coin eth          build one coin
    python data_preprocessing/prepare_coin.py --find-snapshot-days
        rewrite data/snapshot_days.csv from the raw files of all four coins (once; the
        coin files must then be rebuilt). A day is listed when, inside the late period
        shared by all coins, EVERY coin fits Yahoo's same-day close better than the
        previous day's, by more than MIN_MARGIN log points on average over the coins
        (probably a snapshot taken late in the day; moving it would put a price on the
        wrong day, e.g. the crash of 2019-01-10 on 2019-01-09).
BTC is built from its existing raw files (btc_daily_preprocessed.csv, btc_yahoo_daily.csv)
and is never downloaded here. The column snapshot_removed is 1 on the dates whose close
was blanked in step 3 and refilled.
Writes the coin's "data" file in coins.json and data/<coin>_coverage.txt. The report
gives the first date with complete features, "start" in coins.json, and the
blank days after it.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from crypto_matter import get_series_as_rows
from fix_cm_dates import RAW, add_features, fill_from_yahoo, load_yahoo, shift_dates

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RAW_DIR = HERE / "data" / "raw"
END = pd.Timestamp("2026-10-31")
MIDDLE = pd.Timestamp("2021-01-01")     # a date safely inside the one-day-late period
FEATURES = ["log_return", "volatility_30d_annualized", "drawdown_from_30d_peak"]
VOL_MIN_RETURNS = 15   # one-day returns needed in the 30-day volatility window
DD_MIN_CLOSES = 25     # available closes needed in the 30-day drawdown window
SERIES = {"Close": "close_raw", "Market_cap": "market_cap", "Trade_volume": "trade_volume"}
COINS_FILE = HERE / "coins.json"
SNAPSHOT_COINS = ["btc", "eth", "ltc", "xmr"]
MIN_MARGIN = 0.01      # mean log-point margin for a snapshot day


def load_coins() -> dict:
    return json.loads(COINS_FILE.read_text(encoding="utf-8"))


def download(cfg: dict, cm_path: Path, yahoo_path: Path) -> None:
    import yfinance as yf

    columns = {}
    for api_name, name in SERIES.items():
        rows = get_series_as_rows(cfg["cm_id"], api_name)
        s = pd.Series([v for _, v in rows], index=pd.to_datetime([d for d, _ in rows]), dtype=float)
        if s.index.has_duplicates:
            raise ValueError(f"Duplicate dates in {api_name}")
        columns[name] = s
    raw = pd.DataFrame(columns).sort_index()
    raw.index.name = "date"

    y = yf.Ticker(cfg["yahoo"]).history(period="max", auto_adjust=True)
    if y.empty:
        raise ValueError(f"Yahoo returned no data for {cfg['yahoo']}")
    y.index = y.index.tz_localize(None).normalize()
    y.index.name = "date"
    y = y[~y.index.duplicated(keep="last")].rename(columns=str.lower)

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    raw.to_csv(cm_path, date_format="%Y-%m-%d")
    y[["open", "high", "low", "close", "volume"]].to_csv(yahoo_path, date_format="%Y-%m-%d")


def late_fit_gain(cm: pd.Series, y: pd.Series) -> pd.Series:
    """Per day: |ln(CM / Yahoo previous day)| - |ln(CM / Yahoo same day)|. Negative on days
    that fit better as "one day late"; 0 where either value is missing."""
    cal = pd.date_range(max(cm.index.min(), y.index.min()), min(cm.index.max(), y.index.max()))
    cm, y = cm.where(cm > 0).reindex(cal), y.reindex(cal)
    same = np.log(cm / y).abs()
    late = np.log(cm / y.shift(1)).abs()
    return (late - same).fillna(0)


def find_late_period(cm: pd.Series, y: pd.Series) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Start and end of the one-day-late period that fit Yahoo best: the start minimises the
    sum of late_fit_gain from it to MIDDLE, the end the sum from MIDDLE to it."""
    extra = late_fit_gain(cm, y)
    return extra[:MIDDLE][::-1].cumsum().idxmin(), extra[MIDDLE:].cumsum().idxmin()


def gap_tolerant_features(daily: pd.DataFrame) -> pd.DataFrame:
    """Volatility and drawdown as in step 5 of the module docstring."""
    d = daily.copy()
    window = d["log_return"].rolling(30, min_periods=VOL_MIN_RETURNS)
    warm = d.index >= d["close"].first_valid_index() + pd.Timedelta(days=30)   # full 30 days of history
    has_return = d["log_return"].notna()
    d["volatility_30d_annualized"] = (window.std(ddof=1) * math.sqrt(365)).where(warm & has_return)
    d["volatility_returns_used"] = window.count().where(d["volatility_30d_annualized"].notna())
    peak = d["close"].rolling(30, min_periods=DD_MIN_CLOSES).max()
    d["drawdown_from_30d_peak"] = d["close"] / peak - 1
    return d


def yahoo_by_year(close: pd.Series, y: pd.Series) -> pd.DataFrame:
    r = np.log(pd.DataFrame({"cm": close, "y": y.reindex(close.index)})).diff()
    gap = (close / y.reindex(close.index) - 1).abs()
    return pd.DataFrame({yr: {"return corr": g["cm"].corr(g["y"]), "median gap %": 100 * gap[g.index].median()}
                         for yr, g in r.groupby(r.index.year)}).T.dropna()


def volume_features(daily: pd.DataFrame, yahoo_path: Path) -> pd.DataFrame:
    """Volume and range features for exploration (not yet used by main() or the models).

    From Crypto Matter trade_volume V and market_cap MC (date-fixed, snapshot days blank)
    and Yahoo high/low. Zero or missing volume counts as missing. Every 30-day window
    (t-29..t, calendar days) is a mean of the values present and needs at least
    VOL_MIN_RETURNS of them, as for volatility; the 7-day window needs 5. Only data up
    to day t is used for day t.
        rel_volume         ln V_t - mean of ln V over t-29..t
        volume_trend       mean of ln V over t-6..t - mean of ln V over t-29..t
                           (rising or fading activity; unlike a mean of daily changes it
                           does not need consecutive days, so gaps blank fewer values)
        rel_turnover       ln(V_t / MC_t) - its mean over t-29..t
        amihud_30d         mean of |r_t| / (V_t / MC_t) over t-29..t
        signed_rel_volume  r_t * rel_volume_t
        parkinson_vol_30d  sqrt(mean of ln(H/L)^2 / (4 ln 2) over t-29..t) * sqrt(365)
    """
    v = daily["trade_volume"].where(daily["trade_volume"] > 0)
    mc = daily["market_cap"].where(daily["market_cap"] > 0)
    lv, lt = np.log(v), np.log(v / mc)

    def mean30(s: pd.Series) -> pd.Series:
        return s.rolling(30, min_periods=VOL_MIN_RETURNS).mean()

    out = pd.DataFrame(index=daily.index)
    out["rel_volume"] = lv - mean30(lv)
    out["volume_trend"] = lv.rolling(7, min_periods=5).mean() - mean30(lv)
    out["rel_turnover"] = lt - mean30(lt)
    out["amihud_30d"] = mean30(daily["log_return"].abs() / (v / mc))
    out["signed_rel_volume"] = daily["log_return"] * out["rel_volume"]
    y = pd.read_csv(yahoo_path, parse_dates=["date"], index_col="date")[["high", "low"]]
    y = y[(y["high"] > 0) & (y["low"] > 0)].reindex(daily.index)
    hl2 = np.log(y["high"] / y["low"]) ** 2 / (4 * math.log(2))
    out["parkinson_vol_30d"] = np.sqrt(mean30(hl2)) * math.sqrt(365)
    return out


def build(coin: str, refresh: bool = False) -> dict:
    """Run steps 1-6 for one coin and return the intermediate results (nothing is written
    except the raw downloads, when they are missing or refresh is set)."""
    cfg = load_coins()[coin]
    cm_path, yahoo_path = HERE / cfg["cm_raw"], HERE / cfg["yahoo_raw"]
    if coin == "btc" and refresh:
        raise SystemExit("BTC's raw files come from preprocess_btc.ipynb; --refresh is not supported.")
    if refresh or not (cm_path.exists() and yahoo_path.exists()):
        download(cfg, cm_path, yahoo_path)

    raw = pd.read_csv(cm_path, parse_dates=["date"], index_col="date")
    raw = raw.reindex(pd.date_range(raw.index.min(), raw.index.max(), name="date"))
    y = load_yahoo(yahoo_path)

    found = find_late_period(raw["close_raw"], y)
    start, end = (pd.Timestamp(d) for d in cfg["late_period"])
    days = pd.read_csv(HERE / "data" / "snapshot_days.csv", parse_dates=["date"])["date"]
    original = raw.copy()
    raw.loc[days, RAW] = np.nan
    fixed_raw = shift_dates(raw, start, end)      # before the cut, so the last day is unaffected
    unfilled = add_features(fixed_raw)[:END]
    daily = add_features(fill_from_yahoo(fixed_raw, y))[:END]
    daily = gap_tolerant_features(daily.drop(columns=["close_filled", "market_cap_filled"]))

    # the blanked value would have moved to the previous date, which is the one refilled
    daily["snapshot_removed"] = daily.index.isin(days - pd.Timedelta(days=1)).astype(int)

    complete = daily[FEATURES].notna().all(axis=1)
    if not complete.iloc[-1]:
        raise SystemExit(f"Features are blank on {END.date()}: a recent gap could not be filled.")
    first = complete.idxmax()
    blank = daily.index[~complete & (daily.index >= first)]
    if len(blank) and blank.max() >= y.index.min():
        raise SystemExit(f"Blank features after Yahoo's first date {y.index.min().date()}: "
                         + ", ".join(str(t.date()) for t in blank[blank >= y.index.min()][:10]))
    daily.index.name = "date"
    return {"cfg": cfg, "yahoo_path": yahoo_path, "raw": original, "y": y, "found": found,
            "start": start, "end": end, "days": days, "fixed_raw": fixed_raw,
            "unfilled": unfilled, "daily": daily, "first": first, "blank": blank}


def report(parts: dict) -> str:
    """The coverage text written to data/<coin>_coverage.txt."""
    cfg, daily, unfilled, y = parts["cfg"], parts["daily"], parts["unfilled"], parts["y"]
    found, start, end, first, blank = (parts[k] for k in ("found", "start", "end", "first", "blank"))
    complete = daily[FEATURES].notna().all(axis=1)
    no_cm = unfilled["close"].isna()
    table = pd.DataFrame({
        "no CM close": no_cm.groupby(daily.index.year).sum(),
        "filled": (daily["close_source"] == "yahoo").groupby(daily.index.year).sum(),
        "still blank": daily["close"].isna().groupby(daily.index.year).sum(),
    }).join(yahoo_by_year(unfilled["close"], y).round(3))
    returns = daily.loc[first:, "log_return"]
    lines = [
        f"{cfg['label']}: {daily.index[0].date()} to {daily.index[-1].date()}, {len(daily)} days",
        f"One-day-late period: used {start.date()} to {end.date()}; "
        f"best fit {found[0].date()} to {found[1].date()}",
        f"Snapshot days blanked and refilled: {int(daily['snapshot_removed'].sum())}",
        f"First date with complete features to the end: {first.date()}  (coins.json: {cfg['start']})",
        f"Days from then to 2021-12-31: {len(daily.loc[first:'2021-12-31'])}, "
        f"of which {int((~complete[first:'2021-12-31']).sum())} have blank features (no label)",
        f"Blank-feature days after the start: {len(blank)}"
        + (f", last {blank.max().date()}" if len(blank) else ""),
        f"Volatility values from fewer than 30 returns: "
        f"{int((daily.loc[first:, 'volatility_returns_used'] < 30).sum())} "
        f"(fewest: {int(daily.loc[first:, 'volatility_returns_used'].min())})",
        "", "Per year (Yahoo comparison after the date fix, before the fill):", table.to_string(), "",
        "Largest daily log returns from the start date:",
        returns.loc[returns.abs().nlargest(5).index].round(3).to_string(),
    ]
    return "\n".join(lines)


def find_snapshot_days() -> pd.DataFrame:
    """Days whose Crypto Matter value already belongs to its own date (see the docstring).
    Returns the margin per coin in percent, as written to data/snapshot_days.csv."""
    coins = load_coins()
    margin = {}
    for c in SNAPSHOT_COINS:
        cm = pd.read_csv(HERE / coins[c]["cm_raw"], parse_dates=["date"], index_col="date")["close_raw"]
        y = pd.read_csv(HERE / coins[c]["yahoo_raw"], parse_dates=["date"], index_col="date")["close"]
        cal = pd.date_range(cm.index.min(), cm.index.max(), name="date")
        cm, y = cm.where(cm > 0).reindex(cal), y.reindex(cal)
        margin[c] = np.log(cm / y.shift(1)).abs() - np.log(cm / y).abs()    # > 0: fits same day better
    start = max(coins[c]["late_period"][0] for c in SNAPSHOT_COINS)
    end = min(coins[c]["late_period"][1] for c in SNAPSHOT_COINS)
    m = pd.DataFrame(margin).loc[start:end]
    # skipna=False: a day missing for any coin cannot be judged on all of them
    days = m[(m.min(axis=1, skipna=False) > 0) & (m.mean(axis=1) > MIN_MARGIN)]
    print(f"{len(days)} days between {start} and {end}")
    return (100 * days).round(2)


def main() -> None:
    ap = argparse.ArgumentParser()
    what = ap.add_mutually_exclusive_group(required=True)
    what.add_argument("--coin", choices=list(load_coins()))
    what.add_argument("--find-snapshot-days", action="store_true")
    ap.add_argument("--refresh", action="store_true", help="download the coin's raw data again")
    a = ap.parse_args()
    if a.find_snapshot_days:
        days = find_snapshot_days()
        days.to_csv(HERE / "data" / "snapshot_days.csv", date_format="%Y-%m-%d")
        print(days.round(1).to_string())
        return
    parts = build(a.coin, a.refresh)
    parts["daily"].to_csv(HERE / parts["cfg"]["data"], date_format="%Y-%m-%d")
    text = report(parts)
    (HERE / "data" / f"{a.coin}_coverage.txt").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
