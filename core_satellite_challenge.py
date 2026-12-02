"""
Core-satellite challenge: 70% SPY + 30% momentum satellite, always fully invested.

ONE fixed design, chosen before running (no variants are selected from):
  * Core: 70% SPY (the S&P 500).
  * Satellite: 30% in the top 3 equity ETFs by blended momentum (average of the 1, 3, 6 and
    12-month returns), equal weight, re-picked monthly, no cash, no trend filter.
  * Signal at month-end close, trade the next close, 5 bps cost on satellite turnover.

Pass rules (fixed before seeing results), checked in EACH era (start-2015 and 2016-2026):
    - CAGR higher than SPY
    - Sharpe higher than SPY
Alpha, beta and the alpha t-stat are also printed. They are NOT a pass rule here because a 30%
satellite can only move results a little, so significance is hard to reach; read them as context.

Honesty note: the earlier tests in this project showed that 2016-2026 favored US stocks and
punished cash-holding. This design was chosen after seeing that, so the only fully clean test is
forward paper trading.

Run:  python core_satellite_challenge.py
"""
VERSION = "core_satellite_challenge v1"

import time

import numpy as np
import pandas as pd

# ==========================================================
# CONFIG
# ==========================================================
RISK = [
    "QQQ", "VUG", "XLK", "XLY", "XLV", "XLF", "XLE", "XLI", "XLP", "XLU",
    "IWM", "VTV", "VTI", "EFA", "EEM", "VNQ",
]
CASH = "BIL"
CASH_PROXY = "SHY"          # stands in for BIL before 2007
BENCH = "SPY"               # the S&P 500 benchmark and the trend-filter symbol
EXTRA = ["SHY", "SPY", "VEU", "VXUS"]
DATA_START = "2003-01-01"

COST_BPS = 5
SKIP_DAYS = 21
TREND_DAYS = 200



# ==========================================================
# DATA
# ==========================================================
def download_prices() -> pd.DataFrame:
    import yfinance as yf

    tickers = sorted(set(RISK + [CASH] + EXTRA))
    last_error = None
    for attempt in range(1, 4):
        try:
            raw = yf.download(tickers, start=DATA_START, auto_adjust=True,
                              progress=False, group_by="column", threads=False)
            if isinstance(raw.columns, pd.MultiIndex):
                close = raw["Close"] if "Close" in raw.columns.get_level_values(0) \
                    else raw.xs("Close", axis=1, level=1)
            else:
                close = raw
            close = close.dropna(how="all")
            if len(close) > 1000 and all(t in close.columns for t in tickers):
                index = pd.DatetimeIndex(close.index)
                if index.tz is not None:
                    index = index.tz_localize(None)
                close.index = index.normalize()
                return close.sort_index()
            last_error = f"only {len(close)} rows / columns {list(close.columns)}"
        except Exception as error:
            last_error = repr(error)
        print(f"Download attempt {attempt} failed: {last_error}")
        time.sleep(10 * attempt)
    raise SystemExit(f"Could not download price data: {last_error}")


def splice(primary: pd.Series, proxy: pd.Series) -> pd.Series:
    """Use primary's returns where it exists, otherwise the proxy's."""
    primary_ret = primary.pct_change()
    returns = primary_ret.where(primary_ret.notna(), proxy.pct_change())
    first = returns.first_valid_index()
    out = (1 + returns.fillna(0.0)).cumprod() * 100
    out[out.index < first] = np.nan
    return out


def build_close(raw: pd.DataFrame) -> pd.DataFrame:
    close = raw.copy()
    close[CASH] = splice(raw[CASH], raw[CASH_PROXY])
    close["VXUS"] = splice(raw["VXUS"], raw["VEU"])
    return close



SAT_TOP_N = 3
SAT_WEIGHT = 0.30
SPLIT_YEAR = 2016


# ==========================================================
# STRATEGY
# ==========================================================
def momentum_blend(close: pd.DataFrame) -> pd.DataFrame:
    parts = [close / close.shift(n) - 1 for n in (21, 63, 126, 252)]
    return sum(parts) / len(parts)


def run_satellite(close: pd.DataFrame, top_n: int) -> pd.Series:
    returns = close.pct_change().fillna(0.0)
    mom = momentum_blend(close)
    month_ends = close.groupby([close.index.year, close.index.month]).tail(1).index
    cols = RISK + [CASH]

    signals = {}
    for date in month_ends:
        row = mom.loc[date, RISK].dropna()
        if row.empty:
            continue
        weights = {s: 0.0 for s in cols}
        for symbol in row.sort_values(ascending=False).head(top_n).index:
            weights[symbol] = 1.0 / top_n
        weights[CASH] = 1.0 - sum(weights.values())
        signals[date] = weights

    W = pd.DataFrame(signals).T.reindex(close.index).ffill().shift(2).dropna()
    gross = (W * returns[cols].loc[W.index]).sum(axis=1)
    turnover = W.diff().abs().sum(axis=1)
    turnover.iloc[0] = W.iloc[0].abs().sum()
    return gross - turnover * COST_BPS / 10_000


def metrics(r: pd.Series) -> dict:
    equity = (1 + r).cumprod()
    years = len(r) / 252
    std = r.std()
    return {
        "CAGR %": (equity.iloc[-1] ** (1 / years) - 1) * 100,
        "Vol %": std * np.sqrt(252) * 100,
        "Sharpe": (r.mean() / std * np.sqrt(252)) if std > 0 else float("nan"),
        "Max DD %": (equity / equity.cummax() - 1).min() * 100,
        "Total %": (equity.iloc[-1] - 1) * 100,
    }


def alpha_beta(strategy: pd.Series, market: pd.Series):
    y, x = strategy.values, market.values
    n = len(y)
    beta = np.cov(y, x, ddof=1)[0, 1] / np.var(x, ddof=1)
    alpha_daily = y.mean() - beta * x.mean()
    resid = y - alpha_daily - beta * x
    sigma = resid.std(ddof=2)
    sxx = ((x - x.mean()) ** 2).sum()
    se_alpha = sigma * np.sqrt(1 / n + x.mean() ** 2 / sxx)
    return alpha_daily * 252 * 100, beta, alpha_daily / se_alpha


def window_return(r: pd.Series, start: str, end: str) -> float:
    part = r.loc[start:end]
    return ((1 + part).prod() - 1) * 100 if len(part) else float("nan")


# ==========================================================
# REPORT
# ==========================================================
def report(close: pd.DataFrame) -> None:
    spy_all = close[BENCH].pct_change().fillna(0.0)
    sat = run_satellite(close, SAT_TOP_N)
    spy = spy_all.loc[sat.index]
    blend = (1 - SAT_WEIGHT) * spy + SAT_WEIGHT * sat

    print(f"Period: {sat.index[0].date()} to {sat.index[-1].date()}")
    print(f"Design: {1 - SAT_WEIGHT:.0%} SPY + {SAT_WEIGHT:.0%} top-{SAT_TOP_N} momentum satellite "
          f"(always invested)\n")
    print(pd.DataFrame({
        "Core-satellite": metrics(blend),
        "S&P 500 (SPY)": metrics(spy),
        "Satellite alone": metrics(sat),
    }).round(2).to_string())

    alpha, beta, t_stat = alpha_beta(blend, spy)
    diff = blend - spy
    tracking_error = diff.std() * np.sqrt(252) * 100
    info_ratio = diff.mean() * 252 * 100 / tracking_error if tracking_error > 0 else float("nan")
    print(f"\nvs SPY: alpha {alpha:+.2f}% per year | beta {beta:.2f} | alpha t-stat {t_stat:.2f} "
          f"| tracking error {tracking_error:.2f}% | information ratio {info_ratio:.2f}")

    checks = []
    eras = ((f"{sat.index[0].year}-{SPLIT_YEAR - 1}", blend.index.year < SPLIT_YEAR),
            (f"{SPLIT_YEAR}-{blend.index[-1].year}", blend.index.year >= SPLIT_YEAR))
    for label, mask in eras:
        mb, ms = metrics(blend[mask]), metrics(spy[mask])
        print(f"\nEra {label}:")
        print(pd.DataFrame({"Core-satellite": mb, "S&P 500 (SPY)": ms}).round(2).to_string())
        checks.append((f"{label}: CAGR higher than SPY ({mb['CAGR %']:.2f}% vs {ms['CAGR %']:.2f}%)",
                       mb["CAGR %"] > ms["CAGR %"]))
        checks.append((f"{label}: Sharpe higher than SPY ({mb['Sharpe']:.2f} vs {ms['Sharpe']:.2f})",
                       mb["Sharpe"] > ms["Sharpe"]))

    print("\nPASS/FAIL (rules set before seeing results):")
    for text, ok in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {text}")
    mb_all, ms_all = metrics(blend), metrics(spy)
    print(f"  Worst drop vs SPY: {mb_all['Max DD %']:.1f}% vs {ms_all['Max DD %']:.1f}% (not part of the rules)")
    print("\nOVERALL: " + ("BEATS the S&P 500 on return and Sharpe in both eras."
                           if all(ok for _, ok in checks) else "Does NOT clear every test."))

    yearly = pd.DataFrame({
        "Core-sat %": (1 + blend).groupby(blend.index.year).prod() - 1,
        "SPY %": (1 + spy).groupby(spy.index.year).prod() - 1,
    }) * 100
    yearly["Diff %"] = yearly["Core-sat %"] - yearly["SPY %"]
    print("\nYear by year:\n")
    print(yearly.round(1).to_string())
    print(f"\nYears beating SPY: {(yearly['Diff %'] > 0).sum()} of {len(yearly)}")

    print("\nStress periods:")
    for start, end, label in (("2007-10-09", "2009-03-09", "2008 financial crisis"),
                              ("2020-02-19", "2020-03-23", "COVID crash"),
                              ("2022-01-03", "2022-10-12", "2022 bear market")):
        print(f"  {label:<24} core-satellite {window_return(blend, start, end):7.1f}%   "
              f"SPY {window_return(spy, start, end):7.1f}%")

    print("\nRobustness check (NOT used to choose anything; the headline design above was fixed first):")
    print("Does the idea hold up if the satellite size or number of holdings changes?\n")
    rows = []
    for top_n in (3, 5):
        sat_n = run_satellite(close, top_n)
        spy_n = spy_all.loc[sat_n.index]
        for weight in (0.15, 0.30, 0.50):
            mix = (1 - weight) * spy_n + weight * sat_n
            row = {"holdings": top_n, "satellite %": int(weight * 100)}
            for label, mask in ((f"CAGR diff start-{SPLIT_YEAR - 1}", mix.index.year < SPLIT_YEAR),
                                (f"CAGR diff {SPLIT_YEAR}+", mix.index.year >= SPLIT_YEAR)):
                row[label] = metrics(mix[mask])["CAGR %"] - metrics(spy_n[mask])["CAGR %"]
            row["Sharpe"] = metrics(mix)["Sharpe"]
            row["SPY Sharpe"] = metrics(spy_n)["Sharpe"]
            rows.append(row)
    print(pd.DataFrame(rows).round(2).to_string(index=False))

    pd.DataFrame({"core_satellite": (1 + blend).cumprod(), "spy": (1 + spy).cumprod()}).to_csv(
        "core_satellite_equity.csv")
    print("\nSaved core_satellite_equity.csv")
    print("\nCAVEATS: one historical path, not a forecast. ETF history before 2007 uses a Treasury fund "
          "as cash. Costs are a flat 5 bps per unit traded. Returns are before taxes. 2016-2026 was seen "
          "before this design was chosen.")


def main() -> None:
    print(VERSION)
    print("Downloading price history from Yahoo Finance...")
    raw = download_prices()
    print(f"Got {len(raw)} trading days: {raw.index[0].date()} to {raw.index[-1].date()}\n")
    report(build_close(raw))


if __name__ == "__main__":
    main()
# END OF FILE
