"""Market value and cash runway of each company just before its FDA decision.

    python -m src.fundamentals     # needs data/raw/sec/facts/ (run src.sec_data first)

Everything comes from the numbers companies tag in their SEC filings (XBRL), using only
filings made public before the decision date:

  market_cap     shares outstanding (latest cover-page count) x share price the day
                 before the decision. Share counts are put on the same split basis as
                 Yahoo's split-adjusted prices using the split history.
  cash           cash, cash equivalents and short-term investments, latest balance sheet
  annual_burn    cash used in operations in the latest full fiscal year (positive = burning)
  runway_years   cash / annual_burn, capped at 5; a company that is not burning cash gets 5

Analysis plan, fixed before these numbers were downloaded: the cross-section uses
log10(market_cap) in place of the dollar-volume proxy, plus runway_years.

Output: data/fundamentals.csv, one row per event.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SEC = ROOT / "data" / "raw" / "sec"
RUNWAY_CAP = 5.0
STALE_DAYS = 550  # ignore numbers older than about 18 months

SHARES = ["EntityCommonStockSharesOutstanding", "CommonStockSharesOutstanding"]
CASH_TOTAL = "CashCashEquivalentsAndShortTermInvestments"
CASH = "CashAndCashEquivalentsAtCarryingValue"
INVESTMENTS = ["ShortTermInvestments", "MarketableSecuritiesCurrent",
               "AvailableForSaleSecuritiesDebtSecuritiesCurrent", "AvailableForSaleSecuritiesCurrent"]
OPERATING_CF = "NetCashProvidedByUsedInOperatingActivities"


def _frame(facts: dict, name: str) -> pd.DataFrame:
    df = pd.DataFrame(facts.get(name) or [])
    if df.empty:
        return df
    for c in ("start", "end", "filed"):
        df[c] = pd.to_datetime(df[c], errors="coerce") if c in df else pd.NaT
    return df.dropna(subset=["end", "filed", "val"])


def latest_instant(facts: dict, names, before: pd.Timestamp):
    """Most recent point-in-time value (e.g. shares, cash) filed before `before`: (value, as-of date)."""
    for name in [names] if isinstance(names, str) else names:
        df = _frame(facts, name)
        if df.empty:
            continue
        df = df[(df.filed < before) & (df.end > before - pd.Timedelta(days=STALE_DAYS))]
        if len(df):
            row = df.sort_values(["end", "filed"]).iloc[-1]
            return float(row.val), row.end
    return np.nan, pd.NaT


def latest_annual(facts: dict, name: str, before: pd.Timestamp) -> float:
    """Most recent full-year flow (a period of about 12 months) filed before `before`."""
    df = _frame(facts, name)
    if df.empty or df.start.isna().all():
        return np.nan
    days = (df.end - df.start).dt.days
    df = df[(df.filed < before) & days.between(350, 380) & (df.end > before - pd.Timedelta(days=STALE_DAYS + 200))]
    return float(df.sort_values(["end", "filed"]).iloc[-1].val) if len(df) else np.nan


def split_factor(splits: pd.Series | None, after: pd.Timestamp) -> float:
    """Product of split ratios dated after `after` (2.0 for a 2-for-1, 0.1 for a 1-for-10 reverse).
    Multiplying a share count reported on `after` by this puts it on today's split basis."""
    if splits is None or len(splits) == 0:
        return 1.0
    return float(splits[splits.index > after].prod())


def event_fundamentals(facts: dict, event_date: pd.Timestamp, price_before: float,
                       splits: pd.Series | None) -> dict:
    shares, asof = latest_instant(facts, SHARES, event_date)
    market_cap = shares * split_factor(splits, asof) * price_before if pd.notna(shares) else np.nan
    cash, _ = latest_instant(facts, CASH_TOTAL, event_date)
    if pd.isna(cash):
        cash, cash_date = latest_instant(facts, CASH, event_date)
        if pd.notna(cash):
            inv = [latest_instant(facts, n, event_date) for n in INVESTMENTS]
            cash += max([v for v, d in inv if pd.notna(v) and d == cash_date], default=0.0)
    burn = -latest_annual(facts, OPERATING_CF, event_date)
    if pd.isna(cash) or pd.isna(burn):
        runway = np.nan
    else:
        runway = RUNWAY_CAP if burn <= 0 else min(cash / burn, RUNWAY_CAP)
    return {"shares_outstanding": shares, "shares_as_of": asof, "market_cap": market_cap,
            "cash": cash, "annual_burn": burn, "runway_years": runway}


def ads_tickers() -> set[str]:
    """Tickers that trade as American Depositary Shares. One ADS stands for several ordinary
    shares (the ratio differs by company), so share count x ADS price is not the market value;
    market_cap is left blank for these."""
    out = set()
    for name, col in (("nasdaqlisted.txt", "Symbol"), ("otherlisted.txt", "ACT Symbol")):
        path = ROOT / "data" / "raw" / name
        if path.exists():
            d = pd.read_csv(path, sep="|").dropna(subset=["Security Name"])
            out |= set(d.loc[d["Security Name"].str.contains("Depositary|ADS", regex=True), col])
    return out


def fetch_splits(tickers: list[str]) -> pd.DataFrame:
    """Split history from Yahoo, cached in data/splits.csv."""
    cache = ROOT / "data" / "splits.csv"
    known = pd.read_csv(cache, parse_dates=["date"]) if cache.exists() else pd.DataFrame(columns=["ticker", "date", "ratio"])
    done_file = ROOT / "data" / "raw" / "splits_checked.txt"
    done = set(done_file.read_text().split()) if done_file.exists() else set()
    todo = [t for t in tickers if t not in done]
    if todo:
        import yfinance as yf
        new = []
        for t in todo:
            try:
                s = yf.Ticker(t).splits
            except Exception:
                continue
            new += [{"ticker": t, "date": pd.Timestamp(d).tz_localize(None).normalize(), "ratio": float(r)}
                    for d, r in s.items()]
            done.add(t)
        known = pd.concat([known, pd.DataFrame(new)], ignore_index=True) if new else known
        known.to_csv(cache, index=False)
        done_file.parent.mkdir(parents=True, exist_ok=True)
        done_file.write_text("\n".join(sorted(done)))
    return known


def crsp_prices() -> dict[str, pd.Series]:
    """Unadjusted CRSP closing prices for the security matched to each ticker (output/crsp_matches.csv)."""
    path, matches = ROOT / "data" / "crsp_daily.csv", ROOT / "output" / "crsp_matches.csv"
    if not (path.exists() and matches.exists()):
        return {}
    chosen = pd.read_csv(matches).query("used").drop_duplicates("ticker").set_index("permno")["ticker"]
    d = pd.read_csv(path, usecols=["PERMNO", "DlyCalDt", "DlyPrc"], parse_dates=["DlyCalDt"])
    d = d[d.PERMNO.isin(chosen.index)]
    return {chosen[p]: g.set_index("DlyCalDt")["DlyPrc"].abs().sort_index() for p, g in d.groupby("PERMNO")}


def build() -> pd.DataFrame:
    events = pd.read_csv(ROOT / "data" / "events.csv", parse_dates=["event_date"])
    events = events[~events.large_pharma & events.outcome.isin(["approval", "crl"])]
    from src.sec_data import cik_map
    cik_of = cik_map()
    px = pd.read_csv(ROOT / "data" / "prices.csv", index_col=0, parse_dates=True)
    yahoo = {t for t in px.columns if px[t].notna().any()}
    splits = fetch_splits(sorted(set(events.ticker) & set(cik_of) & yahoo))
    crsp_px = crsp_prices()
    ads = ads_tickers()
    rows = []
    for ticker, ev in events.groupby("ticker"):
        path = SEC / "facts" / f"CIK{cik_of.get(ticker, 0):010d}.json"
        facts = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        sp = splits[splits.ticker == ticker].set_index("date")["ratio"]
        prices = px[ticker].dropna() if ticker in px else pd.Series(dtype=float)
        if prices.empty and ticker in crsp_px:
            # CRSP prices are not split-adjusted, and neither are the SEC share counts
            prices, sp = crsp_px[ticker], None
        for _, e in ev.iterrows():
            before = prices.loc[:e.event_date - pd.Timedelta(days=1)]
            price = float(before.iloc[-1]) if len(before) else np.nan
            row = event_fundamentals(facts, e.event_date, price, sp)
            if ticker in ads:
                row["market_cap"] = np.nan
            rows.append({"ticker": ticker, "event_date": e.event_date, "outcome": e.outcome,
                         "is_ads": ticker in ads, **row})
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "data" / "fundamentals.csv", index=False)
    return out


if __name__ == "__main__":
    f = build()
    print(f"{len(f)} events; market cap for {f.market_cap.notna().sum()}, runway for {f.runway_years.notna().sum()}")
    print((f[["market_cap", "cash", "annual_burn"]] / 1e6).describe().round(0).to_string())
    print(f.runway_years.describe().round(2).to_string())
