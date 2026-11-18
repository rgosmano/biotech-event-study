"""Core event-study functions: price loading, market-model abnormal returns, CARs, tests.

Method (MacKinlay 1997, "Event Studies in Economics and Finance"):
  1. For each event, estimate a market model R_i = a + b * R_m + e over an
     estimation window that ends well before the event (default days -250..-30).
  2. Abnormal return AR_t = R_i,t - (a + b * R_m,t) inside the event window.
  3. Cumulative abnormal return CAR = sum of ARs over a window, e.g. [0, +3].
  4. Test whether the average CAR differs from zero across events.

Tests (summarize):
  * cross-sectional t-test on the raw CARs;
  * BMP test (Boehmer, Musumeci & Poulsen 1991): the same t-test on CARs scaled by
    each stock's own normal volatility. It stays valid when the event itself raises
    volatility, and it stops a few very volatile micro-caps from dominating;
  * Wilcoxon signed-rank and sign tests, which do not assume normal returns;
  * a bootstrap confidence interval for the mean.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


# ---------------------------------------------------------------- prices ----
def load_prices(tickers: list[str], start: str, end: str, cache: Path,
                chunk: int = 40, retry_empty: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Daily adjusted close and share volume (columns = tickers).

    Cached to two CSVs next to `cache` (prices and volume) so the download happens
    once. Tickers Yahoo has no data for are cached as empty columns, so they are not
    requested again (retry_empty=True asks once more). Delete the cache files to refresh.
    """
    vol_cache = cache.with_name(cache.stem + "_volume.csv")
    if cache.exists() and vol_cache.exists():
        px = pd.read_csv(cache, index_col=0, parse_dates=True)
        vol = pd.read_csv(vol_cache, index_col=0, parse_dates=True)
        if retry_empty:  # forget tickers that had no data last time, so they are asked for again
            empty = [t for t in px.columns if px[t].notna().sum() == 0]
            px, vol = px.drop(columns=empty), vol.drop(columns=empty, errors="ignore")
        missing = [t for t in tickers if t not in px.columns]
    else:
        px, vol, missing = pd.DataFrame(), pd.DataFrame(), list(tickers)

    if missing:
        import yfinance as yf  # imported here so the rest works without it

        for i in range(0, len(missing), chunk):
            part = missing[i:i + chunk]
            new = yf.download(part, start=start, end=end, auto_adjust=True,
                              progress=False, group_by="column", threads=True)
            close, volume = new["Close"], new["Volume"]
            if isinstance(close, pd.Series):
                close, volume = close.to_frame(part[0]), volume.to_frame(part[0])
            px = pd.concat([px, close.reindex(columns=part)], axis=1).sort_index()
            vol = pd.concat([vol, volume.reindex(columns=part)], axis=1).sort_index()
        # Yahoo sometimes returns nothing for a valid ticker when many are requested
        # at once, so ask again, one at a time, for the ones that came back empty.
        for t in [t for t in missing if px[t].notna().sum() == 0]:
            time.sleep(0.4)
            one = yf.download(t, start=start, end=end, auto_adjust=True, progress=False,
                              multi_level_index=False)
            if len(one):
                px, vol = px.drop(columns=t), vol.drop(columns=t)
                px = pd.concat([px, one["Close"].rename(t)], axis=1).sort_index()
                vol = pd.concat([vol, one["Volume"].rename(t)], axis=1).sort_index()
        cache.parent.mkdir(parents=True, exist_ok=True)
        px.to_csv(cache)
        vol.to_csv(vol_cache)
    return px.reindex(columns=tickers), vol.reindex(columns=tickers)


def load_crsp(path: Path, tickers: list[str], events: pd.DataFrame | None = None,
              audit: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Daily returns and dollar volume from a CRSP daily stock file saved as CSV.

    Used for stocks Yahoo no longer carries (acquired or delisted). Accepts the column
    names of both CRSP formats: date/ticker/ret/prc/vol (legacy, delisting return in DLRET)
    and DlyCalDt/Ticker/DlyRet/DlyPrc/DlyVol (current CIZ format, where the return on the
    last day already includes the delisting return).

    Tickers get reused: RDUS was Radius Health, then a steel company. When the file has a
    PERMNO column and `events` (columns ticker, event_date) is given, each ticker is tied to
    the PERMNO that traded under it on its event dates, and only that security's history is
    used. A ticker whose events fall on two different securities keeps the one with more
    events; the others get no CRSP data. `audit`, if given, receives one row per event with
    the PERMNO and CRSP security name chosen, so the matches can be checked by eye.
    Returns (returns, dollar_volume), each indexed by date with one column per ticker.
    """
    raw = pd.read_csv(path, low_memory=False)
    raw.columns = [c.lower() for c in raw.columns]
    names = {"date": ("date", "dlycaldt"), "ticker": ("ticker", "tsymbol"), "ret": ("ret", "dlyret"),
             "prc": ("prc", "dlyprc"), "vol": ("vol", "dlyvol"), "dlret": ("dlret",),
             "permno": ("permno",), "name": ("securitynm", "comnam", "issuernm")}
    col = {k: next((c for c in v if c in raw.columns), None) for k, v in names.items()}
    missing = [k for k in ("date", "ticker", "ret") if col[k] is None]
    if missing:
        raise ValueError(f"{path} has no column for: {missing}. Found: {list(raw.columns)}")
    d = pd.DataFrame({"date": pd.to_datetime(raw[col["date"]]),
                      "ticker": raw[col["ticker"]].astype(str).str.upper().str.strip(),
                      "ret": pd.to_numeric(raw[col["ret"]], errors="coerce")})  # CRSP codes like 'C' -> NaN
    d["permno"] = raw[col["permno"]] if col["permno"] else d["ticker"]
    d["name"] = raw[col["name"]].astype(str) if col["name"] else ""
    if col["dlret"]:  # legacy format keeps the delisting return in its own column
        dl = pd.to_numeric(raw[col["dlret"]], errors="coerce")
        d["ret"] = np.where(dl.notna(), (1 + d["ret"].fillna(0)) * (1 + dl) - 1, d["ret"])
    if col["prc"] and col["vol"]:  # CRSP stores a bid/ask midpoint as a negative price
        d["dv"] = (pd.to_numeric(raw[col["prc"]], errors="coerce").abs()
                   * pd.to_numeric(raw[col["vol"]], errors="coerce"))
    else:
        d["dv"] = np.nan
    every = d  # all rows, before matching on ticker (a security may change ticker over time)
    d = d[d.ticker.isin(tickers)]

    choice = {}  # ticker -> permno
    if col["permno"] and events is not None:
        span = d.groupby(["ticker", "permno"]).agg(first=("date", "min"), last=("date", "max"),
                                                    name=("name", "first")).reset_index()
        rows = []
        for _, e in events[events.ticker.isin(tickers)].iterrows():
            day = pd.Timestamp(e.event_date)
            hit = span[(span.ticker == e.ticker) & (span["first"] <= day) & (span["last"] >= day)]
            rows.append({"ticker": e.ticker, "event_date": day.date(),
                         "permno": hit.permno.iloc[0] if len(hit) else None,
                         "crsp_name": hit.name.iloc[0] if len(hit) else "",
                         "crsp_first_day": hit["first"].iloc[0].date() if len(hit) else None})
        matches = pd.DataFrame(rows)
        for t, g in matches.dropna(subset=["permno"]).groupby("ticker"):
            choice[t] = g.permno.value_counts().index[0]
        if len(matches):
            matches["used"] = [choice.get(t) == p for t, p in zip(matches.ticker, matches.permno)]
            if audit is not None:
                matches.to_csv(audit, index=False)
        # the chosen security's whole history, also on days it traded under another ticker
        label = {p: t for t, p in choice.items()}
        d = every[every.permno.isin(label)].assign(ticker=lambda x: x.permno.map(label))
    d = d.drop_duplicates(["date", "ticker"])
    return (d.pivot(index="date", columns="ticker", values="ret"),
            d.pivot(index="date", columns="ticker", values="dv"))


def to_returns(px: pd.DataFrame) -> pd.DataFrame:
    """Simple daily returns. Log returns would also be fine."""
    return px.pct_change(fill_method=None)


# ------------------------------------------------------------ one event ----
@dataclass
class EventResult:
    ar: pd.Series          # abnormal returns indexed by relative day
    alpha: float
    beta: float
    sigma: float           # std. dev. of estimation-window residuals
    n_est: int             # trading days used to estimate the model
    day0: pd.Timestamp     # actual trading day used as day 0
    est_slice: tuple[int, int]  # row positions of the estimation window
    est_resid: pd.Series | None = None  # estimation-window residuals, indexed by date


def run_event(stock: pd.Series, market: pd.Series, event_date,
              est_window=(-250, -30), evt_window=(-10, 20),
              min_est_days=120, model: str = "market") -> EventResult | None:
    """Abnormal returns for one stock around one date.

    model="market":   R_i = alpha + beta * R_m, fitted on the estimation window.
    model="adjusted": alpha = 0, beta = 1 (stock return minus benchmark return).
    Returns None if there isn't enough data (e.g., recent IPO or delisted).
    """
    df = pd.concat({"r": stock, "m": market}, axis=1).dropna(subset=["m"])
    idx = df.index
    # Day 0 = first trading day on or after the announcement date.
    pos0 = idx.searchsorted(pd.Timestamp(event_date))
    if pos0 >= len(idx):
        return None

    lo, hi = max(pos0 + est_window[0], 0), pos0 + est_window[1]
    if hi < 0:
        return None
    est = df.iloc[lo:hi + 1].dropna()
    if len(est) < min_est_days:
        return None

    if model == "adjusted":
        alpha, beta = 0.0, 1.0
    else:
        beta, alpha = np.polyfit(est["m"], est["r"], 1)
    resid = est["r"] - (alpha + beta * est["m"])
    sigma = resid.std(ddof=2)
    if not np.isfinite(sigma) or sigma == 0:
        return None

    a, b = max(pos0 + evt_window[0], 0), min(pos0 + evt_window[1], len(idx) - 1)
    win = df.iloc[a:b + 1]
    ar = win["r"] - (alpha + beta * win["m"])
    ar.index = np.arange(a - pos0, a - pos0 + len(win))
    return EventResult(ar, alpha, beta, sigma, len(est), idx[pos0], (lo, hi), resid)


# --------------------------------------------------------- aggregation ----
def car(ar: pd.Series, window: tuple[int, int]) -> float:
    """Cumulative abnormal return over [first day, last day]; NaN if any day is missing."""
    s = ar.loc[window[0]:window[1]]
    if s.isna().any() or len(s) < window[1] - window[0] + 1:
        return np.nan
    return s.sum()


def scar(car_value: float, sigma: float, window: tuple[int, int]) -> float:
    """Standardised CAR: the CAR in units of the stock's own normal volatility."""
    return car_value / (sigma * np.sqrt(window[1] - window[0] + 1))


def summarize(cars: pd.Series, scars: pd.Series | None = None,
              n_boot: int = 5000, seed: int = 0) -> dict:
    """Tests that the mean CAR is zero across events."""
    c = pd.Series(cars).dropna()
    n = len(c)
    out = {"n": n, "mean_car": c.mean() if n else np.nan,
           "median_car": c.median() if n else np.nan,
           "pct_negative": (c < 0).mean() if n else np.nan}
    if n < 5:
        return out
    t, p = stats.ttest_1samp(c, 0.0)
    out.update(t_stat=t, p_ttest=p)
    if scars is not None:
        s = pd.Series(scars).dropna()
        z = s.mean() / (s.std(ddof=1) / np.sqrt(len(s)))
        out.update(bmp_z=z, p_bmp=2 * stats.t.sf(abs(z), len(s) - 1))
    out["p_wilcoxon"] = stats.wilcoxon(c).pvalue
    out["p_sign"] = stats.binomtest(int((c < 0).sum()), n, 0.5).pvalue
    if n_boot:
        rng = np.random.default_rng(seed)
        boot = rng.choice(c.to_numpy(), size=(n_boot, n), replace=True).mean(axis=1)
        out["ci95_low"], out["ci95_high"] = np.percentile(boot, [2.5, 97.5])
    return out


def overlap_correlation(events: list[dict], window: tuple[int, int], calendar: pd.DatetimeIndex,
                        min_common_days: int = 60) -> tuple[float, int]:
    """Average cross-correlation between events, for the Kolari-Pynnonen adjustment.

    Each element of `events` has keys day0 (Timestamp), resid (estimation residuals indexed by
    date) and sigma. Two events can only be correlated through the days their event windows
    share, so for each pair whose windows overlap in calendar time we take the correlation of
    their estimation-window residuals (over at least `min_common_days` common dates) times the
    share of the window that overlaps; pairs whose windows do not overlap contribute zero.
    Returns (average correlation over all pairs, number of overlapping pairs).
    """
    n = len(events)
    if n < 2:
        return 0.0, 0
    length = window[1] - window[0] + 1
    pos = np.array([calendar.searchsorted(e["day0"]) for e in events])
    order = np.argsort(pos)
    total, overlapping = 0.0, 0
    for a_i, i in enumerate(order):
        for j in order[a_i + 1:]:
            shared = length - abs(pos[j] - pos[i])
            if shared <= 0:
                break
            ri, rj = events[i]["resid"], events[j]["resid"]
            common = ri.index.intersection(rj.index)
            if len(common) < min_common_days:
                continue
            rho = np.corrcoef(ri.loc[common], rj.loc[common])[0, 1]
            if np.isfinite(rho):
                total += rho * shared / length
                overlapping += 1
    return total / (n * (n - 1) / 2), overlapping


def kolari_pynnonen(z: float, n: int, rbar: float) -> tuple[float, float]:
    """Kolari and Pynnonen (2010) adjustment of the BMP z for cross-correlated abnormal returns.
    Returns (adjusted z, two-sided p)."""
    if not np.isfinite(z) or n < 2:
        return np.nan, np.nan
    adj = z * np.sqrt((1 - rbar) / (1 + (n - 1) * rbar))
    return adj, 2 * stats.t.sf(abs(adj), n - 1)


def ols_cluster(y: pd.Series, X: pd.DataFrame, groups: pd.Series) -> pd.DataFrame:
    """OLS with standard errors clustered by `groups` (here: by company, because one
    company can have several FDA decisions and their surprises are not independent)."""
    d = pd.concat([y.rename("y"), X, groups.rename("g")], axis=1).dropna()
    yv = d["y"].to_numpy(float)
    Xv = np.column_stack([np.ones(len(d)), d[X.columns].to_numpy(float)])
    names = ["const", *X.columns]
    xtx_inv = np.linalg.inv(Xv.T @ Xv)
    beta = xtx_inv @ Xv.T @ yv
    u = yv - Xv @ beta
    n, k = Xv.shape
    codes = pd.factorize(d["g"])[0]
    g = codes.max() + 1
    meat = np.zeros((k, k))
    for j in range(g):
        s = Xv[codes == j].T @ u[codes == j]
        meat += np.outer(s, s)
    cov = xtx_inv @ meat @ xtx_inv * (g / (g - 1)) * ((n - 1) / (n - k))
    se = np.sqrt(np.diag(cov))
    tvals = beta / se
    out = pd.DataFrame({"coef": beta, "se": se, "t": tvals,
                        "p": 2 * stats.t.sf(np.abs(tvals), g - 1)}, index=names)
    out.attrs.update(n=n, clusters=int(g), r2=1 - (u @ u) / ((yv - yv.mean()) @ (yv - yv.mean())))
    return out
