"""Run the biotech FDA-decision event study end to end.

    python -m src.build_events    # (once) build data/events.csv from FDA data
    python run.py                 # XBI as the benchmark
    python run.py --market SPY    # use a broad market index instead

Outputs go to output/:
    results_by_event.csv   one row per event: CARs, beta, volatility, size proxy
    summary.csv            mean CAR and tests, by group and window
    robustness.csv         the headline number under alternative choices
    regression.csv         what explains the size of the reaction
    results.md             all of the above as readable tables
    fig_*.png              charts
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from src.event_study import (load_prices, load_crsp, run_event, to_returns, car, scar,
                             summarize, ols_cluster, overlap_correlation, kolari_pynnonen)

ROOT = Path(__file__).parent
WINDOWS = {"CAR[0,+3]": (0, 3), "CAR[0,+1]": (0, 1), "CAR[-1,+1]": (-1, 1),
           "CAR[-10,-1]": (-10, -1), "CAR[+4,+20]": (4, 20)}
# The FDA's letter date can be 1-2 trading days before the company tells the market
# (see output/manual_date_check.csv), so the headline window runs to day +3.
PRIMARY = "CAR[0,+3]"
PRIMARY_DAYS = WINDOWS[PRIMARY]
COLORS = {"approval": "#2a78d6", "crl": "#e34948"}
LABELS = {"approval": "Approval", "crl": "Complete Response Letter"}
INK, MUTED, GRID = "#1f1f1e", "#6b6b68", "#e4e4e1"


# ------------------------------------------------------------- compute ----
def compute(events, rets, mkt, dollar_vol, model="market", shift=0, aux=None):
    """One row per event. shift=-60 moves every event 60 trading days earlier (placebo)."""
    rows, paths = [], {}
    cal = mkt.dropna().index
    for i, e in events.iterrows():
        if e.ticker not in rets or rets[e.ticker].dropna().empty:
            rows.append({**e.to_dict(), "status": "no price data"})
            continue
        date = e.event_date
        if shift:
            pos = cal.searchsorted(date) + shift
            if pos < 0:
                continue
            date = cal[pos]
        res = run_event(rets[e.ticker], mkt, date, model=model)
        if res is None:
            rows.append({**e.to_dict(), "status": "not enough history"})
            continue
        row = {**e.to_dict(), "status": "ok", "day0": res.day0.date(), "beta": res.beta,
               "sigma": res.sigma, "AR_day0": res.ar.get(0)}
        for name, w in WINDOWS.items():
            row[name] = car(res.ar, w)
            row["S" + name] = scar(row[name], res.sigma, w)
        # Buy-and-hold abnormal return over the headline window: compounded stock return minus
        # compounded predicted return. Unlike a sum of daily ARs it cannot fall below -100%.
        p0 = cal.get_loc(res.day0)
        days = cal[p0:p0 + PRIMARY_DAYS[1] + 1]
        r, m = rets[e.ticker].reindex(days), mkt.reindex(days)
        bhar = ((1 + r).prod() - (1 + res.alpha + res.beta * m).prod()
                if len(days) == PRIMARY_DAYS[1] + 1 and r.notna().all() else np.nan)
        row["BHAR[0,+3]"], row["SBHAR[0,+3]"] = bhar, scar(bhar, res.sigma, PRIMARY_DAYS)
        dv = dollar_vol[e.ticker].loc[:res.day0].iloc[-251:-30]
        row["log_dollar_volume"] = np.log10(dv.mean()) if dv.notna().sum() > 60 and dv.mean() > 0 else np.nan
        rows.append(row)
        paths[i] = res.ar
        if aux is not None:  # kept for the clustering-adjusted tests
            aux[i] = {"day0": res.day0, "resid": res.est_resid, "sigma": res.sigma}
    return pd.DataFrame(rows), paths


def groups(df):
    """The four groups reported everywhere: outcome x (small/mid-cap vs large pharma)."""
    ok = df[(df.status == "ok") & df.outcome.isin(["approval", "crl"])]
    for size, flag in (("small/mid-cap", False), ("large pharma", True)):
        for outcome in ("approval", "crl"):
            yield size, outcome, ok[(ok.large_pharma == flag) & (ok.outcome == outcome)]


def summary_table(df):
    rows = []
    for size, outcome, g in groups(df):
        for name in WINDOWS:
            rows.append({"sample": size, "outcome": outcome, "window": name,
                         **summarize(g[name], g["S" + name])})
    return pd.DataFrame(rows)


def headline(df, col=PRIMARY):
    """Small/mid-cap mean CAR in the primary window, for each outcome."""
    out = {}
    for size, outcome, g in groups(df):
        if size == "small/mid-cap":
            s = summarize(g[col], g["S" + col])
            out[outcome] = (s["n"], s.get("mean_car"), s.get("t_stat"), s.get("bmp_z"),
                            s.get("median_car"))
    return out


# ---------------------------------------------------------------- main ----
def load_panel(events, retry_missing=False):
    """Daily returns and dollar volume for every event ticker plus XBI and SPY: Yahoo Finance,
    with CRSP filling the stocks Yahoo no longer carries (matched by PERMNO)."""
    tickers = sorted(set(events.ticker) | {"XBI", "SPY"})
    start = (events.event_date.min() - pd.Timedelta(days=420)).strftime("%Y-%m-%d")
    end = (pd.Timestamp.today() + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    print(f"Loading prices for {len(tickers)} tickers ({start} to {end}) ...")
    px, vol = load_prices(tickers, start, end, ROOT / "data" / "prices.csv", retry_empty=retry_missing)
    rets, dollar_vol = to_returns(px), px * vol

    # Stocks Yahoo no longer carries: take them from a CRSP extract if one has been saved.
    no_data = [t for t in tickers if rets[t].notna().sum() == 0]
    (ROOT / "data" / "crsp_ticker_list.txt").write_text("\n".join(no_data) + "\n")
    crsp_file = ROOT / "data" / "crsp_daily.csv"
    if crsp_file.exists():
        c_ret, c_dv = load_crsp(crsp_file, no_data, events, audit=ROOT / "output" / "crsp_matches.csv")
        rets = rets.reindex(rets.index.union(c_ret.index)).sort_index()
        dollar_vol = dollar_vol.reindex(rets.index)
        for t in c_ret.columns:
            rets[t], dollar_vol[t] = c_ret[t], c_dv[t]
        print(f"CRSP: filled {c_ret.shape[1]} of {len(no_data)} tickers Yahoo does not carry")
    return rets, dollar_vol


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--events", default=ROOT / "data" / "events.csv")
    ap.add_argument("--market", default="XBI", help="benchmark ETF (XBI = biotech)")
    ap.add_argument("--retry-missing", action="store_true",
                    help="ask Yahoo again for tickers that returned no data last time")
    args = ap.parse_args()

    events = pd.read_csv(args.events, parse_dates=["event_date"])
    rets, dollar_vol = load_panel(events, retry_missing=args.retry_missing)
    crsp_file = ROOT / "data" / "crsp_daily.csv"

    aux = {}
    res, paths = compute(events, rets, rets[args.market], dollar_vol, aux=aux)
    # Optional columns built from SEC filings (src/announcements.py, src/fundamentals.py).
    for name, dates in (("announcements", ["event_date", "accepted_et", "announce_day"]),
                        ("fundamentals", ["event_date", "shares_as_of"])):
        extra_file = ROOT / "data" / f"{name}.csv"
        if extra_file.exists():
            res = res.merge(pd.read_csv(extra_file, parse_dates=dates),
                            on=["ticker", "event_date", "outcome"], how="left")
    out = ROOT / "output"
    out.mkdir(exist_ok=True)
    res.to_csv(out / "results_by_event.csv", index=False)
    summ = summary_table(res)
    summ.to_csv(out / "summary.csv", index=False)
    ok = res[(res.status == "ok") & res.outcome.isin(["approval", "crl"])]
    sm = ok[~ok.large_pharma].copy()
    if "market_cap" in sm:
        sm["log10_market_cap"] = np.log10(sm.market_cap)

    # ---- sample funnel -----------------------------------------------------------
    funnel = pd.read_csv(out / "sample_funnel.csv")
    funnel = funnel[~funnel.step.str.startswith(("with price", "small/mid", "with a complete"))]
    extra = [("with price history: Yahoo Finance, or CRSP for delisted stocks (120+ days before the event)", ok),
             ("small/mid-cap sponsors (the main sample)", sm),
             (f"with a complete {PRIMARY} window", sm.dropna(subset=[PRIMARY]))]
    funnel = pd.concat([funnel, pd.DataFrame(
        [(s, len(d), (d.outcome == "crl").sum(), (d.outcome == "approval").sum()) for s, d in extra],
        columns=funnel.columns)], ignore_index=True)
    funnel.to_csv(out / "sample_funnel.csv", index=False)

    # ---- robustness: the headline number under different choices --------------------
    rob = []

    def add(label, df, col=PRIMARY):
        for outcome, (n, mean, t, z, med) in headline(df, col).items():
            rob.append({"check": label, "outcome": outcome, "n": n, "mean_car": mean,
                        "median_car": med, "t_stat": t, "bmp_z": z})

    add(f"Baseline: market model vs {args.market}", res)
    other = "SPY" if args.market == "XBI" else "XBI"
    add(f"Market model vs {other}", compute(events, rets, rets[other], dollar_vol)[0])
    add(f"Market-adjusted (stock minus {args.market})",
        compute(events, rets, rets[args.market], dollar_vol, model="adjusted")[0])
    add("Narrow window CAR[0,+1]", res, "CAR[0,+1]")
    add("Buy-and-hold abnormal return BHAR[0,+3]", res, "BHAR[0,+3]")
    w = res.copy()
    for o in ("approval", "crl"):
        m = (w.outcome == o) & ~w.large_pharma & (w.status == "ok")
        lo, hi = w.loc[m, PRIMARY].quantile([0.05, 0.95])
        w.loc[m, PRIMARY] = w.loc[m, PRIMARY].clip(lo, hi)
    add("Winsorised at 5% / 95%", w)
    drop = sm.assign(a=sm[PRIMARY].abs()).sort_values("a", ascending=False).groupby("outcome").head(5).index
    add("Drop the 5 largest moves per outcome", res.drop(index=drop))
    add("Original applications only (no supplements)", res[res.original_application])
    add("One event per company (its first)", res.sort_values("event_date").drop_duplicates(["ticker", "outcome"]))
    add("Events 2012-2019", res[res.event_date.dt.year <= 2019])
    add("Events 2020-2026", res[res.event_date.dt.year >= 2020])
    add("FDA-sourced events only", res[~res.source.str.startswith("manual")])
    if "found" in res:  # guards against Drugs@FDA naming a later owner of the drug
        add("Confirmed by the company's own 8-K or 6-K", res[res.found == True])  # noqa: E712
    if "market_cap" in res:
        add("Market cap under $10B at the event", res[res.market_cap < 10e9])
    placebo = compute(events, rets, rets[args.market], dollar_vol, shift=-60)[0]
    add("PLACEBO: same stocks, 60 trading days earlier", placebo)
    rob = pd.DataFrame(rob)
    rob.to_csv(out / "robustness.csv", index=False)

    # ---- asymmetry: is a rejection bigger than an approval? --------------------------
    a, c = sm[sm.outcome == "approval"][PRIMARY].dropna(), sm[sm.outcome == "crl"][PRIMARY].dropna()
    welch = stats.ttest_ind(c.abs(), a.abs(), equal_var=False)
    mirror = stats.ttest_ind(-c, a, equal_var=False)
    mw = stats.mannwhitneyu(-c, a, alternative="two-sided")
    asym = pd.DataFrame([
        {"test": "mean of -CAR(CRL) vs mean of CAR(approval), Welch t", "crl": (-c).mean(),
         "approval": a.mean(), "stat": mirror.statistic, "p": mirror.pvalue},
        {"test": "same comparison, Mann-Whitney U", "crl": (-c).median(), "approval": a.median(),
         "stat": mw.statistic, "p": mw.pvalue},
        {"test": "mean |CAR|, Welch t", "crl": c.abs().mean(), "approval": a.abs().mean(),
         "stat": welch.statistic, "p": welch.pvalue}])
    asym.to_csv(out / "asymmetry.csv", index=False)

    # ---- cross-section: what explains the size of the reaction? ----------------------
    regs = []
    for outcome in ("approval", "crl"):
        g = sm[sm.outcome == outcome].dropna(subset=[PRIMARY, "log_dollar_volume"])
        X = pd.DataFrame({"log10_dollar_volume": g.log_dollar_volume - g.log_dollar_volume.mean(),
                          "has_prior_approval": (g.prior_approvals > 0).astype(float)})
        if outcome == "approval":
            X["priority_review"] = g.priority_review.astype(float)
        r = ols_cluster(g[PRIMARY], X, g.ticker)
        r.insert(0, "term", r.index)
        r.insert(0, "outcome", outcome)
        r["n"], r["companies"], r["r2"] = r.attrs["n"], r.attrs["clusters"], r.attrs["r2"]
        regs.append(r)
    reg = pd.concat(regs, ignore_index=True)
    reg.to_csv(out / "regression.csv", index=False)

    # ---- size terciles (same information as the regression, easier to read) ----------
    terc = []
    for outcome in ("approval", "crl"):
        g = sm[sm.outcome == outcome].dropna(subset=[PRIMARY, "log_dollar_volume"]).copy()
        g["size_tercile"] = pd.qcut(g.log_dollar_volume, 3, labels=["smallest third", "middle third", "largest third"])
        for name, t in g.groupby("size_tercile", observed=True):
            s = summarize(t[PRIMARY], t["S" + PRIMARY])
            terc.append({"outcome": outcome, "size_tercile": name, "n": s["n"],
                         "median_daily_dollar_volume_musd": 10 ** t.log_dollar_volume.median() / 1e6,
                         "mean_car": s["mean_car"], "median_car": s["median_car"], "t_stat": s.get("t_stat")})
    terc = pd.DataFrame(terc)
    terc.to_csv(out / "size_terciles.csv", index=False)

    # ---- timing: on which day does the reaction arrive? -------------------------------
    timing = []
    for outcome in ("approval", "crl"):
        ids = [i for i in sm[sm.outcome == outcome].index if i in paths]
        ar = pd.concat([paths[i] for i in ids], axis=1).loc[-2:6]
        first_days = ar.loc[0:5].dropna(axis=1, how="all")  # a stock delisted on day 0 has none
        big = first_days.abs().idxmax()  # day with the largest move, days 0..5
        for day in ar.index:
            timing.append({"outcome": outcome, "day": int(day), "mean_ar": ar.loc[day].mean(),
                           "median_ar": ar.loc[day].median(),
                           "share_with_biggest_move_this_day": (big == day).mean() if 0 <= day <= 5 else np.nan})
    timing = pd.DataFrame(timing)
    timing.to_csv(out / "timing.csv", index=False)

    # ---- single-product companies: reaction split by "already has an approved drug" ----
    prior = []
    for outcome in ("approval", "crl"):
        g = sm[sm.outcome == outcome]
        for label, t in (("no prior approval", g[g.prior_approvals == 0]),
                         ("has a prior approval", g[g.prior_approvals > 0])):
            s = summarize(t[PRIMARY], t["S" + PRIMARY])
            prior.append({"outcome": outcome, "company": label, "n": s["n"], "mean_car": s["mean_car"],
                          "median_car": s["median_car"], "t_stat": s.get("t_stat"), "bmp_z": s.get("bmp_z")})
    prior = pd.DataFrame(prior)
    prior.to_csv(out / "prior_approval_split.csv", index=False)

    # ---- why the FDA said no: clinical deficiency vs manufacturing only -----------------
    crl = sm[sm.outcome == "crl"]
    reason = []
    for label in ("clinical", "manufacturing only"):
        for who, t in (("all companies", crl[crl.crl_reason == label]),
                       ("no prior approval", crl[(crl.crl_reason == label) & (crl.prior_approvals == 0)]),
                       ("has a prior approval", crl[(crl.crl_reason == label) & (crl.prior_approvals > 0)])):
            s_ = summarize(t[PRIMARY], t["S" + PRIMARY])
            reason.append({"fda_reason": label, "company": who, "n": s_["n"], "mean_car": s_["mean_car"],
                           "median_car": s_["median_car"], "share_negative": s_["pct_negative"],
                           "t_stat": s_.get("t_stat"), "bmp_z": s_.get("bmp_z")})
    reason = pd.DataFrame(reason)
    reason.to_csv(out / "crl_reason_split.csv", index=False)
    cl = crl[crl.crl_reason == "clinical"][PRIMARY].dropna()
    mf = crl[crl.crl_reason == "manufacturing only"][PRIMARY].dropna()
    welch, mwu = stats.ttest_ind(cl, mf, equal_var=False), stats.mannwhitneyu(cl, mf, alternative="two-sided")
    reason_test = pd.DataFrame([
        {"test": "clinical vs manufacturing only, Welch t", "clinical": cl.mean(),
         "manufacturing_only": mf.mean(), "stat": welch.statistic, "p": welch.pvalue},
        {"test": "same comparison, Mann-Whitney U", "clinical": cl.median(),
         "manufacturing_only": mf.median(), "stat": mwu.statistic, "p": mwu.pvalue}])
    reason_test.to_csv(out / "crl_reason_test.csv", index=False)
    g = crl[crl.crl_reason.isin(["clinical", "manufacturing only"])].dropna(subset=[PRIMARY, "log_dollar_volume"])
    reason_reg = ols_cluster(g[PRIMARY], pd.DataFrame({
        "clinical_deficiency": (g.crl_reason == "clinical").astype(float),
        "has_prior_approval": (g.prior_approvals > 0).astype(float),
        "log10_dollar_volume": g.log_dollar_volume - g.log_dollar_volume.mean()}), g.ticker)
    reason_reg.insert(0, "term", reason_reg.index)
    reason_reg["n"], reason_reg["companies"], reason_reg["r2"] = (
        reason_reg.attrs["n"], reason_reg.attrs["clusters"], reason_reg.attrs["r2"])
    reason_reg.to_csv(out / "crl_reason_regression.csv", index=False)

    more = []  # extra report sections: (title, markdown)
    more.append(clustering_section(res, aux, rets[args.market].dropna().index, out))
    if "announce_day" in sm:
        more.append(filing_sections(sm, rets, rets[args.market], out))
    if "market_cap" in sm:
        more.append(fundamentals_sections(sm, out))
    if (out / "crsp_matches.csv").exists() and crsp_file.exists():
        more.append(survivorship_section(sm, out))

    write_markdown(out / "results.md", args.market, funnel, summ, rob, asym, reg, terc, sm, timing, prior,
                   reason, reason_test, reason_reg, more)
    plot_paths(paths, res, out / "fig_car_paths.png", args.market)
    plot_hist(sm, out / "fig_car_distribution.png")
    plot_prior(sm, out / "fig_car_by_prior_approval.png")

    pd.set_option("display.width", 200, "display.float_format", "{:.4f}".format, "display.max_columns", 20)
    print("\n=== Sample funnel ===\n" + funnel.to_string(index=False))
    print("\n=== Mean CAR by group and window ===\n" + summ.to_string(index=False))
    print("\n=== Robustness (" + PRIMARY + ", small/mid-cap) ===\n" + rob.to_string(index=False))
    print("\n=== Asymmetry ===\n" + asym.to_string(index=False))
    print("\n=== Cross-section ===\n" + reg.to_string(index=False))
    print("\n=== Size terciles ===\n" + terc.to_string(index=False))
    print("\n=== Prior approval split ===\n" + prior.to_string(index=False))
    print("\n=== Timing ===\n" + timing.to_string(index=False))
    print("\n=== CRL reason ===\n" + reason.to_string(index=False) + "\n" + reason_test.to_string(index=False)
          + "\n" + reason_reg.to_string(index=False))
    print(f"\nSaved results and charts to {out}")


# ------------------------------------------------ SEC-based extensions ----
def _share(mask):
    return "" if len(mask) == 0 else f"{mask.mean() * 100:.0f}%"


def filing_sections(sm, rets, mkt, out):
    """Re-anchor each event on the day the company's own 8-K / 6-K reached the market."""
    cal = mkt.dropna().index
    rows = {}
    for i, e in sm[sm.found == True].iterrows():  # noqa: E712
        r = run_event(rets[e.ticker], mkt, e.announce_day, evt_window=(-3, 3))
        if r is None:
            continue
        c = car(r.ar, (-1, 1))
        rows[i] = {"CAR_filing[-1,+1]": c, "SCAR_filing[-1,+1]": scar(c, r.sigma, (-1, 1)),
                   "AR_filing_day": r.ar.get(0),
                   "lag_trading_days": cal.searchsorted(e.announce_day) - cal.searchsorted(e.event_date)}
    k = sm.join(pd.DataFrame(rows).T.astype(float))
    k.dropna(subset=["CAR_filing[-1,+1]"])[
        ["ticker", "event_date", "outcome", "accepted_et", "announce_day", "lag_trading_days", "form", "items",
         "AR_filing_day", "CAR_filing[-1,+1]", PRIMARY]].to_csv(out / "filing_anchored_by_event.csv", index=False)

    timing, cars = [], []
    for outcome in ("approval", "crl"):
        g = k[k.outcome == outcome]
        f = g.dropna(subset=["CAR_filing[-1,+1]"])
        minutes = f.accepted_et.dt.hour * 60 + f.accepted_et.dt.minute
        timing.append({"outcome": outcome, "events": len(g),
                       "company_filings_held": int((g.sec_filings_available == True).sum()),  # noqa: E712
                       "filing_found": len(f),
                       "before_open": _share(minutes < 570), "market_hours": _share((minutes >= 570) & (minutes < 960)),
                       "after_close": _share(minutes >= 960),
                       "same_day_as_fda": _share(f.lag_trading_days <= 0), "1_day_later": _share(f.lag_trading_days == 1),
                       "2_days_later": _share(f.lag_trading_days == 2), "3+_days_later": _share(f.lag_trading_days >= 3)})
        s = summarize(f["CAR_filing[-1,+1]"], f["SCAR_filing[-1,+1]"])
        cars.append({"outcome": outcome, "n": s["n"], "mean_ar_filing_day": f.AR_filing_day.mean(),
                     "median_ar_filing_day": f.AR_filing_day.median(),
                     "mean_car_filing[-1,+1]": s["mean_car"], "median_car_filing[-1,+1]": s["median_car"],
                     "t_stat": s.get("t_stat"), "bmp_z": s.get("bmp_z"),
                     f"same_events_{PRIMARY}_from_fda_date": f[PRIMARY].mean()})
    timing, cars = pd.DataFrame(timing), pd.DataFrame(cars)

    crl = k[k.outcome == "crl"]
    groups_ = (("8-K or 6-K about the letter found", crl[crl.found == True]),  # noqa: E712
               ("filings held, none mentions the letter", crl[(crl.found != True) & (crl.sec_filings_available == True)]),  # noqa: E712
               ("no SEC filer found for the company", crl[crl.sec_filings_available != True]))  # noqa: E712
    disc = pd.DataFrame([{"disclosure": label, "n": len(g), "mean_car": g[PRIMARY].mean(), "median_car": g[PRIMARY].median(),
                          "share_negative": _share(g[PRIMARY] < 0), "share_within_5pct": _share(g[PRIMARY].abs() < 0.05)}
                         for label, g in groups_])
    w = stats.ttest_ind(groups_[0][1][PRIMARY].dropna(), groups_[1][1][PRIMARY].dropna(), equal_var=False)
    for name, df in (("filing_timing", timing), ("filing_car", cars), ("crl_disclosure", disc)):
        df.to_csv(out / f"{name}.csv", index=False)
    pcts = ("mean_ar_filing_day", "median_ar_filing_day", "mean_car_filing[-1,+1]", "median_car_filing[-1,+1]",
            f"same_events_{PRIMARY}_from_fda_date")
    body = "\n".join([
        "When the company's own filing reached the market, relative to the FDA's date:\n", md_table(timing),
        "\nAbnormal returns anchored on the filing day (day 0 = first trading day the filing could move the price):\n",
        md_table(cars, pct=pcts, num=("t_stat", "bmp_z")),
        f"\nRejections by whether the company filed an 8-K / 6-K about the letter ({PRIMARY} from the FDA date):\n",
        md_table(disc, pct=("mean_car", "median_car")),
        f"\nFiling found vs filings held but none mentions the letter: Welch t = {w.statistic:.2f}, p {"< 0.001" if w.pvalue < 0.001 else f"= {w.pvalue:.3f}"}."])
    print("\n=== 8-K timing ===\n" + timing.to_string(index=False) + "\n" + cars.to_string(index=False)
          + "\n" + disc.to_string(index=False) + f"\nWelch t={w.statistic:.2f} p={w.pvalue:.4f}")
    return "The company's own SEC filing: timing, filing-anchored returns, and disclosure", body


def clustering_section(res, aux, calendar, out):
    """Tests that allow for decisions falling on nearby dates.

    Kolari-Pynnonen: the BMP z shrunk by the average correlation between events whose windows
    overlap in calendar time. Week-clustered t: the mean CAR with standard errors clustered by
    the calendar week of day 0, so decisions in the same week count as one draw.
    """
    rows = []
    for size, outcome, g in groups(res):
        for name, w in WINDOWS.items():
            d = g.dropna(subset=[name])
            evs = [aux[i] for i in d.index if i in aux]
            rbar, pairs = overlap_correlation(evs, w, calendar)
            s = summarize(d[name], d["S" + name], n_boot=0)
            kz, kp = kolari_pynnonen(s.get("bmp_z", np.nan), len(d), rbar)
            week = pd.to_datetime(d.day0).dt.strftime("%G-%V")
            c = ols_cluster(d[name], pd.DataFrame(index=d.index), week)
            rows.append({"sample": size, "outcome": outcome, "window": name, "n": len(d),
                         "event_weeks": week.nunique(), "overlapping_pairs": pairs, "avg_correlation": rbar,
                         "bmp_z": s.get("bmp_z"), "kp_z": kz, "p_kp": kp,
                         "t_week_clustered": c.loc["const", "t"], "p_week_clustered": c.loc["const", "p"]})
    t = pd.DataFrame(rows)
    t.to_csv(out / "clustering.csv", index=False)
    print("\n=== Clustering-adjusted tests ===\n" + t.to_string(index=False))
    body = md_table(t, num=("avg_correlation", "bmp_z", "kp_z", "t_week_clustered"), p=("p_kp", "p_week_clustered"))
    return "Tests allowing for decisions on nearby dates (Kolari-Pynnonen; week-clustered t)", body


def survivorship_section(sm, out):
    """Compare companies still listed (Yahoo prices) with those later acquired or delisted (CRSP only)."""
    used = pd.read_csv(out / "crsp_matches.csv").query("used")
    crsp = set(zip(used.ticker, pd.to_datetime(used.event_date)))
    is_crsp = [(t, d) in crsp or t in set(used.ticker) for t, d in zip(sm.ticker, sm.event_date)]
    d = sm.assign(price_source=np.where(is_crsp, "CRSP (later acquired or delisted)", "Yahoo (still listed)"))
    rows = []
    for outcome in ("approval", "crl"):
        g = d[d.outcome == outcome]
        a = g[g.price_source.str.startswith("CRSP")][PRIMARY].dropna()
        b = g[g.price_source.str.startswith("Yahoo")][PRIMARY].dropna()
        w = stats.ttest_ind(a, b, equal_var=False)
        for label, x in (("Yahoo (still listed)", b), ("CRSP (later acquired or delisted)", a), ("all", g[PRIMARY].dropna())):
            rows.append({"outcome": outcome, "price_source": label, "n": len(x), "mean_car": x.mean(),
                         "median_car": x.median(), "welch_t_crsp_vs_yahoo": w.statistic,
                         "p_crsp_vs_yahoo": w.pvalue,
                         "mean_drift_+4_+20": g.loc[x.index, "CAR[+4,+20]"].mean(),
                         "t_drift": stats.ttest_1samp(g.loc[x.index, "CAR[+4,+20]"].dropna(), 0).statistic,
                         "p_drift": stats.ttest_1samp(g.loc[x.index, "CAR[+4,+20]"].dropna(), 0).pvalue,
                         "p_drift_wilcoxon": stats.wilcoxon(g.loc[x.index, "CAR[+4,+20]"].dropna()).pvalue})
    t = pd.DataFrame(rows)
    t.to_csv(out / "survivorship.csv", index=False)
    print("\n=== Survivorship ===\n" + t.to_string(index=False))
    body = md_table(t, pct=("mean_car", "median_car", "mean_drift_+4_+20"), num=("welch_t_crsp_vs_yahoo", "t_drift"),
                    p=("p_crsp_vs_yahoo", "p_drift", "p_drift_wilcoxon"))
    return "Survivorship: still-listed companies vs companies later acquired or delisted", body


def fundamentals_sections(sm, out):
    """Market cap and cash runway (from SEC XBRL data) as explanations of the reaction."""
    regs, terc, cover = [], [], []
    for outcome in ("approval", "crl"):
        g = sm[sm.outcome == outcome]
        cover.append({"outcome": outcome, "events": len(g), "with_market_cap": int(g.market_cap.notna().sum()),
                      "with_runway": int(g.runway_years.notna().sum()),
                      "median_market_cap_musd": g.market_cap.median() / 1e6,
                      "median_runway_years": g.runway_years.median()})
        d = g.dropna(subset=[PRIMARY, "log10_market_cap", "runway_years"])
        X = pd.DataFrame({"has_prior_approval": (d.prior_approvals > 0).astype(float),
                          "log10_market_cap": d.log10_market_cap - d.log10_market_cap.mean(),
                          "runway_years": d.runway_years - d.runway_years.mean()})
        if outcome == "crl":
            d = d[d.crl_reason.isin(["clinical", "manufacturing only"])]
            X = X.loc[d.index]
            X.insert(0, "clinical_deficiency", (d.crl_reason == "clinical").astype(float))
        else:
            X["priority_review"] = d.priority_review.astype(float)
        r = ols_cluster(d[PRIMARY], X, d.ticker)
        r.insert(0, "term", r.index)
        r.insert(0, "outcome", outcome)
        r["n"], r["companies"], r["r2"] = r.attrs["n"], r.attrs["clusters"], r.attrs["r2"]
        regs.append(r)
        t = g.dropna(subset=[PRIMARY, "market_cap"]).copy()
        t["size"] = pd.qcut(t.market_cap, 3, labels=["smallest third", "middle third", "largest third"])
        for name, x in t.groupby("size", observed=True):
            s = summarize(x[PRIMARY], x["S" + PRIMARY])
            terc.append({"outcome": outcome, "market_cap_tercile": name, "n": s["n"],
                         "median_market_cap_musd": x.market_cap.median() / 1e6, "mean_car": s["mean_car"],
                         "median_car": s["median_car"], "t_stat": s.get("t_stat")})
    cover, regs, terc = pd.DataFrame(cover), pd.concat(regs, ignore_index=True), pd.DataFrame(terc)
    for name, df in (("fundamentals_coverage", cover), ("fundamentals_regression", regs), ("market_cap_terciles", terc)):
        df.to_csv(out / f"{name}.csv", index=False)
    body = "\n".join([
        "Coverage (US filers with XBRL data; ADS tickers have no market cap):\n",
        md_table(cover, num=("median_market_cap_musd", "median_runway_years")),
        f"\nOLS of {PRIMARY}, errors clustered by company (market cap and runway are centred):\n",
        md_table(regs, num=("coef", "se", "t", "r2"), p=("p",)),
        "\nReaction by market cap the day before the decision:\n",
        md_table(terc, pct=("mean_car", "median_car"), num=("t_stat", "median_market_cap_musd"))])
    print("\n=== Fundamentals ===\n" + cover.to_string(index=False) + "\n" + regs.to_string(index=False)
          + "\n" + terc.to_string(index=False))
    return "Market cap and cash runway before the decision", body


# ------------------------------------------------------------- reporting ----
def md_table(df, pct=(), num=(), p=()):
    d = df.copy()
    for c in d.columns:
        if c in pct:
            d[c] = d[c].map(lambda v: "" if pd.isna(v) else f"{v * 100:+.1f}%")
        elif c in p:
            d[c] = d[c].map(lambda v: "" if pd.isna(v) else ("<0.001" if v < 0.001 else f"{v:.3f}"))
        elif c in num:
            d[c] = d[c].map(lambda v: "" if pd.isna(v) else f"{v:.2f}")
    head = "| " + " | ".join(d.columns) + " |\n|" + "---|" * len(d.columns)
    return head + "\n" + "\n".join("| " + " | ".join(str(v) for v in r) + " |" for r in d.to_numpy())


def write_markdown(path, market, funnel, summ, rob, asym, reg, terc, sm, timing, prior,
                   reason, reason_test, reason_reg, more=()):
    s = summ.drop(columns=["p_ttest", "p_sign"]).rename(columns={"pct_negative": "share_negative"})
    s["share_negative"] = s["share_negative"].map(lambda v: f"{v * 100:.0f}%")
    extremes = sm.dropna(subset=[PRIMARY]).sort_values(PRIMARY)
    cols = ["ticker", "drug", "day0", "outcome", PRIMARY, "source"]
    parts = [
        "# Results tables\n",
        f"Generated by `python run.py --market {market}`. Do not edit by hand: re-run instead.\n",
        f"Benchmark: {market}. Headline window: {PRIMARY} (trading days after the FDA decision date).\n",
        "## 1. Sample funnel\n", md_table(funnel),
        "\n## 2. Mean cumulative abnormal return, by group and window\n",
        md_table(s, pct=("mean_car", "median_car", "ci95_low", "ci95_high"),
                 num=("t_stat", "bmp_z"), p=("p_bmp", "p_wilcoxon")),
        f"\n## 3. Robustness of the headline number ({PRIMARY}, small/mid-cap sponsors)\n",
        md_table(rob, pct=("mean_car", "median_car"), num=("t_stat", "bmp_z")),
        "\n## 4. Is a rejection a bigger move than an approval?\n",
        md_table(asym, pct=("crl", "approval"), num=("stat",), p=("p",)),
        f"\n## 5. What explains the size of the reaction? (OLS of {PRIMARY}, errors clustered by company)\n",
        md_table(reg, num=("coef", "se", "t", "r2"), p=("p",)),
        "\n## 6. Reaction by company size (average daily dollar volume before the event)\n",
        md_table(terc, pct=("mean_car", "median_car"), num=("t_stat", "median_daily_dollar_volume_musd")),
        "\n## 7. Reaction by whether the company already had an approved novel drug\n",
        md_table(prior, pct=("mean_car", "median_car"), num=("t_stat", "bmp_z")),
        "\n## 8. Abnormal return by day (small/mid-cap): when does the reaction arrive?\n",
        md_table(timing.assign(share_with_biggest_move_this_day=timing.share_with_biggest_move_this_day.map(
            lambda v: "" if pd.isna(v) else f"{v * 100:.0f}%")), pct=("mean_ar", "median_ar")),
        "\n## 9. Rejections by the reason the FDA gave (read from the letter text)\n",
        md_table(reason.assign(share_negative=reason.share_negative.map(
            lambda v: "" if pd.isna(v) else f"{v * 100:.0f}%")), pct=("mean_car", "median_car"), num=("t_stat", "bmp_z")),
        "",
        md_table(reason_test, pct=("clinical", "manufacturing_only"), num=("stat",), p=("p",)),
        f"\nOLS of {PRIMARY} for rejections, errors clustered by company:\n",
        md_table(reason_reg, num=("coef", "se", "t", "r2"), p=("p",)),
    ]
    for n, (title, body) in enumerate(more, 10):
        parts += [f"\n## {n}. {title}\n", body]
    parts += [f"\n## {10 + len(more)}. The ten largest moves in each direction (small/mid-cap)\n",
              md_table(pd.concat([extremes.head(10), extremes.tail(10)])[cols], pct=(PRIMARY,))]
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)
    ax.tick_params(colors=MUTED, length=0)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def plot_paths(paths, res, fname, market):
    """Mean cumulative abnormal return from day -10 to +20, with a 95% band."""
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    keep = res[(res.status == "ok") & ~res.large_pharma]
    for outcome in ("approval", "crl"):
        ids = [i for i in keep[keep.outcome == outcome].index if i in paths]
        df = pd.concat([paths[i] for i in ids], axis=1).loc[-10:20].dropna(axis=1)
        cum = df.cumsum()
        cum = cum.sub(cum.loc[-1])  # CAR = 0 at the close before the decision date
        mean, se = cum.mean(axis=1) * 100, cum.std(axis=1) / np.sqrt(cum.shape[1]) * 100
        ax.fill_between(cum.index, mean - 1.96 * se, mean + 1.96 * se, color=COLORS[outcome], alpha=0.15, lw=0)
        ax.plot(cum.index, mean, lw=2, color=COLORS[outcome], label=f"{LABELS[outcome]} (n={cum.shape[1]})")
        ax.annotate(f"{LABELS[outcome]}\n{mean.iloc[-1]:+.1f}%", (20, mean.iloc[-1]), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=9, color=INK)
    ax.axvline(0, color=MUTED, lw=0.8, ls="--")
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_xlim(-10, 20)
    ax.set_xlabel("Trading days relative to the FDA decision date", color=MUTED)
    ax.set_ylabel("Mean cumulative abnormal return (%)", color=MUTED)
    ax.set_title(f"Small and mid-cap drug makers: stock reaction to FDA decisions\n"
                 f"(market model vs. {market}; shaded = 95% confidence band)",
                 loc="left", fontsize=11, color=INK)
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.0, -0.16), ncol=2, labelcolor=INK)
    _style(ax)
    fig.subplots_adjust(right=0.8)
    fig.savefig(fname, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_hist(sm, fname):
    """Distribution of the headline CAR, one panel per outcome on a shared x-axis."""
    fig, axes = plt.subplots(2, 1, figsize=(8.5, 5.4), sharex=True)
    bins = np.arange(-1.0, 1.0001, 0.05) * 100
    for ax, outcome in zip(axes, ("approval", "crl")):
        v = sm[sm.outcome == outcome][PRIMARY].dropna() * 100
        ax.hist(v.clip(-100, 100), bins=bins, color=COLORS[outcome], edgecolor="white", linewidth=1)
        ax.axvline(0, color=MUTED, lw=0.8)
        ax.axvline(v.mean(), color=INK, lw=1.2, ls="--")
        ax.text(0.01, 0.9, f"{LABELS[outcome]}  (n={len(v)})\nmean {v.mean():+.1f}%   median {v.median():+.1f}%",
                transform=ax.transAxes, va="top", fontsize=9.5, color=INK)
        ax.set_ylabel("Events", color=MUTED)
        _style(ax)
    axes[1].set_xlabel(f"{PRIMARY}, % (dashed line = mean; values beyond ±100% shown at the edge)", color=MUTED)
    axes[0].set_title("Approvals move the stock a little; rejections move it a lot, and mostly down",
                      loc="left", fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(fname, dpi=160)
    plt.close(fig)


def plot_prior(sm, fname):
    """Every event's headline CAR, split by outcome and by whether the company already
    had an approved novel drug. Black bar = group mean."""
    rows = [("crl", False), ("crl", True), ("approval", False), ("approval", True)]
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    names = []
    for y, (outcome, has_prior) in enumerate(rows):
        g = sm[(sm.outcome == outcome) & ((sm.prior_approvals > 0) == has_prior)][PRIMARY].dropna() * 100
        ax.scatter(g.clip(-100, 100), y + rng.uniform(-0.22, 0.22, len(g)), s=26, color=COLORS[outcome],
                   alpha=0.7, edgecolor="white", linewidth=0.8)
        ax.plot([g.mean()] * 2, [y - 0.34, y + 0.34], color=INK, lw=2)
        ax.annotate(f"mean {g.mean():+.1f}%", (g.mean(), y + 0.34), xytext=(0, 3), textcoords="offset points",
                    ha="center", fontsize=9, color=INK)
        prior_text = "has a prior approval" if has_prior else "no prior approval"
        names.append(f"{LABELS[outcome]}\n{prior_text} (n={len(g)})")
    ax.axvline(0, color=MUTED, lw=0.8)
    ax.set_yticks(range(len(rows)), names, fontsize=9, color=INK)
    ax.set_ylim(-0.6, len(rows) - 0.3)
    ax.set_xlabel(f"{PRIMARY}, % (one dot per FDA decision; black bar = mean)", color=MUTED)
    ax.set_title("A rejection hits hardest when the company has no approved drug to fall back on",
                 loc="left", fontsize=11, color=INK)
    _style(ax)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, lw=0.8)
    fig.tight_layout()
    fig.savefig(fname, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
