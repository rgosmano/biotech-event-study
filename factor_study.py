"""How many factors does a biotech event study need?

    python factor_study.py        (after run.py, which caches prices and builds the events)

Compares normal-return models for the same events: constant mean, the XBI market model, and
low-rank models on the top-k principal components of the drug-developer cross-section
(src/factor_models.py), for k from 1 to 30. Three checks, all fixed before looking at the
real-event results:

  1. Fit out of sample. On 3,000 placebo events (random stock-days with no FDA decision
     within 40 trading days), the mean squared error on days -29 to -11, which no model
     sees. The number of factors k* is the one with the lowest average log error relative to
     the market model. This is the bias-variance choice: too few factors leave sector
     co-movement in the "abnormal" return; too many fit noise in 221 days of data.
  2. Size and power (Brown and Warner, 1985). Draws of 100 placebo events: how often each
     test rejects at 5% with no effect (should be 5%), and with a 1% or 2% abnormal return
     added to day 0.
  3. The FDA results re-estimated with each model.

Writes output/factor_study/*.csv, output/factor_study/factor_study.md and two figures.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from run import COLORS, GRID, INK, MUTED, _style, load_panel, md_table
from src.factor_models import EVT, fit_event_models

ROOT = Path(__file__).parent
OUT = ROOT / "output" / "factor_study"
KS = [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 30]
N_PLACEBO, PLACEBO_GAP, SEED = 3000, 40, 0
N_TRIALS, TRIAL_SIZE = 2000, 100
SHOCKS = [0.01, 0.02]
PRIMARY = (0, 3)


def car(ar: pd.Series, w) -> float:
    s = ar.loc[w[0]:w[1]]
    return float(s.sum()) if len(s) == w[1] - w[0] + 1 and not s.isna().any() else np.nan


def summarise_model(name, fit):
    m = fit["models"][name]
    c = car(m["ar"], PRIMARY)
    return {"car": c, "scar": c / (m["sigma"] * np.sqrt(PRIMARY[1] - PRIMARY[0] + 1)),
            "drift": car(m["ar"], (4, 20)), "sigma": m["sigma"], "holdout_mse": m["holdout_mse"], "r2": m["r2"]}


def main():
    events = pd.read_csv(ROOT / "data" / "events.csv", parse_dates=["event_date"])
    rets, _ = load_panel(events)
    cal = rets["XBI"].dropna().index
    panel = rets.reindex(cal)
    market = panel["XBI"].to_numpy()
    stocks = [c for c in panel.columns if c not in ("XBI", "SPY") and panel[c].notna().sum() > 300]
    R = panel[stocks].to_numpy()
    col_of = {t: i for i, t in enumerate(stocks)}
    events["pos0"] = cal.searchsorted(events.event_date)
    event_rows = {t: g.pos0.to_numpy() for t, g in events.groupby("ticker")}

    def exclusions(p):
        """Columns with their own FDA decision inside this event's window."""
        lo, hi = p + EVT[0], p + EVT[1]
        return {col_of[t] for t, rows in event_rows.items() if t in col_of and ((rows >= lo) & (rows <= hi)).any()}

    # ---- real events --------------------------------------------------------------------
    res = pd.read_csv(ROOT / "output" / "results_by_event.csv", parse_dates=["event_date"])
    ok = res[(res.status == "ok") & res.outcome.isin(["approval", "crl"])][
        ["ticker", "event_date", "outcome", "large_pharma"]]
    rows, spectra = [], []
    for e in ok.merge(events[["ticker", "event_date", "outcome", "pos0"]], on=["ticker", "event_date", "outcome"]).itertuples():
        if e.ticker not in col_of:
            continue
        fit = fit_event_models(R, col_of[e.ticker], e.pos0, KS, market, exclusions(e.pos0))
        if fit is None:
            continue
        spectra.append(np.cumsum(fit["spectrum"]))
        for name in fit["models"]:
            rows.append({"ticker": e.ticker, "event_date": e.event_date, "outcome": e.outcome,
                         "large_pharma": e.large_pharma, "model": name, "n_universe": fit["n_universe"],
                         **summarise_model(name, fit)})
    real = pd.DataFrame(rows)

    # ---- placebo events -----------------------------------------------------------------
    rng = np.random.default_rng(SEED)
    pool_tickers = sorted(set(ok[~ok.large_pharma].ticker) & set(col_of))
    prow, tries = [], 0
    while len({(r["ticker"], r["pos0"]) for r in prow}) < N_PLACEBO and tries < 40 * N_PLACEBO:
        tries += 1
        t = pool_tickers[rng.integers(len(pool_tickers))]
        p = int(rng.integers(-EVT[0] + 250, len(cal) - EVT[1] - 1))
        own = event_rows.get(t, np.array([]))
        if len(own) and np.abs(own - p).min() <= PLACEBO_GAP:
            continue
        fit = fit_event_models(R, col_of[t], p, KS, market, exclusions(p))
        if fit is None or len(fit["models"]) < 2 + len(KS):
            continue
        for name in fit["models"]:
            prow.append({"ticker": t, "pos0": p, "model": name, **summarise_model(name, fit)})
    placebo = pd.DataFrame(prow).dropna(subset=["car", "holdout_mse"])
    complete = placebo.groupby(["ticker", "pos0"]).model.transform("size") == placebo.model.nunique()
    placebo = placebo[complete]

    models = ["mean", "market"] + [f"pca{k}" for k in KS]
    OUT.mkdir(parents=True, exist_ok=True)

    # 1. out-of-sample fit -------------------------------------------------------------------
    wide = placebo.pivot_table(index=["ticker", "pos0"], columns="model", values="holdout_mse")
    fitrows = []
    for mname in models:
        ratio = wide[mname] / wide["market"]
        r2 = placebo[placebo.model == mname].r2
        fitrows.append({"model": mname, "k": int(mname[3:]) if mname.startswith("pca") else (0 if mname == "mean" else np.nan),
                        "mean_log_mse_ratio": float(np.log(ratio).mean()), "mean_mse_ratio": float(ratio.mean()),
                        "median_mse_ratio": float(ratio.median()), "share_better_than_market": float((ratio < 1).mean()),
                        "median_r2_in_sample": float(r2.median()), "n": int(ratio.notna().sum())})
    fitdf = pd.DataFrame(fitrows)
    pca_fit = fitdf[fitdf.model.str.startswith("pca")]
    k_star = int(pca_fit.loc[pca_fit.mean_log_mse_ratio.idxmin(), "k"])
    best = f"pca{k_star}"
    fitdf["selected"] = fitdf.model == best
    fitdf.to_csv(OUT / "holdout_fit.csv", index=False)

    # 2. size and power --------------------------------------------------------------------
    idx = rng.integers(0, len(wide), size=(N_TRIALS, TRIAL_SIZE))
    keys = wide.index
    sprows = []
    for mname in models:
        p = placebo[placebo.model == mname].set_index(["ticker", "pos0"]).loc[keys]
        c, s, sig = p.car.to_numpy()[idx], p.scar.to_numpy()[idx], p.sigma.to_numpy()[idx]
        half_len = np.sqrt(PRIMARY[1] - PRIMARY[0] + 1)
        for shock in [0.0] + SHOCKS + [-x for x in SHOCKS]:
            cc, ss = c + shock, s + shock / (sig * half_len)
            for test, x in (("t-test", cc), ("BMP", ss)):
                tstat = x.mean(axis=1) / (x.std(axis=1, ddof=1) / np.sqrt(TRIAL_SIZE))
                pv = 2 * stats.t.sf(np.abs(tstat), TRIAL_SIZE - 1)
                sprows.append({"model": mname, "test": test, "shock": shock, "rejection_rate": float((pv < 0.05).mean())})
    sp = pd.DataFrame(sprows)
    sp.to_csv(OUT / "size_power.csv", index=False)

    # 3. the FDA results under each model ---------------------------------------------------
    common = real.groupby(["ticker", "event_date", "outcome"]).model.transform("size") == real.model.nunique()
    real = real[common]
    real.to_csv(OUT / "real_events_by_model.csv", index=False)
    rrows = []
    for (mname, outcome), g in real[~real.large_pharma].groupby(["model", "outcome"]):
        c, s, d = g.car.dropna(), g.scar.dropna(), g.drift.dropna()
        z = s.mean() / (s.std(ddof=1) / np.sqrt(len(s)))
        rrows.append({"model": mname, "outcome": outcome, "n": len(c), "mean_car": c.mean(), "median_car": c.median(),
                      "se": c.std(ddof=1) / np.sqrt(len(c)), "t_stat": stats.ttest_1samp(c, 0).statistic, "bmp_z": z,
                      "median_sigma": g.sigma.median(), "mean_drift": d.mean(),
                      "drift_t": stats.ttest_1samp(d, 0).statistic,
                      "drift_bmp_z": (g.drift / (g.sigma * np.sqrt(17))).mean()
                      / ((g.drift / (g.sigma * np.sqrt(17))).std(ddof=1) / np.sqrt(len(d)))})
    realdf = pd.DataFrame(rrows)
    realdf["order"] = realdf.model.map({m: i for i, m in enumerate(models)})
    realdf = realdf.sort_values(["outcome", "order"]).drop(columns="order")
    realdf.to_csv(OUT / "real_events.csv", index=False)

    spec = pd.DataFrame(np.array(spectra)[:, :max(KS)], columns=[f"k{k}" for k in range(1, max(KS) + 1)])
    spec_mean = spec.mean()
    pd.DataFrame({"k": range(1, max(KS) + 1), "cumulative_share": spec_mean.to_numpy(),
                  "p10": spec.quantile(0.1).to_numpy(), "p90": spec.quantile(0.9).to_numpy()}).to_csv(
        OUT / "spectrum.csv", index=False)
    meta = pd.DataFrame([{"k_star": k_star, "n_placebo": len(wide), "n_real_events": real[["ticker", "event_date", "outcome"]].drop_duplicates().shape[0],
                          "median_universe": int(real.n_universe.median()), "trials": N_TRIALS, "trial_size": TRIAL_SIZE}])
    meta.to_csv(OUT / "meta.csv", index=False)

    plot_fit(fitdf, k_star, OUT / "fig_factor_holdout.png")
    plot_spectrum(spec_mean, spec, OUT / "fig_factor_spectrum.png")
    size = sp[sp.shock == 0].pivot(index="model", columns="test", values="rejection_rate").loc[models]
    power = sp[sp.shock == -0.01].pivot(index="model", columns="test", values="rejection_rate").loc[models]
    report = "\n".join([
        "# How many factors? Low-rank normal-return models\n",
        "Generated by `python factor_study.py`. Do not edit by hand.\n",
        f"Placebo events: {len(wide):,}. Real events with every model: {meta.n_real_events.iloc[0]}. "
        f"Median factor universe: {meta.median_universe.iloc[0]} stocks. Selected k* = {k_star}.\n",
        "## Out-of-sample fit (days -29 to -11, placebo events)\n",
        md_table(fitdf, num=("mean_log_mse_ratio", "mean_mse_ratio", "median_mse_ratio", "share_better_than_market",
                             "median_r2_in_sample")),
        f"\n## Size (no effect) and power (-1% on day 0), {N_TRIALS} draws of {TRIAL_SIZE} placebo events\n",
        md_table(size.join(power, rsuffix=" power -1%").reset_index(), num=("BMP", "t-test", "BMP power -1%", "t-test power -1%")),
        "\n## FDA decisions under each model (small/mid-cap)\n",
        md_table(realdf, pct=("mean_car", "median_car", "se", "median_sigma", "mean_drift"),
                 num=("t_stat", "bmp_z", "drift_t", "drift_bmp_z")),
    ])
    (OUT / "factor_study.md").write_text(report + "\n", encoding="utf-8")
    pd.set_option("display.width", 220)
    print(report)


def plot_fit(fitdf, k_star, fname):
    d = fitdf[fitdf.model.str.startswith("pca")].sort_values("k").assign(k=lambda x: x.k.astype(int))
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.plot(d.k, (np.exp(d.mean_log_mse_ratio) - 1) * 100, marker="o", ms=5, lw=2, color=COLORS["approval"],
            label="Principal-component model")
    mean_row = fitdf[fitdf.model == "mean"].iloc[0]
    ax.axhline((np.exp(mean_row.mean_log_mse_ratio) - 1) * 100, color=MUTED, lw=1, ls=":")
    ax.annotate("constant mean only", (d.k.max(), (np.exp(mean_row.mean_log_mse_ratio) - 1) * 100),
                xytext=(0, 4), textcoords="offset points", ha="right", fontsize=9, color=MUTED)
    ax.axhline(0, color=INK, lw=0.8)
    ax.annotate("XBI market model", (d.k.max(), 0), xytext=(0, 4), textcoords="offset points", ha="right",
                fontsize=9, color=INK)
    y_star = (np.exp(d[d.k == k_star].mean_log_mse_ratio.iloc[0]) - 1) * 100
    ax.annotate(f"selected k* = {k_star}", (k_star, y_star), xytext=(10, 16), textcoords="offset points", ha="left",
                fontsize=9.5, color=INK, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
    ax.set_xscale("log")
    ax.set_xticks(d.k, [str(k) for k in d.k])
    ax.minorticks_off()
    ax.set_xlabel("Number of principal-component factors k", color=MUTED)
    ax.set_ylabel("Out-of-sample error vs market model (%)", color=MUTED)
    ax.set_title("One factor is enough: each extra principal component adds out-of-sample error\n"
                 "(geometric-mean squared error on days -29 to -11 of placebo events, vs the XBI market model)",
                 loc="left", fontsize=10.5, color=INK)
    _style(ax)
    fig.tight_layout()
    fig.savefig(fname, dpi=160)
    plt.close(fig)


def plot_spectrum(spec_mean, spec, fname):
    k = np.arange(1, len(spec_mean) + 1)
    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    ax.fill_between(k, spec.quantile(0.1) * 100, spec.quantile(0.9) * 100, color=COLORS["approval"], alpha=0.15, lw=0)
    ax.plot(k, spec_mean * 100, lw=2, color=COLORS["approval"])
    ax.set_xlabel("Number of principal components", color=MUTED)
    ax.set_ylabel("Share of cross-sectional variance (%)", color=MUTED)
    ax.set_title("Drug-developer returns are far from low-rank: the spectrum decays slowly\n"
                 "(estimation windows of the FDA events; band: 10th to 90th percentile)", loc="left",
                 fontsize=10.5, color=INK)
    ax.set_ylim(0, 100)
    _style(ax)
    fig.tight_layout()
    fig.savefig(fname, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
