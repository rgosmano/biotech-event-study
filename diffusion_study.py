"""Does a learned (diffusion) null give better-calibrated event-study tests?

    python diffusion_study.py      (after run.py; needs PyTorch, about 25 minutes on a laptop CPU)

The usual per-event test treats the standardised CAR, S = CAR[0,+3] / (2 sigma), as N(0, 1).
Biotech returns are fat-tailed, so that null may reject too often. This script compares
five nulls for S on placebo events (stock-days with no FDA decision within 40 trading days):

  gaussian    S ~ N(0, 1)
  own         4-day sums of the stock's own estimation-window residuals (about 218 draws)
  pooled      4-day sums pooled across all training stocks
  binned      the same, from training stocks in the same kurtosis tercile
  diffusion   paths sampled from a conditional diffusion model (src/diffusion_null.py)
              given the stock's volatility, skewness and kurtosis

The first four learned nulls are built from estimation-window residuals, which are in-sample
and so narrower than true abnormal returns. The first run (in-sample variants) showed every
one of them over-rejecting at the 10% level for that reason, so two out-of-sample variants
were added afterwards and are reported separately:

  pooled_oos     4-day standardised abnormal returns from the event windows of the
                 training stocks' placebo events (days -10 to +19, out of sample)
  diffusion_oos  the diffusion model trained on those same out-of-sample windows

Design, fixed before results were seen:
  * Stocks are split in half at random. Training data (for pooled, binned and diffusion)
    come only from estimation-window residuals of placebo events in the training half;
    every test placebo event belongs to the other half. Windows touching any of the stock's
    own FDA decisions are dropped.
  * Calibration: the share of test placebo events rejected at 1%, 5% and 10% (should equal
    the nominal level), and the Kolmogorov-Smirnov distance of the p-values from uniform.
  * Power: the same events with a -5% or -10% abnormal return added on day 0.
  * Application: the share of FDA decisions individually significant at 5% under each null.

Writes output/diffusion_null/*.csv, a markdown summary and two figures.
"""
from __future__ import annotations

import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from run import COLORS, GRID, INK, MUTED, _style, load_panel, md_table
from src.diffusion_null import DiffusionNull, residual_features, two_sided_p
from src.event_study import run_event

ROOT = Path(__file__).parent
OUT = ROOT / "output" / "diffusion_null"
SEED = 0
N_PLACEBO, PLACEBO_GAP = 3000, 40
N_TEST_MAX = 1000
WINDOW = 4
DRAWS = 500
ITERS, STEPS, HIDDEN = 25000, 400, 256
ALPHAS = [0.01, 0.05, 0.10]
SHOCKS = [-0.05, -0.10]
NULLS = ["gaussian", "own", "pooled", "binned", "diffusion", "pooled_oos", "diffusion_oos"]
OOS_WINDOWS = [(-10, -7), (-6, -3), (0, 3), (4, 7), (8, 11), (12, 15), (16, 19)]
NAMES = {"gaussian": "Gaussian", "own": "Own bootstrap", "pooled": "Pooled empirical",
         "binned": "Kurtosis-binned empirical", "diffusion": "Diffusion",
         "pooled_oos": "Pooled empirical, out of sample", "diffusion_oos": "Diffusion, out of sample"}


def event_record(stock, market, date, cal, own_rows):
    """Market-model results for one event: standardised CAR, residual windows and features."""
    res = run_event(stock, market, date)
    if res is None or res.est_resid is None:
        return None
    ar = res.ar.loc[0:WINDOW - 1]
    if len(ar) < WINDOW or ar.isna().any():
        return None
    z = (res.est_resid / res.sigma)
    pos = cal.get_indexer(z.index)
    bad = np.zeros(len(z), dtype=bool)
    for r in own_rows:  # residual days within 3 trading days of the stock's own FDA decisions
        bad |= np.abs(pos - r) <= 3
    # non-overlapping 4-day windows of consecutive trading days with no flagged day
    wins = []
    for i in range(0, len(z) - WINDOW + 1, WINDOW):
        p = pos[i:i + WINDOW]
        if (np.diff(p) == 1).all() and not bad[i:i + WINDOW].any():
            wins.append(z.to_numpy()[i:i + WINDOW])
    zz = z.to_numpy()[~bad]
    own = np.array([zz[i:i + WINDOW].sum() / 2 for i in range(len(zz) - WINDOW + 1)])
    oos = [res.ar.loc[a:b].to_numpy() / res.sigma for a, b in OOS_WINDOWS
           if len(res.ar.loc[a:b]) == WINDOW and not res.ar.loc[a:b].isna().any()]
    return {"S": float(ar.sum() / (res.sigma * np.sqrt(WINDOW))), "sigma": res.sigma, "windows": np.array(wins),
            "oos_windows": np.array(oos).reshape(-1, WINDOW), "z_clean": zz,
            "ewma_sigma": ewma_sigma(res.est_resid.to_numpy(), res.ar.loc[-10:-1].dropna().to_numpy()),
            "own_null": own, "features": np.concatenate([[np.log(res.sigma)], residual_features(zz)])}


def ewma_sigma(est_resid, pre_event, lam=0.94):
    """RiskMetrics volatility at day 0: EWMA of squared residuals through the estimation window,
    then updated with the abnormal returns of days -10 to -1 (days -29 to -11 are not observed)."""
    var = float(np.mean(est_resid[:30] ** 2))
    for x in np.concatenate([est_resid, pre_event]):
        var = lam * var + (1 - lam) * x * x
    return float(np.sqrt(var))


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    events = pd.read_csv(ROOT / "data" / "events.csv", parse_dates=["event_date"])
    rets, _ = load_panel(events)
    cal = rets["XBI"].dropna().index
    market = rets["XBI"]
    events["pos0"] = cal.searchsorted(events.event_date)
    own_rows = {t: g.pos0.to_numpy() for t, g in events.groupby("ticker")}
    res = pd.read_csv(ROOT / "output" / "results_by_event.csv", parse_dates=["event_date"])
    ok = res[(res.status == "ok") & res.outcome.isin(["approval", "crl"])]
    tickers = sorted(t for t in set(ok[~ok.large_pharma].ticker) if t in rets and rets[t].notna().sum() > 300)
    perm = rng.permutation(len(tickers))
    train_t = {tickers[i] for i in perm[: len(tickers) // 2]}

    # ---- placebo events -------------------------------------------------------------------
    recs, tries = [], 0
    while len(recs) < N_PLACEBO and tries < 40 * N_PLACEBO:
        tries += 1
        t = tickers[rng.integers(len(tickers))]
        p = int(rng.integers(260, len(cal) - 25))
        mine = own_rows.get(t, np.array([]))
        if len(mine) and np.abs(mine - p).min() <= PLACEBO_GAP:
            continue
        r = event_record(rets[t], market, cal[p], cal, mine)
        if r is None or len(r["windows"]) < 20:
            continue
        r.update(ticker=t, pos0=p, train=t in train_t)
        recs.append(r)
    train = [r for r in recs if r["train"]]
    test = [r for r in recs if not r["train"]][:N_TEST_MAX]

    # ---- training data -------------------------------------------------------------------
    Z = np.concatenate([r["windows"] for r in train])
    C = np.concatenate([np.repeat(r["features"][None, :], len(r["windows"]), 0) for r in train])
    pooled = Z.sum(1) / 2
    kurt_cuts = np.quantile([r["features"][2] for r in train], [1 / 3, 2 / 3])
    win_kurt = np.digitize(C[:, 2], kurt_cuts)
    binned = {b: pooled[win_kurt == b] for b in range(3)}
    print(f"{len(train)} training placebo events, {len(Z):,} training windows; {len(test)} test placebo events")

    model = DiffusionNull(cond_dim=C.shape[1], steps=STEPS, hidden=HIDDEN, seed=SEED)
    loss = model.fit(Z, C, iters=ITERS)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"iter": np.arange(len(loss)), "loss": loss}).iloc[::50].to_csv(OUT / "training_loss.csv", index=False)
    print(f"trained in {time.time() - t0:.0f}s, final loss {loss[-500:].mean():.3f}")

    # out-of-sample variant: train on the training stocks' placebo event windows
    Zo = np.concatenate([r["oos_windows"] for r in train])
    Co = np.concatenate([np.repeat(r["features"][None, :], len(r["oos_windows"]), 0) for r in train])
    pooled_oos = Zo.sum(1) / 2
    model_oos = DiffusionNull(cond_dim=Co.shape[1], steps=STEPS, hidden=HIDDEN, seed=SEED + 10)
    loss_oos = model_oos.fit(Zo, Co, iters=ITERS)
    print(f"out-of-sample variant: {len(Zo):,} windows, trained by {time.time() - t0:.0f}s, "
          f"final loss {loss_oos[-500:].mean():.3f}")

    # ---- FDA events ------------------------------------------------------------------------
    fda = []
    for e in ok[~ok.large_pharma].merge(events[["ticker", "event_date", "outcome", "pos0"]],
                                        on=["ticker", "event_date", "outcome"]).itertuples():
        r = event_record(rets[e.ticker], market, e.event_date, cal, [x for x in own_rows[e.ticker] if x != e.pos0])
        if r is not None and len(r["own_null"]) >= 50:
            r.update(ticker=e.ticker, event_date=e.event_date, outcome=e.outcome)
            fda.append(r)

    feats = np.array([r["features"] for r in test + fda])
    draws = model.sample(feats, DRAWS)
    diff_null = draws.sum(2) / 2
    oos_null = model_oos.sample(feats, DRAWS).sum(2) / 2
    print(f"sampled in {time.time() - t0:.0f}s total")

    def pvals(r, null_diff, null_oos, shift=0.0):
        S = r["S"] + shift
        b = int(np.digitize(r["features"][2], kurt_cuts))
        return {"gaussian": 2 * stats.norm.sf(abs(S)), "own": two_sided_p(r["own_null"], S),
                "pooled": two_sided_p(pooled, S), "binned": two_sided_p(binned[b], S),
                "diffusion": two_sided_p(null_diff, S), "pooled_oos": two_sided_p(pooled_oos, S),
                "diffusion_oos": two_sided_p(null_oos, S)}

    # ---- calibration and power on test placebo events -----------------------------------------
    rows = []
    for i, r in enumerate(test):
        rows.append({"shock": 0.0, **pvals(r, diff_null[i], oos_null[i])})
        for sh in SHOCKS:
            rows.append({"shock": sh, **pvals(r, diff_null[i], oos_null[i], sh / (r["sigma"] * np.sqrt(WINDOW)))})
    pv = pd.DataFrame(rows)
    cal_rows = []
    for nm in NULLS:
        p0 = pv[pv.shock == 0][nm]
        row = {"null": nm, "n": len(p0), "ks_distance": stats.kstest(p0, "uniform").statistic}
        for a in ALPHAS:
            rate = (p0 < a).mean()
            row[f"reject_{int(a * 100)}pct"] = rate
            row[f"se_{int(a * 100)}pct"] = np.sqrt(rate * (1 - rate) / len(p0))
        for sh in SHOCKS:
            row[f"power_{int(-sh * 100)}pct_shock"] = (pv[pv.shock == sh][nm] < 0.05).mean()
        cal_rows.append(row)
    calib = pd.DataFrame(cal_rows)
    calib.to_csv(OUT / "calibration.csv", index=False)

    # ---- tails: what each null says about extreme 4-day moves --------------------------------
    test_S = np.array([r["S"] for r in test])
    tail = []
    for q in (2, 3, 4, 6):
        tail.append({"threshold": q, "test_placebo": (np.abs(test_S) > q).mean(), "gaussian": 2 * stats.norm.sf(q),
                     "pooled": (np.abs(pooled) > q).mean(), "diffusion": (np.abs(diff_null[:len(test)]) > q).mean(),
                     "pooled_oos": (np.abs(pooled_oos) > q).mean(),
                     "diffusion_oos": (np.abs(oos_null[:len(test)]) > q).mean()})
    tails = pd.DataFrame(tail)
    tails.to_csv(OUT / "tails.csv", index=False)

    # ---- FDA decisions -------------------------------------------------------------------------
    frows = []
    for j, r in enumerate(fda):
        p = pvals(r, diff_null[len(test) + j], oos_null[len(test) + j])
        frows.append({"ticker": r["ticker"], "event_date": r["event_date"].date(), "outcome": r["outcome"],
                      "S": r["S"], **{f"p_{k}": v for k, v in p.items()}})
    fd = pd.DataFrame(frows)
    fd.to_csv(OUT / "fda_pvalues.csv", index=False)
    sig = []
    for outcome, g in fd.groupby("outcome"):
        sig.append({"outcome": outcome, "n": len(g), **{nm: (g[f"p_{nm}"] < 0.05).mean() for nm in NULLS}})
    sig = pd.DataFrame(sig)
    sig.to_csv(OUT / "fda_significance.csv", index=False)

    meta = pd.DataFrame([{"n_train_events": len(train), "n_train_windows": len(Z), "n_test_events": len(test),
                          "n_fda_events": len(fd), "draws": DRAWS, "iters": ITERS, "steps": STEPS, "hidden": HIDDEN,
                          "train_tickers": len(train_t), "test_tickers": len(tickers) - len(train_t),
                          "final_loss": float(loss[-500:].mean()), "n_oos_windows": len(Zo),
                          "final_loss_oos": float(loss_oos[-500:].mean()), "minutes": (time.time() - t0) / 60}])
    meta.to_csv(OUT / "meta.csv", index=False)
    plot_calibration(pv, OUT / "fig_null_calibration.png")
    plot_tails(test_S, pooled_oos, oos_null[:len(test)].ravel(), diff_null[:len(test)].ravel(), OUT / "fig_null_tails.png")

    report = "\n".join([
        "# A learned null for event-study tests\n", "Generated by `python diffusion_study.py`. Do not edit by hand.\n",
        md_table(meta.T.reset_index().rename(columns={"index": "item", 0: "value"})),
        "\n## Calibration (test placebo events, held-out stocks) and power\n",
        md_table(calib, num=tuple(c for c in calib.columns if c not in ("null", "n"))),
        "\n## Tail probabilities of |S|\n", md_table(tails, num=tuple(c for c in tails.columns if c != "threshold")),
        "\n## FDA decisions individually significant at 5%\n", md_table(sig, num=tuple(NULLS)),
    ])
    (OUT / "diffusion_null.md").write_text(report + "\n", encoding="utf-8")
    print(report)


def plot_calibration(pv, fname):
    alphas = np.array([0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2])
    colors = {"gaussian": "#e34948", "own": "#8a8a8a", "pooled": "#c98b1c", "binned": "#7a5cc4",
              "diffusion": "#9cc3f0", "pooled_oos": "#8a5a00", "diffusion_oos": COLORS["approval"]}
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    p0 = pv[pv.shock == 0]
    ax.plot(alphas * 100, alphas * 100, color=INK, lw=0.8, ls="--")
    for nm in ["gaussian", "pooled", "diffusion", "pooled_oos", "diffusion_oos"]:
        rate = np.array([(p0[nm] < a).mean() for a in alphas])
        ax.plot(alphas * 100, rate * 100, marker="o", ms=4, lw=1.8, color=colors[nm], label=NAMES[nm],
                ls="--" if nm in ("pooled", "diffusion") else "-")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ticks = [0.2, 0.5, 1, 2, 5, 10, 20]
    ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
    ax.set_yticks(ticks, [f"{t:g}" for t in ticks])
    ax.minorticks_off()
    ax.set_xlabel("Nominal test level (%)", color=MUTED)
    ax.set_ylabel("Share of placebo events rejected (%)", color=MUTED)
    ax.set_title("Calibration of per-event tests on held-out stocks (dashed: perfect calibration)",
                 loc="left", fontsize=10.5, color=INK)
    ax.legend(frameon=False, fontsize=9, labelcolor=INK)
    _style(ax)
    ax.grid(axis="x", color=GRID, lw=0.8)
    fig.tight_layout()
    fig.savefig(fname, dpi=160)
    plt.close(fig)


def plot_tails(test_S, pooled, diffusion, diffusion_in, fname):
    q = np.linspace(0, 8, 161)
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for lab, x, col, ls in (("Test placebo events (data)", test_S, INK, "-"),
                            ("Diffusion, out of sample", diffusion, COLORS["approval"], "-"),
                            ("Diffusion, in-sample residuals", diffusion_in, "#9cc3f0", "--"),
                            ("Pooled empirical, out of sample", pooled, "#8a5a00", "--")):
        ax.plot(q, [(np.abs(x) > v).mean() for v in q], color=col, lw=1.8, ls=ls, label=lab)
    ax.plot(q, 2 * stats.norm.sf(q), color="#e34948", lw=1.5, ls=":", label="Gaussian")
    ax.set_yscale("log")
    ax.set_ylim(1e-4, 1.2)
    ax.set_xlabel("|standardised CAR[0,+3]|", color=MUTED)
    ax.set_ylabel("P(|S| > x)", color=MUTED)
    ax.set_title("Biotech 4-day abnormal returns have far heavier tails than a Gaussian", loc="left", fontsize=10.5,
                 color=INK)
    ax.legend(frameon=False, fontsize=9, labelcolor=INK)
    _style(ax)
    fig.tight_layout()
    fig.savefig(fname, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
