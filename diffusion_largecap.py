"""Does the learned-null result carry over to a second, very different universe: large-cap US stocks?

    python diffusion_largecap.py           (needs PyTorch and internet for the first price download; about 1 hour)
    python diffusion_largecap.py --quick   (a two-minute smoke test with tiny settings)

The drug developers in the main study are small, volatile and fat-tailed. A reviewer will ask
whether the conclusions are specific to them. This script reruns the whole comparison on about
150 large, long-listed US stocks from every sector except pharmaceuticals and biotech, with the
S&P 500 ETF (SPY) as the market. It uses the same code, model settings and design as
diffusion_robustness.py and diffusion_conditional.py:

  - one pool of placebo events (random dates, no events to avoid), 5 random 50/50 splits of the
    stocks, the diffusion model retrained on each split, up to 1,500 test events per split;
  - nulls: gaussian, ewma, student_t, pooled (in-sample residuals), pooled_oos, knn_oos,
    diffusion_oos; rejection at 1/5/10%, KS distance, power against a -10% day-0 shock;
  - calibration within terciles of volatility and of residual kurtosis (worst-group error).

Design fixed before results were seen. The universe is today's large caps with history back to
2011, so it is survivor-biased; that matters little for the shape of no-news returns, and is
stated in the paper. Prices come from Yahoo Finance and are cached in data/prices_largecap*.csv
(not committed).

Writes output/diffusion_largecap/*.csv, a markdown summary and one figure.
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

import diffusion_conditional as dc
import diffusion_robustness as dr
import diffusion_study as ds
from run import INK, MUTED, _style, md_table
from src.diffusion_null import DiffusionNull, two_sided_p
from src.event_study import load_prices, to_returns

ROOT = Path(__file__).parent
QUICK = dr.QUICK
OUT = ROOT / "output" / ("diffusion_largecap_quick" if QUICK else "diffusion_largecap")
MARKET = "SPY"
UNIVERSE = """
AAPL MSFT GOOGL AMZN NVDA INTC CSCO ORCL IBM QCOM TXN ADBE CRM AMD MU AMAT ADI KLAC LRCX ADP INTU NFLX EBAY HPQ GLW
JPM BAC WFC C GS MS AXP USB PNC BK SCHW BLK MMC AON TRV ALL CB MET PRU AFL CME ICE SPGI MCO
UNH CVS CI HUM MDT SYK BDX BAX ZBH BSX EW
KO PEP PG CL KMB WMT COST TGT HD LOW MCD SBUX NKE DIS CMCSA HSY GIS MO PM YUM MAR TJX ROST DG AZO ORLY EL
GE HON MMM CAT DE BA LMT GD NOC UNP CSX NSC UPS FDX EMR ETN ITW PH ROK WM RSG
XOM CVX COP EOG SLB OXY VLO WMB OKE HAL DVN APA
NEE DUK SO D AEP EXC SRE XEL ED PEG
APD ECL SHW NEM FCX NUE PPG VMC MLM
VZ T AMT PLD SPG PSA O EQR AVB WELL
""".split()
if QUICK:
    UNIVERSE = UNIVERSE[:30]
NULLS = ["gaussian", "ewma", "student_t", "pooled", "pooled_oos", "knn_oos", "diffusion_oos"]
NAMES = {**dr.NAMES, "knn_oos": f"Nearest {dc.K_NN} stocks, out of sample"}
COLS = {**dr.COLS, "knn_oos": dc.COLS["knn_oos"]}


def main():
    t0 = time.time()
    rng = np.random.default_rng(200)
    tickers_all = UNIVERSE + [MARKET]
    px, _ = load_prices(tickers_all, "2010-06-01", (pd.Timestamp.today() + pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
                        ROOT / "data" / "prices_largecap.csv")
    rets = to_returns(px)
    market = rets[MARKET]
    cal = market.dropna().index
    tickers = sorted(t for t in UNIVERSE if t in rets and rets[t].notna().sum() > 300)
    print(f"{len(tickers)} of {len(UNIVERSE)} stocks have prices, {time.time() - t0:.0f}s", flush=True)

    pool = dr.build_pool(rets, market, cal, tickers, {}, rng)
    t_nulls = [dr.t_null(r["z_clean"], rng) for r in pool]
    F = np.array([r["features"] for r in pool])
    Fz = (F - F.mean(0)) / F.std(0)
    cuts = {g: np.quantile(F[:, col], [1 / 3, 2 / 3]) for g, col, _ in dc.GROUPS}
    print(f"pool of {len(pool)} events, t nulls fitted, {time.time() - t0:.0f}s", flush=True)

    rows, power_rows = [], []
    for split in range(dr.SPLITS):
        srng = np.random.default_rng(2000 + split)
        perm = srng.permutation(len(tickers))
        train_t = {tickers[i] for i in perm[: len(tickers) // 2]}
        train = [i for i, r in enumerate(pool) if r["ticker"] in train_t]
        test = [i for i, r in enumerate(pool) if r["ticker"] not in train_t]
        test = list(srng.permutation(test)[:dr.N_TEST_MAX])

        pooled = np.concatenate([pool[i]["windows"] for i in train]).sum(1) / 2
        oos_sums = [pool[i]["oos_windows"].sum(1) / 2 for i in train]
        pooled_oos = np.concatenate(oos_sums)
        Zo = np.concatenate([pool[i]["oos_windows"] for i in train])
        Co = np.concatenate([np.repeat(pool[i]["features"][None, :], len(pool[i]["oos_windows"]), 0) for i in train])
        model = DiffusionNull(cond_dim=Co.shape[1], steps=dr.STEPS, hidden=ds.HIDDEN, seed=2000 + split)
        model.fit(Zo, Co, iters=dr.ITERS)
        null = model.sample(np.array([pool[i]["features"] for i in test]), dr.DRAWS).sum(2) / 2
        Ftr = Fz[train]
        print(f"split {split}: {len(train)} train / {len(test)} test events, {len(Zo):,} windows, "
              f"{time.time() - t0:.0f}s", flush=True)

        for j, i in enumerate(test):
            r = pool[i]
            near = np.argsort(((Ftr - Fz[i]) ** 2).sum(1))[:dc.K_NN]
            knn = np.concatenate([oos_sums[k] for k in near])
            for shock in (0.0, dr.SHOCK):
                S = r["S"] + shock / (r["sigma"] * np.sqrt(ds.WINDOW))
                S_ewma = (r["S"] * r["sigma"] + shock / np.sqrt(ds.WINDOW)) / r["ewma_sigma"]
                p = {"gaussian": 2 * stats.norm.sf(abs(S)), "ewma": 2 * stats.norm.sf(abs(S_ewma)),
                     "student_t": two_sided_p(t_nulls[i], S), "pooled": two_sided_p(pooled, S),
                     "pooled_oos": two_sided_p(pooled_oos, S), "knn_oos": two_sided_p(knn, S),
                     "diffusion_oos": two_sided_p(null[j], S)}
                rec = {"split": split, "event": int(i),
                       "vol": dc.TERC[int(np.digitize(F[i, 0], cuts["vol"]))],
                       "kurt": dc.TERC[int(np.digitize(F[i, 2], cuts["kurt"]))], **p}
                (rows if shock == 0.0 else power_rows).append(rec)

    pv, pw = pd.DataFrame(rows), pd.DataFrame(power_rows)
    OUT.mkdir(parents=True, exist_ok=True)
    pv.to_csv(OUT / "pvalues.csv", index=False)

    per = []
    for (split, g), (_, gp) in zip(pv.groupby("split"), pw.groupby("split")):
        for nm in NULLS:
            row = {"split": split, "null": nm, "n": len(g), "ks_distance": stats.kstest(g[nm], "uniform").statistic,
                   "power_10pct_shock": (gp[nm] < 0.05).mean()}
            row.update({f"reject_{int(a * 100)}pct": (g[nm] < a).mean() for a in dr.ALPHAS})
            row.update({f"worst_{int(a * 100)}pct": max(abs((g[g[grp] == lev][nm] < a).mean() - a)
                                                        for grp, _, _ in dc.GROUPS for lev in dc.TERC)
                        for a in dr.ALPHAS})
            per.append(row)
    per = pd.DataFrame(per)
    per.to_csv(OUT / "per_split.csv", index=False)

    tq = stats.t.ppf(0.975, max(dr.SPLITS - 1, 1))
    cols = ([f"reject_{int(a * 100)}pct" for a in dr.ALPHAS] + ["ks_distance", "power_10pct_shock"]
            + [f"worst_{int(a * 100)}pct" for a in dr.ALPHAS])
    summ = []
    for nm in NULLS:
        g = per[per.null == nm]
        row = {"null": nm, "splits": len(g)}
        for c in cols:
            m, s = g[c].mean(), (g[c].std(ddof=1) if len(g) > 1 else 0.0)
            row[c], row[c + "_lo"], row[c + "_hi"] = m, m - tq * s / np.sqrt(len(g)), m + tq * s / np.sqrt(len(g))
        summ.append(row)
    summ = pd.DataFrame(summ)
    summ.to_csv(OUT / "summary.csv", index=False)

    d = per.pivot(index="split", columns="null")
    paired = []
    for other in ["pooled_oos", "knn_oos"]:
        for c in ["reject_1pct", "reject_5pct", "reject_10pct", "power_10pct_shock", "worst_10pct"]:
            v = d[(c, "diffusion_oos")] - d[(c, other)]
            sdv = v.std(ddof=1) if len(v) > 1 else np.nan
            paired.append({"versus": other, "measure": c, "mean_difference": v.mean(),
                           "t": v.mean() / (sdv / np.sqrt(len(v))) if sdv and sdv > 0 else np.nan})
    paired = pd.DataFrame(paired)
    paired.to_csv(OUT / "paired.csv", index=False)

    vol_ann = np.exp(F[:, 0]).mean() * np.sqrt(252)
    meta = pd.DataFrame([{"stocks": len(tickers), "universe": len(UNIVERSE), "market": MARKET, "splits": dr.SPLITS,
                          "pool_events": len(pool), "test_events_per_split": int(per.n.iloc[0]),
                          "mean_daily_sigma_pct": np.exp(F[:, 0]).mean() * 100, "mean_annual_vol_pct": vol_ann * 100,
                          "median_kurtosis": float(np.median(np.exp(F[:, 2]))),
                          "tail4_data_pct": float(np.mean(np.abs([r["S"] for r in pool]) > 4) * 100),
                          "quick": QUICK, "minutes": (time.time() - t0) / 60}])
    meta.to_csv(OUT / "meta.csv", index=False)
    plot(per, OUT / "fig_null_largecap.png")

    pct = [c for c in cols if c != "ks_distance"]
    show = summ[["null"] + cols].copy()
    show[pct] = show[pct] * 100
    pr = paired.assign(mean_difference=paired.mean_difference * 100)
    report = "\n".join([
        "# Learned null on large-cap US stocks\n",
        "Generated by `python diffusion_largecap.py`. Do not edit by hand. Rates and differences in %.\n",
        md_table(meta.T.reset_index().rename(columns={"index": "item", 0: "value"})),
        "\n## Mean over splits\n", md_table(show, num=tuple(cols)),
        "\n## Diffusion minus alternative, paired by split\n", md_table(pr, num=("mean_difference", "t")),
    ])
    (OUT / "largecap.md").write_text(report + "\n", encoding="utf-8")
    print(report)


def plot(per, fname):
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.9))
    for ax, a in zip(axes, dr.ALPHAS):
        col = f"reject_{int(a * 100)}pct"
        for k, nm in enumerate(NULLS):
            v = per[per.null == nm][col].to_numpy() * 100
            ax.scatter(np.full(len(v), k) + np.linspace(-0.12, 0.12, len(v)), v, s=14, color=COLS[nm], alpha=0.8)
            ax.plot([k - 0.25, k + 0.25], [v.mean()] * 2, color=COLS[nm], lw=2.2)
        ax.axhline(a * 100, color=INK, lw=0.9, ls="--")
        ax.set_xticks(range(len(NULLS)), [NAMES[n] for n in NULLS], rotation=60, ha="right", fontsize=8)
        ax.set_title(f"{a * 100:g}% test", loc="left", fontsize=10, color=INK)
        _style(ax)
    axes[0].set_ylabel("Placebo events rejected (%)", color=MUTED)
    fig.suptitle(f"Large-cap US stocks: share of no-news placebo events rejected, {per.split.nunique()} random splits "
                 "(dashed: nominal level)", x=0.01, ha="left", fontsize=10.5, color=INK)
    fig.tight_layout()
    fig.savefig(fname, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
