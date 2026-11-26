"""How stable is the learned-null result across random splits, and do simple baselines match it?

    python diffusion_robustness.py           (after run.py; needs PyTorch; about 1.5 hours on a laptop CPU)
    python diffusion_robustness.py --quick   (a two-minute smoke test with tiny settings)

diffusion_study.py grades the nulls on one random split of the stocks, with 1,000 test events,
so a 1% rejection rate is only known to about +-0.6 points. This script repeats the comparison
over SPLITS fresh random splits of the stocks into training and test halves, using one shared
pool of placebo events, and adds two baselines a reviewer would ask for:

  student_t     a Student t distribution fitted to the stock's own standardised estimation
                residuals; S is compared with the sum of 4 independent draws, divided by 2
  ewma          the Gaussian test, but sigma is the stock's RiskMetrics (EWMA, lambda 0.94)
                volatility at day 0 instead of the estimation-window standard deviation,
                which allows for volatility that changes over time

alongside gaussian, pooled (in-sample residuals), pooled_oos and diffusion_oos from
diffusion_study.py. The diffusion model is retrained from scratch on every split.

Design, fixed before results were seen: SPLITS = 5, at most 1,500 test placebo events per split,
the same model settings as diffusion_study.py, and power against a -10% shock at the 5% level.
Reported: the rejection rate of each null at 1/5/10% in every split, the mean over splits with a
95% interval (t distribution over splits), and a pooled Wilson interval.

Writes output/diffusion_robustness/*.csv, a markdown summary and one figure.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

import diffusion_study as ds
from run import COLORS, INK, MUTED, _style, load_panel, md_table
from src.diffusion_null import DiffusionNull, two_sided_p

ROOT = Path(__file__).parent
QUICK = "--quick" in sys.argv
OUT = ROOT / "output" / ("diffusion_robustness_quick" if QUICK else "diffusion_robustness")
SPLITS = 1 if QUICK else 5
N_POOL = 300 if QUICK else 6000
N_TEST_MAX = 100 if QUICK else 1500
ITERS = 300 if QUICK else ds.ITERS
STEPS = 50 if QUICK else ds.STEPS
DRAWS = 100 if QUICK else ds.DRAWS
T_DRAWS = 5000
SHOCK = -0.10
ALPHAS = [0.01, 0.05, 0.10]
NULLS = ["gaussian", "ewma", "student_t", "pooled", "pooled_oos", "diffusion_oos"]
NAMES = {"gaussian": "Gaussian", "ewma": "Gaussian, EWMA volatility", "student_t": "Student t, per stock",
         "pooled": "Pooled empirical, in sample", "pooled_oos": "Pooled empirical, out of sample",
         "diffusion_oos": "Diffusion, out of sample"}
COLS = {"gaussian": "#e34948", "ewma": "#f29b38", "student_t": "#7a5cc4", "pooled": "#c98b1c",
        "pooled_oos": "#8a5a00", "diffusion_oos": COLORS["approval"]}


def build_pool(rets, market, cal, tickers, own_rows, rng):
    recs, tries = [], 0
    while len(recs) < N_POOL and tries < 40 * N_POOL:
        tries += 1
        t = tickers[rng.integers(len(tickers))]
        p = int(rng.integers(260, len(cal) - 25))
        mine = own_rows.get(t, np.array([]))
        if len(mine) and np.abs(mine - p).min() <= ds.PLACEBO_GAP:
            continue
        r = ds.event_record(rets[t], market, cal[p], cal, mine)
        if r is None or len(r["windows"]) < 20:
            continue
        r.update(ticker=t, pos0=p)
        recs.append(r)
    return recs


def t_null(z, rng):
    """Draws of S under a Student t fitted to the stock's standardised residuals."""
    df, loc, scale = stats.t.fit(z, floc=0.0)
    df = max(df, 2.05)
    x = stats.t.rvs(df, loc=0.0, scale=scale, size=(T_DRAWS, ds.WINDOW), random_state=rng)
    return x.sum(1) / 2


def wilson(k, n, z=1.96):
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def main():
    t0 = time.time()
    rng = np.random.default_rng(100)
    events = pd.read_csv(ROOT / "data" / "events.csv", parse_dates=["event_date"])
    rets, _ = load_panel(events)
    cal = rets["XBI"].dropna().index
    market = rets["XBI"]
    events["pos0"] = cal.searchsorted(events.event_date)
    own_rows = {t: g.pos0.to_numpy() for t, g in events.groupby("ticker")}
    res = pd.read_csv(ROOT / "output" / "results_by_event.csv", parse_dates=["event_date"])
    ok = res[(res.status == "ok") & res.outcome.isin(["approval", "crl"])]
    tickers = sorted(t for t in set(ok[~ok.large_pharma].ticker) if t in rets and rets[t].notna().sum() > 300)

    pool = build_pool(rets, market, cal, tickers, own_rows, rng)
    print(f"pool of {len(pool)} placebo events from {len(tickers)} stocks, built in {time.time() - t0:.0f}s", flush=True)
    t_nulls = [t_null(r["z_clean"], rng) for r in pool]  # fitted once per event, independent of the split
    print(f"Student t nulls fitted by {time.time() - t0:.0f}s", flush=True)

    rows, power_rows = [], []
    for split in range(SPLITS):
        srng = np.random.default_rng(1000 + split)
        perm = srng.permutation(len(tickers))
        train_t = {tickers[i] for i in perm[: len(tickers) // 2]}
        train = [i for i, r in enumerate(pool) if r["ticker"] in train_t]
        test = [i for i, r in enumerate(pool) if r["ticker"] not in train_t]
        test = list(srng.permutation(test)[:N_TEST_MAX])

        pooled = np.concatenate([pool[i]["windows"] for i in train]).sum(1) / 2
        Zo = np.concatenate([pool[i]["oos_windows"] for i in train])
        Co = np.concatenate([np.repeat(pool[i]["features"][None, :], len(pool[i]["oos_windows"]), 0) for i in train])
        pooled_oos = Zo.sum(1) / 2
        model = DiffusionNull(cond_dim=Co.shape[1], steps=STEPS, hidden=ds.HIDDEN, seed=1000 + split)
        loss = model.fit(Zo, Co, iters=ITERS)
        null = model.sample(np.array([pool[i]["features"] for i in test]), DRAWS).sum(2) / 2
        print(f"split {split}: {len(train)} train / {len(test)} test events, {len(Zo):,} training windows, "
              f"final loss {loss[-min(500, len(loss)):].mean():.3f}, {time.time() - t0:.0f}s", flush=True)

        for shock in (0.0, SHOCK):
            for j, i in enumerate(test):
                r = pool[i]
                S = r["S"] + shock / (r["sigma"] * np.sqrt(ds.WINDOW))
                S_ewma = (r["S"] * r["sigma"] + shock / np.sqrt(ds.WINDOW)) / r["ewma_sigma"]
                p = {"gaussian": 2 * stats.norm.sf(abs(S)), "ewma": 2 * stats.norm.sf(abs(S_ewma)),
                     "student_t": two_sided_p(t_nulls[i], S), "pooled": two_sided_p(pooled, S),
                     "pooled_oos": two_sided_p(pooled_oos, S), "diffusion_oos": two_sided_p(null[j], S)}
                (rows if shock == 0.0 else power_rows).append({"split": split, "event": int(i), **p})

    pv, pw = pd.DataFrame(rows), pd.DataFrame(power_rows)
    OUT.mkdir(parents=True, exist_ok=True)

    per = []
    for (split, g), (_, gp) in zip(pv.groupby("split"), pw.groupby("split")):
        for nm in NULLS:
            row = {"split": split, "null": nm, "n": len(g), "ks_distance": stats.kstest(g[nm], "uniform").statistic,
                   "power_10pct_shock": (gp[nm] < 0.05).mean()}
            row.update({f"reject_{int(a * 100)}pct": (g[nm] < a).mean() for a in ALPHAS})
            per.append(row)
    per = pd.DataFrame(per)
    per.to_csv(OUT / "per_split.csv", index=False)

    summ = []
    tq = stats.t.ppf(0.975, max(SPLITS - 1, 1))
    for nm in NULLS:
        g = per[per.null == nm]
        row = {"null": nm, "splits": len(g)}
        for col in [f"reject_{int(a * 100)}pct" for a in ALPHAS] + ["ks_distance", "power_10pct_shock"]:
            m, s = g[col].mean(), g[col].std(ddof=1) if len(g) > 1 else 0.0
            row[col] = m
            row[col + "_lo"], row[col + "_hi"] = m - tq * s / np.sqrt(len(g)), m + tq * s / np.sqrt(len(g))
        for a in ALPHAS:
            k, n = int((pv[nm] < a).sum()), len(pv)
            row[f"wilson_{int(a * 100)}pct_lo"], row[f"wilson_{int(a * 100)}pct_hi"] = wilson(k, n)
        summ.append(row)
    summ = pd.DataFrame(summ)
    summ.to_csv(OUT / "summary.csv", index=False)

    # paired comparison: does the diffusion null differ from the pooled out-of-sample null?
    d = per.pivot(index="split", columns="null")
    diff = {c: (d[(c, "diffusion_oos")] - d[(c, "pooled_oos")]) for c in
            ["reject_1pct", "reject_5pct", "reject_10pct", "power_10pct_shock"]}
    paired = pd.DataFrame([{"measure": c, "mean_difference": v.mean(),
                            "t": v.mean() / (v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 and v.std(ddof=1) > 0 else np.nan}
                           for c, v in diff.items()])
    paired.to_csv(OUT / "paired_diffusion_vs_pooled.csv", index=False)

    meta = pd.DataFrame([{"splits": SPLITS, "pool_events": len(pool), "test_events_per_split": int(per.n.iloc[0]),
                          "iters": ITERS, "steps": STEPS, "draws": DRAWS, "t_draws": T_DRAWS, "quick": QUICK,
                          "minutes": (time.time() - t0) / 60}])
    meta.to_csv(OUT / "meta.csv", index=False)
    plot(per, OUT / "fig_null_robustness.png")

    pct = [f"reject_{int(a * 100)}pct" for a in ALPHAS] + ["power_10pct_shock"]
    show = summ[["null"] + [f"reject_{int(a * 100)}pct" for a in ALPHAS] + ["ks_distance", "power_10pct_shock"]].copy()
    show[pct] = show[pct] * 100
    per = per.copy()
    per[pct] = per[pct] * 100
    paired = paired.assign(mean_difference=paired.mean_difference * 100)
    show = show.rename(columns={c: c + " (%)" for c in pct})
    per = per.rename(columns={c: c + " (%)" for c in pct})
    report = "\n".join([
        "# Learned null: stability across splits and simple baselines\n",
        "Generated by `python diffusion_robustness.py`. Do not edit by hand.\n", md_table(meta.T.reset_index().rename(columns={"index": "item", 0: "value"})),
        "\n## Mean over splits\n", md_table(show, num=tuple(c for c in show.columns if c != "null")),
        "\n## Diffusion minus pooled out-of-sample, paired by split\n", md_table(paired, num=("mean_difference", "t")),
        "\n## Every split\n", md_table(per, num=tuple(c for c in per.columns if c not in ("split", "null", "n"))),
    ])
    (OUT / "robustness.md").write_text(report + "\n", encoding="utf-8")
    print(report)


def plot(per, fname):
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.9), sharey=False)
    for ax, a in zip(axes, ALPHAS):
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
    fig.suptitle(f"Share of no-news placebo events rejected, {per.split.nunique()} random splits (dashed: nominal level)",
                 x=0.01, ha="left", fontsize=10.5, color=INK)
    fig.tight_layout()
    fig.savefig(fname, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
