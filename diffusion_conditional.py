"""Does the diffusion null earn its conditioning? Calibration within groups of stocks.

    python diffusion_conditional.py           (after run.py; needs PyTorch; about 1 hour on a laptop CPU)
    python diffusion_conditional.py --quick   (a two-minute smoke test with tiny settings)
    python diffusion_conditional.py --plot    (redraw the figure from saved results)

diffusion_robustness.py shows that, averaged over all held-out stocks, the out-of-sample diffusion
null and the pooled empirical null are equally calibrated. The pooled null ignores which stock it
is testing; the diffusion model is told the stock's volatility, skewness and kurtosis. If that
conditioning is worth anything, it should show up within groups of stocks: a null that is right on
average can still over-reject for fat-tailed stocks and under-reject for thin-tailed ones.

Design, fixed before results were seen:
  - the same pool of placebo events, the same Student t nulls and the same 5 random splits as
    diffusion_robustness.py (same seeds, so the overall rates reproduce that run);
  - groups: terciles of estimation-window volatility and terciles of residual kurtosis, with cut
    points from the whole pool;
  - nulls: gaussian, student_t, pooled_oos, diffusion_oos, and one simple conditional baseline,
    knn_oos: the pooled out-of-sample windows of the K = 100 training events nearest to the test
    event in standardised feature space (the same three features the diffusion model sees);
  - measures: rejection rate at 1/5/10% per group (events pooled over splits, Wilson interval),
    and the worst-group error: the largest |rate - nominal| over the six groups, per split.

Writes output/diffusion_conditional/*.csv, a markdown summary and one figure.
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

import diffusion_robustness as dr
import diffusion_study as ds
from run import INK, MUTED, _style, load_panel, md_table
from src.diffusion_null import DiffusionNull, two_sided_p

ROOT = Path(__file__).parent
QUICK = dr.QUICK
OUT = ROOT / "output" / ("diffusion_conditional_quick" if QUICK else "diffusion_conditional")
K_NN = 20 if QUICK else 100
NULLS = ["gaussian", "student_t", "pooled_oos", "knn_oos", "diffusion_oos"]
NAMES = {"gaussian": "Gaussian", "student_t": "Student t, per stock", "pooled_oos": "Pooled, out of sample",
         "knn_oos": f"Nearest {K_NN} stocks, out of sample", "diffusion_oos": "Diffusion, out of sample"}
COLS = {"gaussian": "#e34948", "student_t": "#7a5cc4", "pooled_oos": "#8a5a00", "knn_oos": "#2a9d8f",
        "diffusion_oos": dr.COLS["diffusion_oos"]}
GROUPS = [("vol", 0, "Volatility"), ("kurt", 2, "Kurtosis")]
TERC = ["low", "mid", "high"]


def main():
    t0 = time.time()
    rng = np.random.default_rng(100)  # identical to diffusion_robustness.py
    events = pd.read_csv(ROOT / "data" / "events.csv", parse_dates=["event_date"])
    rets, _ = load_panel(events)
    cal = rets["XBI"].dropna().index
    market = rets["XBI"]
    events["pos0"] = cal.searchsorted(events.event_date)
    own_rows = {t: g.pos0.to_numpy() for t, g in events.groupby("ticker")}
    res = pd.read_csv(ROOT / "output" / "results_by_event.csv", parse_dates=["event_date"])
    ok = res[(res.status == "ok") & res.outcome.isin(["approval", "crl"])]
    tickers = sorted(t for t in set(ok[~ok.large_pharma].ticker) if t in rets and rets[t].notna().sum() > 300)

    pool = dr.build_pool(rets, market, cal, tickers, own_rows, rng)
    t_nulls = [dr.t_null(r["z_clean"], rng) for r in pool]
    F = np.array([r["features"] for r in pool])
    mu, sd = F.mean(0), F.std(0)
    Fz = (F - mu) / sd
    cuts = {g: np.quantile(F[:, col], [1 / 3, 2 / 3]) for g, col, _ in GROUPS}
    print(f"pool of {len(pool)} events, t nulls fitted, {time.time() - t0:.0f}s", flush=True)

    rows = []
    for split in range(dr.SPLITS):
        srng = np.random.default_rng(1000 + split)
        perm = srng.permutation(len(tickers))
        train_t = {tickers[i] for i in perm[: len(tickers) // 2]}
        train = [i for i, r in enumerate(pool) if r["ticker"] in train_t]
        test = [i for i, r in enumerate(pool) if r["ticker"] not in train_t]
        test = list(srng.permutation(test)[:dr.N_TEST_MAX])

        oos_sums = [pool[i]["oos_windows"].sum(1) / 2 for i in train]
        pooled_oos = np.concatenate(oos_sums)
        Zo = np.concatenate([pool[i]["oos_windows"] for i in train])
        Co = np.concatenate([np.repeat(pool[i]["features"][None, :], len(pool[i]["oos_windows"]), 0) for i in train])
        model = DiffusionNull(cond_dim=Co.shape[1], steps=dr.STEPS, hidden=ds.HIDDEN, seed=1000 + split)
        model.fit(Zo, Co, iters=dr.ITERS)
        null = model.sample(np.array([pool[i]["features"] for i in test]), dr.DRAWS).sum(2) / 2
        Ftr = Fz[train]
        print(f"split {split}: trained, {time.time() - t0:.0f}s", flush=True)

        for j, i in enumerate(test):
            r = pool[i]
            S = r["S"]
            near = np.argsort(((Ftr - Fz[i]) ** 2).sum(1))[:K_NN]
            knn = np.concatenate([oos_sums[k] for k in near])
            rows.append({"split": split, "event": int(i),
                         "vol": TERC[int(np.digitize(F[i, 0], cuts["vol"]))],
                         "kurt": TERC[int(np.digitize(F[i, 2], cuts["kurt"]))],
                         "gaussian": 2 * stats.norm.sf(abs(S)), "student_t": two_sided_p(t_nulls[i], S),
                         "pooled_oos": two_sided_p(pooled_oos, S), "knn_oos": two_sided_p(knn, S),
                         "diffusion_oos": two_sided_p(null[j], S)})

    pv = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    pv.to_csv(OUT / "pvalues.csv", index=False)

    grp = []
    for g, _, label in GROUPS:
        for lev in TERC:
            sub = pv[pv[g] == lev]
            for nm in NULLS:
                row = {"grouping": label, "group": lev, "null": nm, "n": len(sub)}
                for a in dr.ALPHAS:
                    k = int((sub[nm] < a).sum())
                    row[f"reject_{int(a * 100)}pct"] = k / len(sub)
                    row[f"reject_{int(a * 100)}pct_lo"], row[f"reject_{int(a * 100)}pct_hi"] = dr.wilson(k, len(sub))
                grp.append(row)
    grp = pd.DataFrame(grp)
    grp.to_csv(OUT / "by_group.csv", index=False)

    # worst-group error per split, then mean and 95% interval over splits
    worst = []
    for split, gs in pv.groupby("split"):
        for nm in NULLS:
            row = {"split": split, "null": nm}
            for a in dr.ALPHAS:
                errs = [abs((gs[gs[g] == lev][nm] < a).mean() - a) for g, _, _ in GROUPS for lev in TERC]
                row[f"worst_{int(a * 100)}pct"] = max(errs)
            worst.append(row)
    worst = pd.DataFrame(worst)
    tq = stats.t.ppf(0.975, max(dr.SPLITS - 1, 1))
    wsum = []
    for nm in NULLS:
        w = worst[worst.null == nm]
        row = {"null": nm}
        for a in dr.ALPHAS:
            c = f"worst_{int(a * 100)}pct"
            m, s = w[c].mean(), (w[c].std(ddof=1) if len(w) > 1 else 0.0)
            row[c], row[c + "_lo"], row[c + "_hi"] = m, m - tq * s / np.sqrt(len(w)), m + tq * s / np.sqrt(len(w))
        wsum.append(row)
    wsum = pd.DataFrame(wsum)
    wsum.to_csv(OUT / "worst_group.csv", index=False)

    # paired: diffusion minus each alternative, worst-group error at 5%, by split
    piv = worst.pivot(index="split", columns="null")
    paired = []
    for other in ["pooled_oos", "knn_oos"]:
        for a in dr.ALPHAS:
            c = f"worst_{int(a * 100)}pct"
            v = piv[(c, "diffusion_oos")] - piv[(c, other)]
            sdv = v.std(ddof=1) if len(v) > 1 else np.nan
            paired.append({"versus": other, "measure": c, "mean_difference": v.mean(),
                           "t": v.mean() / (sdv / np.sqrt(len(v))) if sdv and sdv > 0 else np.nan})
    paired = pd.DataFrame(paired)
    paired.to_csv(OUT / "paired.csv", index=False)

    overall = pd.DataFrame([{"null": nm, **{f"reject_{int(a * 100)}pct": (pv[nm] < a).mean() for a in dr.ALPHAS}}
                            for nm in NULLS])
    overall.to_csv(OUT / "overall.csv", index=False)
    meta = pd.DataFrame([{"splits": dr.SPLITS, "pool_events": len(pool), "test_events": len(pv), "k_nn": K_NN,
                          "vol_cuts": " / ".join(f"{np.exp(c) * 100:.2f}%" for c in cuts["vol"]),
                          "log_kurt_cuts": " / ".join(f"{c:.2f}" for c in cuts["kurt"]),
                          "quick": QUICK, "minutes": (time.time() - t0) / 60}])
    meta.to_csv(OUT / "meta.csv", index=False)
    plot(grp, OUT / "fig_null_conditional.png")

    show = grp[["grouping", "group", "null", "n"] + [f"reject_{int(a * 100)}pct" for a in dr.ALPHAS]].copy()
    rc = [f"reject_{int(a * 100)}pct" for a in dr.ALPHAS]
    show[rc] = show[rc] * 100
    ws = wsum[["null"] + [f"worst_{int(a * 100)}pct" for a in dr.ALPHAS]].copy()
    ws.iloc[:, 1:] = ws.iloc[:, 1:] * 100
    ov = overall.copy()
    ov[rc] = ov[rc] * 100
    report = "\n".join([
        "# Learned null: calibration within groups of stocks\n",
        "Generated by `python diffusion_conditional.py`. Do not edit by hand. Rates in %.\n",
        md_table(meta.T.reset_index().rename(columns={"index": "item", 0: "value"})),
        "\n## Overall (all test events, all splits)\n", md_table(ov, num=tuple(rc)),
        "\n## Worst-group error: largest |rate - nominal| over the six groups (mean over splits, points)\n",
        md_table(ws, num=tuple(ws.columns[1:])),
        "\n## Diffusion minus alternative, worst-group error, paired by split (fractions)\n",
        md_table(paired, num=("mean_difference", "t")),
        "\n## By group\n", md_table(show, num=tuple(rc)),
    ])
    (OUT / "conditional.md").write_text(report + "\n", encoding="utf-8")
    print(report)


def plot(grp, fname):
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.6), sharey=True)
    for ax, (_, _, label) in zip(axes, GROUPS):
        g = grp[(grp.grouping == label)]
        for k, nm in enumerate(NULLS):
            s = g[g.null == nm].set_index("group").loc[TERC]
            x = np.arange(3) + (k - 2) * 0.14
            ax.errorbar(x, s.reject_5pct * 100, yerr=[(s.reject_5pct - s.reject_5pct_lo) * 100,
                                                       (s.reject_5pct_hi - s.reject_5pct) * 100],
                        fmt="o", ms=4, color=COLS[nm], lw=1, capsize=0, label=NAMES[nm])
        ax.axhline(5, color=INK, lw=0.9, ls="--")
        ax.set_xticks(range(3), [f"{t} {label.lower()}" for t in TERC], fontsize=9)
        ax.set_title(f"By {label.lower()} tercile", loc="left", fontsize=10, color=INK)
        _style(ax)
    axes[0].set_ylabel("Rejected at the 5% level (%)", color=MUTED)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=8, loc="lower center", ncol=len(NULLS))
    fig.suptitle("Share of no-news placebo events rejected at 5%, within groups of held-out stocks "
                 "(95% interval; dashed: nominal)", x=0.01, ha="left", fontsize=10.5, color=INK)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(fname, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    if "--plot" in sys.argv:  # redraw the figure from saved results
        plot(pd.read_csv(OUT / "by_group.csv"), OUT / "fig_null_conditional.png")
    else:
        main()
