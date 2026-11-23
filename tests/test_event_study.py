"""Checks that the event-study maths recovers effects planted in simulated data.

    python -m pytest tests            (or)   python tests/test_event_study.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.event_study import (car, kolari_pynnonen, ols_cluster, overlap_correlation,  # noqa: E402
                             run_event, scar, summarize)


def _simulate(seed, beta=1.3, jump=0.0, n=400, event_pos=320):
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2020-01-01", periods=n)
    market = pd.Series(rng.normal(0.0004, 0.015, n), index=days)
    stock = 0.0002 + beta * market + pd.Series(rng.normal(0, 0.03, n), index=days)
    stock.iloc[event_pos] += jump
    return stock, market, days[event_pos]


def test_recovers_beta_and_planted_jump():
    stock, market, day = _simulate(1, beta=1.3, jump=-0.40)
    res = run_event(stock, market, day)
    assert abs(res.beta - 1.3) < 0.3
    assert res.day0 == day
    assert abs(res.ar[0] - (-0.40)) < 0.09          # jump lands on day 0
    assert abs(car(res.ar, (0, 3)) - (-0.40)) < 0.15
    assert abs(car(res.ar, (-10, -1))) < 0.25       # nothing planted before the event


def test_day0_rolls_forward_from_a_weekend():
    stock, market, day = _simulate(2)
    monday = day + pd.offsets.Week(weekday=0)
    saturday = monday - pd.Timedelta(days=2)
    assert run_event(stock, market, saturday).day0 == monday


def test_market_adjusted_model_uses_beta_one():
    stock, market, day = _simulate(3)
    res = run_event(stock, market, day, model="adjusted")
    assert (res.alpha, res.beta) == (0.0, 1.0)


def test_too_little_history_returns_none():
    stock, market, _ = _simulate(4)
    assert run_event(stock, market, stock.index[50]) is None


def test_car_is_nan_when_window_incomplete():
    ar = pd.Series([0.01, 0.02], index=[0, 1])
    assert car(ar, (0, 1)) == 0.03
    assert np.isnan(car(ar, (0, 3)))


def test_no_effect_is_not_rejected_and_real_effect_is():
    null, real = [], []
    for seed in range(60):
        for jump, bucket in ((0.0, null), (-0.10, real)):
            stock, market, day = _simulate(100 + seed, jump=jump)
            res = run_event(stock, market, day)
            c = car(res.ar, (0, 3))
            bucket.append((c, scar(c, res.sigma, (0, 3))))
    null, real = pd.DataFrame(null), pd.DataFrame(real)
    s0, s1 = summarize(null[0], null[1]), summarize(real[0], real[1])
    assert abs(s0["t_stat"]) < 2.6 and abs(s0["bmp_z"]) < 2.6
    assert s1["t_stat"] < -5 and s1["bmp_z"] < -5
    assert s1["ci95_low"] < -0.10 < s1["ci95_high"]


def test_clustered_ols_recovers_slope():
    rng = np.random.default_rng(7)
    x = pd.Series(rng.normal(size=300))
    y = 0.5 + 2.0 * x + pd.Series(rng.normal(0, 0.5, 300))
    out = ols_cluster(y, pd.DataFrame({"x": x}), pd.Series(np.arange(300) // 3))
    assert abs(out.loc["x", "coef"] - 2.0) < 0.1 and out.loc["x", "p"] < 0.001


def test_kolari_pynnonen_shrinks_z_only_when_events_cluster():
    rng = np.random.default_rng(11)
    days = pd.bdate_range("2020-01-01", periods=600)
    common = pd.Series(rng.normal(0, 0.02, len(days)), index=days)   # a shock all stocks share
    market = pd.Series(rng.normal(0, 0.01, len(days)), index=days)

    def events(dates):
        out = []
        for k, d in enumerate(dates):
            stock = market + common + pd.Series(rng.normal(0, 0.01, len(days)), index=days)
            r = run_event(stock, market, d)
            out.append({"day0": r.day0, "resid": r.est_resid, "sigma": r.sigma})
        return out

    same_day = events([days[400]] * 20)                       # all on one date: highly correlated
    spread = events([days[300 + 12 * k] for k in range(20)])   # windows never overlap
    rho_same, pairs_same = overlap_correlation(same_day, (0, 3), days)
    rho_spread, pairs_spread = overlap_correlation(spread, (0, 3), days)
    assert rho_same > 0.5 and pairs_same == 190
    assert rho_spread == 0.0 and pairs_spread == 0
    z_same, _ = kolari_pynnonen(5.0, 20, rho_same)
    assert abs(z_same) < 2.0                                   # correlation removes most of the evidence
    assert kolari_pynnonen(5.0, 20, 0.0)[0] == 5.0             # no correlation, no change


def test_pca_factor_model_recovers_planted_structure():
    from src.factor_models import fit_event_models
    rng = np.random.default_rng(3)
    T, N, k = 600, 150, 3
    F = rng.normal(0, 0.02, (T, k))
    B = rng.normal(0, 1, (N, k))
    R = F @ B.T + rng.normal(0, 0.01, (T, N))   # three common factors + 1% idiosyncratic noise
    market = F[:, 0] * 0.5 + rng.normal(0, 0.005, T)
    R[400, 0] += 0.30                            # the event: +30% on day 0 for stock 0
    out = fit_event_models(R, 0, 400, [1, 3, 10], market, exclude={5})
    m = out["models"]
    assert out["n_universe"] == N - 2           # the event stock and the excluded stock are left out
    assert abs(m["pca3"]["sigma"] - 0.01) < 0.002            # residual = the idiosyncratic noise
    assert m["pca3"]["sigma"] < m["pca1"]["sigma"] < m["mean"]["sigma"]
    assert abs(m["pca3"]["ar"][0] - 0.30) < 0.04             # the jump is not absorbed into the factors
    assert out["spectrum"][:3].sum() > 0.8 and out["spectrum"][3] < 0.02   # 3 big components, then noise
    R[100:450, 7] = np.nan                       # a stock with missing data drops out of the universe
    assert fit_event_models(R, 0, 400, [3], market)["n_universe"] == N - 2


if __name__ == "__main__":
    tests = [f for name, f in sorted(globals().items()) if name.startswith("test_")]
    for f in tests:
        f()
        print("ok  ", f.__name__)
    print(f"{len(tests)} tests passed")
