"""Low-rank normal-return models for event studies.

A market model explains a stock's normal return with one observed factor (XBI). Biotech
returns share more structure than one index captures, so here the normal return is fitted
on the top-k principal components of the cross-section of drug-developer returns, estimated
over the same window as the market model:

    1. Universe: every other stock in the panel with complete returns over the event's
       estimation and event windows, excluding stocks with their own FDA decision inside the
       event window (their news would leak into the factors).
    2. Standardise each stock with its estimation-window mean and volatility, and take the
       singular value decomposition of the estimation block. The leading right singular
       vectors are the loadings; projecting every day's standardised cross-section on them
       gives k factor returns for the whole window, event window included.
    3. Regress the event stock on an intercept and the first k factors over the estimation
       window; abnormal return = actual minus fitted, as in the market model.

The event stock never enters its own factors, so its announcement cannot be absorbed.
`fit_event_models` returns, for each model, the abnormal returns, the residual volatility
and the mean squared error on a held-out window between estimation and event windows,
which is how the number of factors is chosen without looking at event returns.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

EST = (-250, -30)
HOLDOUT = (-29, -11)
EVT = (-10, 20)
MIN_EST_DAYS = 120
MIN_UNIVERSE = 20


def _ols(y: np.ndarray, X: np.ndarray):
    """Least squares with an intercept column already in X. Returns (coef, residual sd)."""
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ coef
    dof = max(len(y) - X.shape[1], 1)
    return coef, float(np.sqrt(resid @ resid / dof))


def fit_event_models(R: np.ndarray, col: int, pos0: int, ks: list[int], market: np.ndarray,
                     exclude: set[int] | frozenset = frozenset()) -> dict | None:
    """Abnormal returns for one event under several normal-return models.

    R       returns, days x stocks, on the market's trading calendar (NaN where missing)
    col     the event stock's column; pos0 its day-0 row
    ks      numbers of principal components to try
    market  the benchmark's returns on the same rows (for the market model)
    exclude columns to keep out of the factor universe (other stocks with news)

    Returns {"models": {name: {"ar", "sigma", "holdout_mse", "r2"}}, "spectrum", "n_universe"}
    or None if the stock lacks the history or the universe is too small. Model names:
    "mean" (constant only), "market" (XBI), and "pca{k}".
    """
    lo, hi = pos0 + EST[0], pos0 + EVT[1]
    if lo < 0 or hi >= R.shape[0]:
        return None
    rows = np.arange(lo, hi + 1)
    rel = rows - pos0
    est = (rel >= EST[0]) & (rel <= EST[1])
    hold = (rel >= HOLDOUT[0]) & (rel <= HOLDOUT[1])
    evt = rel >= EVT[0]

    y = R[rows, col]
    fit_rows = est & ~np.isnan(y)
    if fit_rows.sum() < MIN_EST_DAYS:
        return None

    block = R[rows]
    keep = ~np.isnan(block).any(axis=0)
    keep[col] = False
    for c in exclude:
        keep[c] = False
    cols = np.flatnonzero(keep)
    cols = cols[block[est][:, cols].std(axis=0) > 0]
    if len(cols) < MIN_UNIVERSE:
        return None

    X = block[:, cols]
    mu, sdv = X[est].mean(axis=0), X[est].std(axis=0)
    Z = (X - mu) / sdv
    _, s, vt = np.linalg.svd(Z[est], full_matrices=False)
    kmax = min(max(ks), len(cols), int(est.sum()) - 2)
    F = Z @ vt[:kmax].T / np.sqrt(len(cols))  # factor returns for every row of the window

    designs = {"mean": np.ones((len(rows), 1)),
               "market": np.column_stack([np.ones(len(rows)), market[rows]])}
    for k in ks:
        if k <= kmax:
            designs[f"pca{k}"] = np.column_stack([np.ones(len(rows)), F[:, :k]])

    models = {}
    total = float(np.var(y[fit_rows]))
    for name, D in designs.items():
        if np.isnan(D[fit_rows]).any():
            continue
        coef, sigma = _ols(y[fit_rows], D[fit_rows])
        resid = y - D @ coef
        if not np.isfinite(sigma) or sigma == 0:
            continue
        h = resid[hold]
        h = h[~np.isnan(h)]
        models[name] = {
            "ar": pd.Series(resid[evt], index=rel[evt]),
            "sigma": sigma,
            "holdout_mse": float(np.mean(h ** 2)) if len(h) >= 10 else np.nan,
            "r2": 1 - float(np.var(resid[fit_rows])) / total if total > 0 else np.nan,
        }
    share = s ** 2 / np.sum(s ** 2)
    return {"models": models, "spectrum": share[:max(ks)], "n_universe": len(cols)}
