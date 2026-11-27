"""Volatility forecasting: HAR-RV (Corsi 2009) with optional exogenous regressors, expanding-window refits,
QLIKE/MSE losses, Diebold-Mariano tests and Kupiec interval-coverage tests."""
import math

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats


def har_regressors(r2):
    return pd.DataFrame({"d": r2, "w": r2.rolling(5).mean(), "m": r2.rolling(22).mean()})


def rv_target(r2, h):
    """Mean of r^2 over t+1..t+h, stored at row t."""
    return r2[::-1].rolling(h).mean()[::-1].shift(-1).rename(f"rv{h}")


def expanding_forecast(y, X, h, first_oos, refit_every=21, floor_frac=0.01):
    """Refit OLS (y ~ 1 + X) every `refit_every` rows from `first_oos`, using rows s <= i-h only
    (targets fully known at i). Forecast rows i..i+refit_every-1 with those coefficients."""
    data = pd.concat([y, X], axis=1)
    idx = data.index
    start = idx.get_indexer([pd.Timestamp(first_oos)], method="bfill")[0]
    f = pd.Series(np.nan, index=idx)
    coefs = []
    Xv = np.c_[np.ones(len(X)), X.values]
    for i in range(start, len(idx), refit_every):
        train = data.iloc[: max(0, i - h + 1)].dropna()
        if len(train) < 500:
            continue
        A = np.c_[np.ones(len(train)), train.iloc[:, 1:].values]
        beta, *_ = np.linalg.lstsq(A, train.iloc[:, 0].values, rcond=None)
        floor = floor_frac * train.iloc[:, 0].mean()
        j = min(i + refit_every, len(idx))
        f.iloc[i:j] = np.maximum(Xv[i:j] @ beta, floor)
        coefs.append({"date": str(idx[i].date()), **{f"b{k}": float(b) for k, b in enumerate(beta)}})
    return f, coefs


def qlike(y, f):
    x = y / f
    return x - np.log(x) - 1


def dm_test(loss_base, loss_alt, h):
    """One-sided Diebold-Mariano: positive mean of (base - alt) means the alternative is better."""
    d = (loss_base - loss_alt).dropna()
    m = sm.OLS(d.values, np.ones(len(d))).fit(cov_type="HAC", cov_kwds={"maxlags": max(1, h)})
    t = float(m.tvalues[0])
    return {"n": int(len(d)), "mean_diff": float(d.mean()), "dm_t": t, "p_one_sided": float(1 - stats.norm.cdf(t))}


def kupiec(violations, n, p):
    x = int(violations)
    if n == 0:
        return {"n": 0}
    phat = x / n
    ll0 = (n - x) * math.log(1 - p) + x * math.log(p)
    ll1 = ((n - x) * math.log(1 - phat) if x < n else 0) + (x * math.log(phat) if x > 0 else 0)
    lr = -2 * (ll0 - ll1)
    return {"n": n, "violations": x, "rate": phat, "expected": p, "lr": lr, "p": float(1 - stats.chi2.cdf(lr, 1))}


def expanding_forecast_log(y, X, h, first_oos, refit_every=21, eps=1e-8):
    """Log-HAR: OLS of log(y) on log(X), all floored at eps; forecast exp(fit + 0.5 * residual variance).
    Same timing rules as expanding_forecast: rows s <= i-h only."""
    ly = np.log(np.maximum(y, eps))
    lX = np.log(np.maximum(X, eps))
    data = pd.concat([ly, lX], axis=1)
    idx = data.index
    start = idx.get_indexer([pd.Timestamp(first_oos)], method="bfill")[0]
    f = pd.Series(np.nan, index=idx)
    Xv = np.c_[np.ones(len(lX)), lX.values]
    for i in range(start, len(idx), refit_every):
        train = data.iloc[: max(0, i - h + 1)].dropna()
        if len(train) < 500:
            continue
        A = np.c_[np.ones(len(train)), train.iloc[:, 1:].values]
        beta, *_ = np.linalg.lstsq(A, train.iloc[:, 0].values, rcond=None)
        s2 = float(np.var(train.iloc[:, 0].values - A @ beta, ddof=A.shape[1]))
        j = min(i + refit_every, len(idx))
        f.iloc[i:j] = np.exp(Xv[i:j] @ beta + 0.5 * s2)
    return f
