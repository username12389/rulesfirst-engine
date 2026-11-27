"""Econometrics: stationarity, HAC predictive regressions, block bootstrap, FDR,
expanding-window out-of-sample forecasts (R2_OOS, Clark-West), Granger both ways, cointegration."""
import math
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.tsa.api import VAR
from statsmodels.tsa.stattools import adfuller, kpss, coint

warnings.filterwarnings("ignore")


def stationarity(x):
    x = pd.Series(x).dropna()
    adf = adfuller(x, autolag="AIC")
    kp = kpss(x, regression="c", nlags="auto")
    return {"n": int(len(x)), "adf_stat": float(adf[0]), "adf_p": float(adf[1]),
            "kpss_stat": float(kp[0]), "kpss_p": float(kp[1]),
            "verdict": "stationary" if (adf[1] < 0.05 and kp[1] > 0.05) else
                       ("non-stationary" if (adf[1] >= 0.05 and kp[1] <= 0.05) else "mixed")}


def hac_ols(y, x, lags):
    d = pd.concat([y, x], axis=1).dropna()
    yy, xx = d.iloc[:, 0].values, sm.add_constant(d.iloc[:, 1].values)
    m = sm.OLS(yy, xx).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    b, se = float(m.params[1]), float(m.bse[1])
    return {"n": int(len(d)), "beta": b, "se": se, "t": b / se, "p": float(m.pvalues[1]),
            "ci_lo": b - 1.96 * se, "ci_hi": b + 1.96 * se, "r2": float(m.rsquared),
            "beta_per_sd_bps": b * float(d.iloc[:, 1].std()) * 1e4}


def block_bootstrap_beta(y, x, block, n_draws=2000, seed=7):
    d = pd.concat([y, x], axis=1).dropna().values
    n = len(d)
    rng = np.random.default_rng(seed)
    nb = int(math.ceil(n / block))
    betas = np.empty(n_draws)
    for i in range(n_draws):
        starts = rng.integers(0, n, nb)
        idx = (starts[:, None] + np.arange(block)[None, :]).ravel()[:n] % n
        s = d[idx]
        xc = s[:, 1] - s[:, 1].mean()
        betas[i] = (xc * (s[:, 0] - s[:, 0].mean())).sum() / (xc ** 2).sum()
    return float(np.percentile(betas, 2.5)), float(np.percentile(betas, 97.5))


def bh_fdr(pvals, q=0.10):
    p = np.asarray(pvals, float)
    m = len(p)
    order = np.argsort(p)
    ranked = p[order] * m / (np.arange(m) + 1)
    adj = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(m)
    out[order] = np.minimum(adj, 1.0)
    return out, out <= q


def expanding_forecasts(y, x, h, min_train=756):
    """At row i, fit y ~ a + b x on rows s <= i-1-h (targets fully known), forecast a + b x_i.
    Also returns the expanding historical-mean forecast. Closed form via cumulative sums."""
    yv, xv = y.values.astype(float), x.values.astype(float)
    ok = ~(np.isnan(yv) | np.isnan(xv))
    yz, xz = np.where(ok, yv, 0), np.where(ok, xv, 0)
    c = lambda a: np.concatenate([[0.0], np.cumsum(a)])
    n_, sx, sy, sxy, sxx = c(ok.astype(float)), c(xz), c(yz), c(xz * yz), c(xz * xz)
    N = len(yv)
    f_model = np.full(N, np.nan)
    f_mean = np.full(N, np.nan)
    for i in range(N):
        j = i - h          # rows 0..i-1-h  -> cumulative index i-h
        if j <= 0 or np.isnan(xv[i]):
            continue
        n = n_[j]
        if n < min_train:
            continue
        den = n * sxx[j] - sx[j] ** 2
        b = (n * sxy[j] - sx[j] * sy[j]) / den
        a = (sy[j] - b * sx[j]) / n
        f_model[i] = a + b * xv[i]
        f_mean[i] = sy[j] / n
    return pd.Series(f_model, y.index), pd.Series(f_mean, y.index)


def oos_eval(y, f_model, f_mean, h):
    d = pd.concat([y, f_model, f_mean], axis=1).dropna()
    d.columns = ["y", "fm", "f0"]
    e1, e0 = d.y - d.fm, d.y - d.f0
    r2 = 1 - (e1 ** 2).sum() / (e0 ** 2).sum()
    cw = e0 ** 2 - (e1 ** 2 - (d.f0 - d.fm) ** 2)
    m = sm.OLS(cw.values, np.ones(len(cw))).fit(cov_type="HAC", cov_kwds={"maxlags": max(5, 2 * h)})
    t = float(m.tvalues[0])
    return {"n_oos": int(len(d)), "r2_oos": float(r2), "cw_t": t, "cw_p_one_sided": float(1 - stats.norm.cdf(t)),
            "sign_hit_rate": float(((d.fm > 0) == (d.y > 0)).mean())}


def granger_both(a, b, names, maxlag=20, sens=(1, 2, 5, 10, 20)):
    d = pd.concat([a, b], axis=1).dropna()
    d.columns = names
    sel = VAR(d).select_order(maxlag)
    lag = max(1, int(sel.bic))
    out = {"n": int(len(d)), "bic_lag": lag, "aic_lag": int(sel.aic), "tests": []}
    for L in sorted(set(list(sens) + [lag])):
        res = VAR(d).fit(L)
        for caused, causing in [(names[0], names[1]), (names[1], names[0])]:
            g = res.test_causality(caused, [causing], kind="f")
            out["tests"].append({"lag": L, "direction": f"{causing} -> {caused}",
                                 "F": float(g.test_statistic), "p": float(g.pvalue)})
    return out


def engle_granger(a, b):
    d = pd.concat([a, b], axis=1).dropna()
    t, p, _ = coint(d.iloc[:, 0], d.iloc[:, 1])
    return {"n": int(len(d)), "eg_t": float(t), "eg_p": float(p)}
