"""Market-physics diagnostics (stylized facts of returns).

- Fat tails: excess kurtosis, Jarque-Bera, Hill tail index of |returns|.
- Volatility clustering: ACF of returns vs absolute returns; Ljung-Box on r and r^2.
- Long memory: detrended fluctuation analysis (DFA) Hurst exponent.
- Aggregational Gaussianity: kurtosis of non-overlapping k-day returns.
- Mean reversion: AR(1) half-life (discrete Ornstein-Uhlenbeck).
"""
import math

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.stattools import acf


def hill_tail_index(r, tail_frac=0.025):
    x = np.sort(np.abs(np.asarray(pd.Series(r).dropna())))[::-1]
    k = max(10, int(tail_frac * len(x)))
    alpha = 1.0 / np.mean(np.log(x[:k] / x[k]))
    se = alpha / math.sqrt(k)
    return {"k": k, "alpha": float(alpha), "ci_lo": float(alpha - 1.96 * se), "ci_hi": float(alpha + 1.96 * se)}


def dfa_hurst(x, min_win=10, n_wins=20):
    x = np.asarray(pd.Series(x).dropna(), float)
    y = np.cumsum(x - x.mean())
    N = len(y)
    wins = np.unique(np.logspace(math.log10(min_win), math.log10(N // 10), n_wins).astype(int))
    F = []
    for w in wins:
        nseg = N // w
        segs = y[: nseg * w].reshape(nseg, w)
        t = np.arange(w)
        A = np.vstack([t, np.ones(w)]).T
        coef, *_ = np.linalg.lstsq(A, segs.T, rcond=None)
        fit = (A @ coef).T
        F.append(math.sqrt(np.mean((segs - fit) ** 2)))
    slope, intercept = np.polyfit(np.log(wins), np.log(F), 1)
    return {"hurst": float(slope), "windows": [int(w) for w in wins]}


def stylized_facts(logret, label):
    r = pd.Series(logret).dropna()
    jb = stats.jarque_bera(r)
    acf_r = acf(r, nlags=100, fft=True)
    acf_abs = acf(r.abs(), nlags=100, fft=True)
    lb_r = acorr_ljungbox(r, lags=[10, 20], return_df=True)
    lb_r2 = acorr_ljungbox(r ** 2, lags=[10, 20], return_df=True)
    agg = {}
    for k in [1, 5, 20, 60]:
        s = r.groupby(np.arange(len(r)) // k).sum() if k > 1 else r
        agg[str(k)] = float(stats.kurtosis(s))
    band = 1.96 / math.sqrt(len(r))
    return {
        "series": label, "n": int(len(r)),
        "ann_vol": float(r.std() * math.sqrt(252)), "skew": float(stats.skew(r)),
        "excess_kurtosis": float(stats.kurtosis(r)), "jb_stat": float(jb.statistic), "jb_p": float(jb.pvalue),
        "hill": hill_tail_index(r),
        "acf_r_lag1": float(acf_r[1]), "acf_abs_lag1": float(acf_abs[1]), "acf_abs_lag50": float(acf_abs[50]),
        "acf_abs_lag100": float(acf_abs[100]),
        "share_acf_r_outside_band_1_100": float((np.abs(acf_r[1:]) > band).mean()),
        "share_acf_abs_outside_band_1_100": float((np.abs(acf_abs[1:]) > band).mean()),
        "acf_band": float(band),
        "ljungbox_r_p_lag20": float(lb_r["lb_pvalue"].iloc[-1]), "ljungbox_r2_p_lag20": float(lb_r2["lb_pvalue"].iloc[-1]),
        "hurst_r": dfa_hurst(r)["hurst"], "hurst_abs_r": dfa_hurst(r.abs())["hurst"],
        "kurtosis_by_horizon": agg,
        "acf_r": [float(v) for v in acf_r[1:]], "acf_abs": [float(v) for v in acf_abs[1:]],
    }


def ar1_half_life(x):
    x = pd.Series(x).dropna()
    y, ylag = x.values[1:], x.values[:-1]
    phi = np.polyfit(ylag, y, 1)[0]
    return {"phi": float(phi), "half_life_days": float(-math.log(2) / math.log(phi)) if 0 < phi < 1 else float("inf")}
