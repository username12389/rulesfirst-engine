"""Probabilistic and deflated Sharpe ratios (Bailey and Lopez de Prado, 2012 and 2014).
All Sharpe ratios here are per period (not annualised); kurtosis is raw (3 for a normal distribution)."""
import math

import numpy as np
from scipy import stats

EULER_GAMMA = 0.5772156649015329


def probabilistic_sharpe(sr, sr_benchmark, n_obs, skew=0.0, kurt=3.0):
    """Probability that the true Sharpe ratio exceeds sr_benchmark, given an observed sr over n_obs periods."""
    denom = math.sqrt(max(1e-12, 1 - skew * sr + (kurt - 1) / 4 * sr ** 2))
    return float(stats.norm.cdf((sr - sr_benchmark) * math.sqrt(n_obs - 1) / denom))


def expected_max_sharpe(n_trials, var_trials):
    """Expected maximum Sharpe ratio among n_trials independent strategies with zero true Sharpe."""
    if n_trials <= 1:
        return 0.0
    z1 = stats.norm.ppf(1 - 1 / n_trials)
    z2 = stats.norm.ppf(1 - 1 / (n_trials * math.e))
    return float(math.sqrt(var_trials) * ((1 - EULER_GAMMA) * z1 + EULER_GAMMA * z2))


def deflated_sharpe(sr, n_obs, n_trials, var_trials, skew=0.0, kurt=3.0):
    """Probabilistic Sharpe ratio against the best Sharpe expected from n_trials tries by luck alone."""
    return probabilistic_sharpe(sr, expected_max_sharpe(n_trials, var_trials), n_obs, skew, kurt)


def from_returns(returns, n_trials, var_trials):
    """Deflated Sharpe ratio straight from a series of per-period excess returns."""
    r = np.asarray(returns, dtype=float)
    r = r[~np.isnan(r)]
    sr = r.mean() / r.std(ddof=1)
    return deflated_sharpe(sr, len(r), n_trials, var_trials, float(stats.skew(r)), float(stats.kurtosis(r, fisher=False)))
