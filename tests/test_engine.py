import math

import numpy as np
import pandas as pd
import pytest
from statsmodels.stats.multitest import multipletests

from rulesfirst import backtest as bt, dsr, econ, vol


def _panel(n=300, seed=1):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2020-01-01", periods=n)
    r = pd.Series(rng.normal(0.0003, 0.01, n), index=idx)
    price = (1 + r).cumprod()
    return pd.DataFrame({"open": price, "close": price, "rf": 0.0}, index=idx), r


def test_signal_at_t_is_held_from_t_plus_2():
    panel, _ = _panel()
    sig = pd.Series(0.0, index=panel.index)
    sig.iloc[10:] = 1.0
    out = bt.run(sig, panel, fee_bps=0, slip_bps=0)
    assert out["pos"].iloc[11] == 0.0 and out["pos"].iloc[12] == 1.0   # decided at close 10, traded at close 11


def test_costs_charged_on_each_change():
    panel, _ = _panel()
    sig = pd.Series(0.0, index=panel.index)
    sig.iloc[10:20] = 1.0
    gross = bt.run(sig, panel, 0, 0)["net"]
    net = bt.run(sig, panel, 10, 0)["net"]
    assert math.isclose((gross - net).sum(), 2 * 0.001, rel_tol=1e-9)


def test_expanding_forecast_has_no_lookahead():
    _, r = _panel(1500, seed=3)
    r2 = np.log1p(r) ** 2
    X, y = vol.har_regressors(r2), vol.rv_target(r2, 5)
    full, _ = vol.expanding_forecast(y, X, 5, r.index[700], 21)
    cut = r.index[900]
    part, _ = vol.expanding_forecast(y.loc[:cut], X.loc[:cut], 5, r.index[700], 21)
    assert abs(full.loc[cut] - part.loc[cut]) < 1e-15


def test_log_har_forecast_positive():
    _, r = _panel(1500, seed=4)
    r2 = np.log1p(r) ** 2
    f = vol.expanding_forecast_log(vol.rv_target(r2, 5), vol.har_regressors(r2), 5, r.index[700], 21)
    assert (f.dropna() > 0).all()


def test_bh_matches_statsmodels():
    p = np.array([0.001, 0.02, 0.03, 0.2, 0.5, 0.04])
    q, sig = econ.bh_fdr(p, 0.10)
    ref_sig, ref_q, _, _ = multipletests(p, alpha=0.10, method="fdr_bh")
    assert np.allclose(q, ref_q) and (sig == ref_sig).all()


def test_kupiec_known_value():
    k = vol.kupiec(10, 121, 0.10)
    assert math.isclose(k["lr"], 0.42783085, rel_tol=1e-6)


def test_qlike_zero_at_truth_and_dm_sign():
    rng = np.random.default_rng(5)
    y = pd.Series(rng.uniform(1, 2, 500))
    assert vol.qlike(y, y).abs().max() < 1e-12
    good, bad = y * 1.01, y * 1.5
    dm = vol.dm_test(vol.qlike(y, bad), vol.qlike(y, good), 1)
    assert dm["mean_diff"] > 0 and dm["p_one_sided"] < 0.05


def test_deflated_sharpe_falls_with_more_trials():
    a = dsr.deflated_sharpe(0.1, 1000, 1, 0.002)
    b = dsr.deflated_sharpe(0.1, 1000, 10, 0.002)
    c = dsr.deflated_sharpe(0.1, 1000, 100, 0.002)
    assert a > b > c
    assert math.isclose(a, dsr.probabilistic_sharpe(0.1, 0.0, 1000))
