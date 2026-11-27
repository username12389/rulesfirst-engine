"""Runs end to end on simulated data, so the engine can be tried without any data licence.
Simulates a GARCH(1,1) asset, forecasts its volatility with HAR, scales exposure, and tests the result
against buy-and-hold with the bootstrap and the deflated Sharpe ratio."""
import math

import numpy as np
import pandas as pd

from rulesfirst import backtest as bt, dsr, vol

rng = np.random.default_rng(42)
n = 4000
idx = pd.bdate_range("2010-01-01", periods=n)
var, r = 1e-4, np.empty(n)
for t in range(n):
    var = 2e-6 + 0.08 * (r[t - 1] ** 2 if t else 1e-4) + 0.9 * var
    r[t] = 0.0003 + math.sqrt(var) * rng.standard_t(5) / math.sqrt(5 / 3)
ret = pd.Series(r, index=idx)
price = (1 + ret).cumprod()
panel = pd.DataFrame({"open": price, "close": price, "rf": 0.0})

r2 = np.log1p(ret) ** 2
f, _ = vol.expanding_forecast(vol.rv_target(r2, 5), vol.har_regressors(r2), 5, idx[600], 21)
target = (ret.rolling(63).std() * math.sqrt(252)).expanding().median()
w = np.minimum(1.0, target / np.sqrt(252 * f))

ev = slice(idx[700], idx[-1])
scaled = bt.run(w, panel, 20, 0).loc[ev]
hold = bt.run(pd.Series(1.0, index=idx), panel, 20, 0).loc[ev]
print("Sharpe, buy and hold:", round(bt.metrics(hold["net"], hold["rf"])["sharpe"], 2))
print("Sharpe, volatility-scaled:", round(bt.metrics(scaled["net"], scaled["rf"])["sharpe"], 2))
print("Bootstrap test of the difference:", bt.bootstrap_sharpe_diff(scaled["net"], hold["net"], hold["rf"]))
print("Deflated Sharpe if this was the best of 20 tries:", round(dsr.from_returns(scaled["net"], 20, 0.0005), 3))
