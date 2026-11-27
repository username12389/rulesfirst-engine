"""Daily backtester with explicit timing, costs and slippage, plus performance metrics and
paired block-bootstrap tests.

Timing: a target weight decided at close t is traded at close t+1 (default) or open t+1,
so it first earns the return of day t+2 (close) or the open-to-close of day t+1 (open).
Costs: (fee_bps + slip_bps) x |change in weight|, charged on the execution day.
Uninvested cash (1 - w) earns the T-bill rate; w > 1 borrows at the T-bill rate.
"""
import math

import numpy as np
import pandas as pd

TD = 252


def run(signal, panel, fee_bps=3.0, slip_bps=2.0, execution="close"):
    close, opn, rf = panel["close"], panel["open"], panel["rf"].fillna(0.0)
    r_cc = close.pct_change()
    w_target = signal.shift(1)                         # decided at t, traded at t+1
    cost_rate = (fee_bps + slip_bps) / 1e4
    if execution == "close":
        pos = w_target.shift(1)                        # held over day t+2
        trade = (w_target - w_target.shift(1)).abs()   # executed at close t+1
        gross = pos * r_cc + (1 - pos) * rf
        net = gross - cost_rate * trade.fillna(0)
    elif execution == "open":
        old, new = w_target.shift(1), w_target
        r_co, r_oc = opn / close.shift(1) - 1, close / opn - 1
        gross = (1 + old * r_co) * (1 + new * r_oc) - 1 + (1 - new) * rf
        trade = (new - old).abs()
        net = gross - cost_rate * trade.fillna(0)
    else:
        raise ValueError(execution)
    pos_out = w_target.shift(1) if execution == "close" else w_target
    return pd.DataFrame({"gross": gross, "net": net, "pos": pos_out, "trade": trade, "rf": rf})


def metrics(r, rf, pos=None, trade=None):
    r, rf = r.dropna(), rf.reindex(r.dropna().index).fillna(0)
    n = len(r)
    years = n / TD
    wealth = (1 + r).cumprod()
    dd = wealth / wealth.cummax() - 1
    # drawdown duration: longest run below the previous peak
    under = (dd < 0).astype(int).values
    longest, cur = 0, 0
    for u in under:
        cur = cur + 1 if u else 0
        longest = max(longest, cur)
    ex = r - rf
    downside = ex[ex < 0]
    out = {
        "days": n, "cagr": float(wealth.iloc[-1] ** (1 / years) - 1), "vol": float(r.std(ddof=1) * math.sqrt(TD)),
        "sharpe": float(ex.mean() / ex.std(ddof=1) * math.sqrt(TD)),
        "sortino": float(ex.mean() / math.sqrt((downside ** 2).sum() / n) * math.sqrt(TD)) if len(downside) else float("nan"),
        "max_dd": float(dd.min()), "max_dd_days": int(longest),
        "var95_daily": float(-np.percentile(r, 5)), "es95_daily": float(-r[r <= np.percentile(r, 5)].mean()),
        "hit_rate": float((r > 0).mean()),
        "profit_factor": float(r[r > 0].sum() / -r[r < 0].sum()) if (r < 0).any() else float("nan"),
    }
    if pos is not None:
        p = pos.reindex(r.index).fillna(0)
        out["avg_exposure"] = float(p.mean())
    if trade is not None:
        t = trade.reindex(r.index).fillna(0)
        out["turnover_per_year"] = float(t.sum() / years)
        changes = int((t > 1e-9).sum())
        out["trades"] = changes
        out["avg_holding_days"] = float(n / changes) if changes else float(n)
    return out


def bootstrap_sharpe_diff(ra, rb, rf, block=20, n_draws=2000, seed=11):
    d = pd.concat([ra, rb, rf], axis=1).dropna().values
    n = len(d)
    rng = np.random.default_rng(seed)
    nb = int(math.ceil(n / block))

    def sh(x, f):
        e = x - f
        return e.mean() / e.std(ddof=1) * math.sqrt(TD)

    point = sh(d[:, 0], d[:, 2]) - sh(d[:, 1], d[:, 2])
    diffs = np.empty(n_draws)
    for i in range(n_draws):
        idx = ((rng.integers(0, n, nb)[:, None] + np.arange(block)[None, :]).ravel()[:n]) % n
        s = d[idx]
        diffs[i] = sh(s[:, 0], s[:, 2]) - sh(s[:, 1], s[:, 2])
    return {"sharpe_diff": float(point), "ci_lo": float(np.percentile(diffs, 2.5)),
            "ci_hi": float(np.percentile(diffs, 97.5)), "p_le_0": float((diffs <= 0).mean())}


def bootstrap_metric_ci(r, rf, block=20, n_draws=1000, seed=13):
    d = pd.concat([r, rf], axis=1).dropna().values
    n = len(d)
    rng = np.random.default_rng(seed)
    nb = int(math.ceil(n / block))
    sh, mdd = np.empty(n_draws), np.empty(n_draws)
    for i in range(n_draws):
        idx = ((rng.integers(0, n, nb)[:, None] + np.arange(block)[None, :]).ravel()[:n]) % n
        s = d[idx]
        e = s[:, 0] - s[:, 1]
        sh[i] = e.mean() / e.std(ddof=1) * math.sqrt(TD)
        w = np.cumprod(1 + s[:, 0])
        mdd[i] = (w / np.maximum.accumulate(w) - 1).min()
    return {"sharpe_ci": [float(np.percentile(sh, 2.5)), float(np.percentile(sh, 97.5))],
            "max_dd_ci": [float(np.percentile(mdd, 2.5)), float(np.percentile(mdd, 97.5))]}


def rolling_diagnostics(strat, bench, rf, window=TD):
    ex = strat - rf
    roll_sharpe = ex.rolling(window).mean() / ex.rolling(window).std() * math.sqrt(TD)
    cov = strat.rolling(window).cov(bench)
    beta = cov / bench.rolling(window).var()
    hit = (strat > 0).astype(float).rolling(window).mean()
    return pd.DataFrame({"roll_sharpe": roll_sharpe, "roll_beta": beta, "roll_hit": hit})
