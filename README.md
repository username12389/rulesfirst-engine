# Rules First engine

**Read the results:** [Rules First Research on Substack](https://shreyash2rulesfirst.substack.com/), starting with [I Ran 31 Trading Tests Like Drug Trials. Only One Passed](https://shreyash2rulesfirst.substack.com/p/i-ran-31-trading-tests-like-drug).

A small Python engine for trading research that is hard to fool yourself with. It is the code behind the
Rules First Research notes: 33 finished tests, 1 pass. Tests 32 and 33 have a public, dated rules file; tests 1 to 31 do not.

## What it does
- **Backtests without look-ahead.** A signal decided at one close is traded at the next close; costs are charged on every change in position; cash earns the risk-free rate.
- **Honest statistics.** Newey-West regressions, block-bootstrap Sharpe-ratio tests, Benjamini-Hochberg false-discovery control, out-of-sample R² with Clark-West, Granger tests both ways, cointegration.
- **Multiple-testing checks.** Probabilistic and deflated Sharpe ratios (`rulesfirst.dsr`).
- **Volatility models.** HAR and log-HAR forecasts refitted on an expanding window, QLIKE loss, Diebold-Mariano and Kupiec tests.
- **Market physics.** Tail index, Hurst exponent, volatility clustering, aggregational Gaussianity.
- **Provenance.** Data cards with SHA-256 hashes and run records, so every number ties to exact inputs.

## Quick start
```
pip install -e ".[test]"
pytest -q
python examples/synthetic_demo.py
```
The demo runs on simulated data, so no data licence is needed to try it.

## The method
1. Copy `templates/PREREGISTRATION.md`, fill it in and commit it **before** running anything.
2. Record every input file in a data card (`rulesfirst.datacard`).
3. Run once. Record the result in `templates/LEDGER.md`, pass or fail.

## Data
No market data is included. Use data you are licensed to use, and check whether your licence allows
publishing results or charts derived from it.

## Contact
Newsletter: https://shreyash2rulesfirst.substack.com/ · Site: https://username12389.github.io/rulesfirst-site/ · shreyashmaheshwari06@gmail.com

## Not advice
This is research software. Nothing in it or produced by it is investment advice or a recommendation.

MIT licence.
