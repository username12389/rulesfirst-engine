# Pre-registration — Research note 5: the Santa Claus rally

Written 29 Nov 2026 (committed 19:28 UTC), before any return in a December or January window was computed or
looked at. The only checks run so far: the equity file's date range (1990-07-02 to 2026-09-30) and row count.

## Why this test
"Santa Claus rally" is one of the most repeated pieces of market folklore. The common definition (Yale
Hirsch, *Stock Trader's Almanac*) is the last five trading days of December plus the first two of January.
A second saying comes with it: "If Santa Claus should fail to call, bears may come to Broad and Wall",
meaning a falling Santa window is supposed to warn of a weak year ahead. Both are testable with rules
written down in advance.

## Data
- US equities: Ken French Data Library, North America market daily return (Mkt-RF + RF), same file and
  hash as notes 3-4. Cash: the same file's RF.
- Sample: every Santa window from December 1990 / January 1991 to December 2025 / January 2026
  (36 windows). Trading days are the dates present in the file.

## Definitions
- Santa window for year y: the last 5 trading days of December y plus the first 2 trading days of January
  y+1 (7 trading days). Window return = compounded daily excess return (market minus cash) over those days.
- Comparison pool: all non-overlapping 7-trading-day blocks, starting at the first trading day of the
  sample and stepping by 7, that do not share any day with a Santa window, using only days from
  1990-07-02 to 2026-01-31. Block return = compounded daily excess return.

## Test 32 (H7a): is the Santa window better than an ordinary week and a half?
- Statistic: mean Santa window return minus mean comparison-block return.
- Inference: one-sided permutation test. 20,000 draws of 36 blocks from the comparison pool without
  replacement; p = share of draws whose mean is at least the Santa mean. Fixed seed 32.
- Check (reported, not the decision): Welch t-test.

## Test 33 (H7b): does a falling Santa window warn of a weak year?
- For each y with a full following year in the sample (y = 1990 to 2024, 35 windows): the excess return
  over the 12 months that start on the first trading day after the window ends.
- Statistic: mean 12-month return after a positive window minus mean after a zero-or-negative window.
- Inference: one-sided permutation test, shuffling the positive/negative labels, 20,000 draws, seed 33.

## Decision rule
- Benjamini-Hochberg across tests 32 and 33. Pass = BH q <= 0.10 AND the effect has the predicted sign in
  both halves of the sample (Decembers 1990-2007 and 2008-2025; for test 33, starting years 1990-2007 and
  2008-2024).
- If either half has fewer than 3 negative Santa windows, test 33's half-sample check is reported as
  "not enough data" and counts as failed.

## Descriptive (no pass/fail)
- Share of Santa windows that rose, compared with the share of comparison blocks that rose.
- Average Santa window return, best and worst windows, and the 2025/26 window.
- What the window would have contributed to a buy-and-hold investor: the share of total log excess return
  earned inside Santa windows, compared with their share of trading days.

## Ledger
2 new tests; cumulative 33.
