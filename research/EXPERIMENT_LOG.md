# Experiment log

Times are local (EST) and mark when the result was recorded. Entries are in the order the work was done. All metrics are in `results/experiments.csv`.

## SETUP: Shared code and checks
*2026-12-21 00:46*

- **Hypothesis:** –
- **Configuration:** research/lab.py: 77 features in 5 families plus returns. Same 3,306 rows, 5 folds and 1,260 out-of-sample days as notebook 02. Rolling windows are warmed up with rows from 2009-01-02. Only the 1990-2023 file is opened.
- **Result:** OLS and ridge match notebook 02 to 1e-13 bp. Clipped ridge matches (R2 +0.0143). No feature value changes when all later rows are replaced by noise.
- **Conclusion:** Safe to build on. Plan: screen features on Oct 2010 to Dec 2018 (discovery), then check them on the 1,260 fold days (Dec 2018 to Dec 2023).

## N1a: Screen of 70 new features and 7 return windows (notebook 03)
*2026-12-21 00:58*

- **Hypothesis:** Curve state, relative value, volatility regimes, PCA and normalized momentum each carry information about the next day.
- **Configuration:** 77 features x 11 maturities; Newey-West t; p-values from 1,000 random-sign curves; 10% FDR in discovery, then same sign and p < 0.05 in confirmation.
- **Result:** 118 of 803 tests pass in discovery, 23 are confirmed. Pooled: 4 of 6 relative-value features confirmed (nbr_z63 t = -16.5 then -6.3; right sign in 13 of 13 years), 1 of 18 PCA (pcres_1d, also a relative-value measure), 1 of 20 curve (curvature), 0 of 17 volatility, 0 of 9 normalized momentum.
- **Conclusion:** Relative-value reversal is the only robust family. Returns and normalized momentum flip from reversal (2010-18) to momentum (2018-23).

## N1b: Regime-dependent momentum and reversal (notebook 03)
*2026-12-21 00:58*

- **Hypothesis:** Momentum and reversal depend on volatility, curve shape or the level of rates.
- **Configuration:** 6 regimes x 6 signals, cut-offs from training rows.
- **Result:** 2 of 30 regime differences have |t| > 1.96 in discovery (2 expected by luck). Only one repeats: 63-day momentum is weaker when the 3 mo rate is below 0.25% (t = -2.8, then -2.6). Inversion cannot be tested before 2019 because it never happened.
- **Conclusion:** Mostly null. Keep 'bill momentum away from the zero bound' as a hypothesis.

## N1c: Incremental value of each family over return-based ridge (notebook 03)
*2026-12-21 00:58*

- **Hypothesis:** Adding a family lowers out-of-sample error.
- **Configuration:** Ridge, GCV penalty, raw and clipped inputs, same 5 folds.
- **Result:** No family improves on the baseline significantly (best DM t = -0.7). PCA and curve state hurt; all families together are much worse (R2 = -0.13 raw, -0.10 clipped).
- **Conclusion:** A signal can be real in the cross-section yet too small to lower the error of yield forecasts.

## N2: Factor and residual changes as separate targets (notebook 03)
*2026-12-21 00:58*

- **Hypothesis:** Moves relative to neighbors are more predictable than outright moves.
- **Configuration:** Ridge on returns, own features, or both; weights fixed at the close of day t.
- **Result:** Residual changes: R2 = 0.055 to 0.063, positive in all 5 folds, 11 of 11 maturities significant. PCA factors: level and curvature null; slope t = 2.9 (R2 = 0.006).
- **Conclusion:** Strong, but must be checked against 1 bp rounding, which alone creates reversal.

## N3: Rounding check for relative-value reversal (notebook 03)
*2026-12-21 00:59*

- **Hypothesis:** Reversal comes from yields being published to 1 bp.
- **Configuration:** Random-sign curves with fractional noise, rounded to 1 bp; 200 runs for ICs, 100 for ridge on residual targets.
- **Result:** Neighbor residual R2 = 0.055 (returns) and 0.036 (own features); 95th percentile from rounding is -0.003 and 0.001.
- **Conclusion:** Rounding explains almost none of it. Next: is it a quote error that corrects in one day, or slower mispricing?

## O1: Clipped ridge on earlier days (fixed test of notebook 02's lead)
*2026-12-21 01:00*

- **Hypothesis:** Clipping standardized inputs at +-3 std improves ridge on days where clipping was never tried.
- **Configuration:** Threshold fixed at 3 in advance. Four folds, 1,000 training days (2,000 do not fit), 252 validation days, 2014-12-05 to 2018-12-14.
- **Result:** Clipped R2 = +0.0151, raw +0.0019. DM t = -2.75 against raw ridge and -2.79 against zero. Thresholds 1.5 to 5 all beat raw. Gains are in 1 mo to 2 yr.
- **Conclusion:** Lead confirmed out of sample. First model in the project that significantly beats predicting zero.

## O2: How fast do residuals revert?
*2026-12-21 01:00*

- **Hypothesis:** Quote errors correct in one day; mispricing takes longer.
- **Configuration:** nbr_z63 at t against the change on day t+h, h = 1 to 20.
- **Result:** Residual, confirmation period: IC-like slope -0.202 on day 1 (t = -16.5), -0.068 on day 2 (-5.8), -0.039 on day 3 (-3.7), zero from day 5. Largest 20% of signals capture 0.2 to 2 bp per day.
- **Conclusion:** Mostly a one-day correction with a short tail, so a mix of quote noise and brief mispricing. Too small to trade after costs beyond bills.

## O3: 25 linear variants
*2026-12-21 01:01*

- **Hypothesis:** Better handling of outliers, changing volatility or the unpredictable level move improves ridge.
- **Configuration:** Clipping or winsorizing, volatility scaling of inputs and/or targets, weighted fits, dropping PC1 from forecasts, halved forecasts, fewer windows, compact feature sets. Scored on 2014-18 and 2018-23.
- **Result:** Clipped ridge 0.015 / 0.014. Nothing beats it in both blocks: winsorized target 0.018 / 0.015, short windows 0.019 / 0.014, halved 0.016 / 0.014. Compact set 0.010 / 0.011. Scaling only the target by volatility fails (-0.007 / -0.052). Maturities from 2 yr out: about 0.00 everywhere.
- **Conclusion:** Limiting outliers is what matters; the rest is within noise. The signal is in short maturities.

## O4: Trees and small MLPs on returns, the compact set, or both
*2026-12-21 01:08*

- **Hypothesis:** Trees and networks find nonlinear structure once features are better or the target is more predictable.
- **Configuration:** GBT depth 1-3 and 50-200 trees chosen inside training; MLPs with 4 or 8 units, tanh or no activation, 10-seed average. Yield and neighbor-residual targets, both blocks.
- **Result:** Yields: no model beats clipped ridge; 2018-23 R2 is -0.004 to 0.009 against 0.014 to 0.016. Residuals: MLPs match ridge (0.071 against 0.056 in 2014-18, t = -2.1; 0.057 against 0.060 in 2018-23), trees are equal or worse. Tanh and no activation are similar.
- **Conclusion:** Nonlinear models rejected for yields, no reliable gain for residuals.

## O5: Calendar screen
*2026-12-21 01:08*

- **Hypothesis:** The weekday and month-end position of the next trading day matter, because bill auctions and settlement follow a weekly cycle.
- **Configuration:** 10 calendar states x 11 maturities x 2 targets.
- **Result:** 3 mo changes are high on Mondays in both periods (t = 8.1, then 5.8); 6 mo falls on Wednesdays (-4.7, -4.8). The 1 mo pattern flips on Tuesdays and Thursdays. Month-end is weak.
- **Conclusion:** New and strong for bills. Follow up with the model test and the mechanism (auction-day switch to a new bill).

## O6: Weekday of the next trading day in clipped ridge
*2026-12-21 01:08*

- **Hypothesis:** Known-in-advance weekday dummies improve bill forecasts.
- **Configuration:** Five dummies added to the 55 clipped returns, plus rolling weekday means. Both blocks.
- **Result:** R2 0.015 to 0.030 in 2014-18 (DM t = -6.5 against clipped ridge) and 0.014 to 0.024 in 2018-23 (t = -4.7). 3 mo R2 is 0.058 / 0.115, 6 mo 0.052 / 0.090. After Monday holidays the 3 mo jump moves to Tuesday (+2.4 bp against -0.4 on other Tuesdays). The 1 mo jump moves from Tuesday to Thursday around December 2018.
- **Conclusion:** Strongest result so far. Looks like the weekly bill auction. Test a formula for the size of the jump.

## O7: Auction-switch formula with no fitted parameters
*2026-12-21 01:09*

- **Hypothesis:** On the auction day the published bill yield switches to a new bill that matures 7 days later, so it jumps by about 7 x the curve slope per day.
- **Configuration:** 3 mo and 6 mo on the first trading day of the week; 1 mo on Tuesday, then Thursday from 2018-12-01 (schedule change known from outside the data, and visible in it). Slope from the next longer maturity.
- **Result:** Formula alone: 3 mo R2 = 0.149 (2014-18) and 0.155 (2018-23), 1 mo 0.098 / 0.088, 6 mo 0.082 / 0.035; mean over 11 maturities 0.030 / 0.025, positive in 9 of 9 folds. Actual jumps are 1.5 to 2.6 times the formula. With clipped ridge and weekday dummies on the remainder: 0.042 / 0.041.
- **Conclusion:** Robust and explained. It predicts the published yield, not a profit: the bill being quoted changes.

## O8: Month position for coupon maturities
*2026-12-21 01:09*

- **Hypothesis:** Coupon auctions near month-end or mid-month move the published yield or the residual.
- **Configuration:** 384 cells: 24 month positions x 8 maturities x 2 targets, cut-off |t| > 3.5.
- **Result:** Two pass in discovery, both on the last trading day: 2 yr -1.0 bp (t = -4.4) and 3 yr -1.1 bp (-3.6). Later: -1.2 bp (-1.75) and -1.7 bp (-2.4). No residual cell passes.
- **Conclusion:** Potentially interesting, not robust.

## O9: Ablation of the combined model
*2026-12-21 01:12*

- **Hypothesis:** Formula, weekday, residual features and returns each add information.
- **Configuration:** Full model = formula + clipped ridge on 55 returns, weekday dummies and 3 residual features; remove one group at a time.
- **Result:** Error rises significantly in both blocks only without the formula (t = 5.2 / 2.7) or the weekday (3.1 / 4.3). Without returns: -1.7 / +1.3. Without residuals: 0.0 / 1.1. The 63-day change, curvature and spread z-score do not help.
- **Conclusion:** The auction calendar carries the predictive information for yields. The compact set recommended in notebook 03 is not needed for yields.

## O10: 52-week bill cycle, and trees or MLPs with auction inputs
*2026-12-21 01:12*

- **Hypothesis:** The 1 yr yield jumps on the Tuesday of every fourth week. Nonlinear models can learn weekday x slope on their own.
- **Configuration:** Week number mod 4 in both periods; ridge, GBT (depth 3) and MLP (4 tanh units, 10 seeds) on 1 mo to 2 yr, with and without the formula removed first.
- **Result:** 1 yr Tuesday mean by week of the cycle: 0.27, 0.30, 1.53, 0.08 bp in discovery; 0.08, 0.50, 4.38, -0.57 later. GBT with raw inputs matches ridge but not the formula. MLPs are worse on raw inputs. Every model improves when the formula is removed first; none then beats ridge.
- **Conclusion:** The cycle is confirmed. Knowing the mechanism is worth more than model flexibility.

## O11: Which slope sets the jump?
*2026-12-21 01:16*

- **Hypothesis:** The slope below the maturity describes the old bill better than the slope above it.
- **Configuration:** Same formula with the slope above, below, or their average; choice made on 2010-18 only.
- **Result:** 2010-18 R2 on auction days: 3 mo 0.35 above / 0.20 below; 6 mo 0.20 / 0.23; 1 yr 0.31 / 0.20. In 2018-23 the slope below is much better for 6 mo (0.26 against 0.09), and neither works for 1 yr.
- **Conclusion:** No basis in 2010-18 to change, so the first formula is kept. The 1 yr jump after 2018 (+4.5 bp, 63 days) is not explained by slope.

## O12: All configurations, search-adjusted test, stability
*2026-12-21 01:30*

- **Hypothesis:** The best result survives correction for the search and is stable.
- **Configuration:** 84 yield configurations on both blocks; Hansen SPA with 5,000 bootstrap samples; model picked on 2014-18 and scored on 2018-23; by year and regime.
- **Result:** SPA p against zero < 0.001 and 0.003. Picked on 2014-18: R2 = 0.032 in 2018-23 (DM t = -3.6). Best mean R2 for 2 yr and longer in 2018-23 is 0.003 (p = 0.95). 95% of the formula's 2018-23 gain comes from 2022; without 2022 DM t = -0.3.
- **Conclusion:** Robust when the bill curve is sloped (2015-18, 2022), little to predict when it is flat. No predictability from 3 yr out; 2 yr is weak (clipped ridge t = 5.4, then 2.3).

## CHECK: Independent checks
*2026-12-21 01:30*

- **Hypothesis:** Headline numbers do not depend on the shared code.
- **Configuration:** Formula R2 recomputed with plain pandas from the raw file; size of the SPA and Newey-West tests on simulated data.
- **Result:** R2 matches to 4 decimals (0.0976, 0.1486, 0.0818 and 0.0884, 0.1555, 0.0347). At a nominal 5%, SPA rejects 7.5% and Newey-West 6.0% (200 runs).
- **Conclusion:** Numbers confirmed. Treat p-values near 0.05 with care. One bug fixed on the way: duplicate ridge entries had entered the search test through float rounding.

## END: Close of the overnight run
*2026-12-21 01:39*

- **Hypothesis:** –
- **Configuration:** Both notebooks executed from scratch in fresh kernels on copies.
- **Result:** No errors; all 3,000 rows of experiments.csv identical; printed results identical apart from the model count in one cell, which was then rerun.
- **Conclusion:** Stopped early. The next informative step is a single score on 2024-2026, which was out of bounds.

## FREEZE: Final test specification, fixed before opening the test files
*2026-12-21 02:05*

- **Hypothesis:** The auction formula (primary) and the full model (secondary) predict 2024-2026 better than zero.
- **Configuration:** Target days from 2024-01-02 to the end of the files; refit every 252 days on the previous 2,000 days, one purged row; no other model is scored. Pass rule: mean R2 over 11 maturities above 0 and DM t against zero below -2.24 (5% two-sided, two models). Also reported, not used to pass: per maturity, by year, and by 3-6 mo slope (above +5 bp, within 5 bp, below -5 bp).
- **Result:** Not run yet.
- **Conclusion:** Expectation: the formula works when the bill curve is sloped and does nothing when it is flat.

## FINAL: Final test on 2024-2026, scored once
*2026-12-21 02:07*

- **Hypothesis:** See FREEZE.
- **Configuration:** As frozen. 728 target days, 2024-01-02 to 2026-12-01; notebook 05.
- **Result:** Formula: mean R2 -0.0077, DM t +1.20. Full: mean R2 -0.0130, DM t +1.04. On 1, 3 and 6 mo the formula has R2 +0.145 with slope above +5 bp (125 days), +0.020 within 5 bp (143), -0.095 below -5 bp (460). Full model 3 mo R2 0.049, 6 mo 0.029, DM t -1.05 and -0.86.
- **Conclusion:** Both models FAIL. Auction-day jumps stayed positive on average while the inverted curve made the formula predict negative ones. Conditioning on a rising curve is a post-test idea and needs new data.

## RERUN: Notebooks 02-05 re-run after the final test
*2026-12-21 02:31*

- **Hypothesis:** –
- **Configuration:** Fresh kernels on copies, after a small refactor of lab.py that lets it accept the test data.
- **Result:** No errors. experiments.csv identical; printed results of 03, 04 and 05 identical apart from timings and warnings.
- **Conclusion:** Reproducible.
