# Overnight findings: what is predictable in the Treasury yield curve?

**Short answer.** One-day changes are predictable in two narrow ways. Published bill yields jump on auction days, by an amount that depends on the slope of the curve. And a yield that is out of line with its neighbors moves back, mostly the next day. For maturities of 3 years and longer, nothing we tried forecasts the yield itself; at 2 years the evidence is weak. Better features and simple structure helped; more complex models did not.

> **Update after the final test (21 December 2026).** Both models below failed on 2024–2026: mean R² = -0.008 for the auction formula and -0.013 for the full model. The formula worked when the bill curve was rising and lost when it was inverted. See `05_final_test.ipynb`. The rest of this document describes development data only and is unchanged.

*Data: 11 maturities, October 2010 to December 2023. The 2024–2026 test set was not opened. Work ran on 21 December 2026 from 00:43.*

## Key numbers

Average over 11 maturities. Each model is scored on two out-of-sample blocks: 2014–18 (1,008 days, 1,000-day training windows) and 2018–23 (1,260 days, the usual five folds). R² is measured against predicting zero. DM t compares squared errors; negative means better.

| Model | MSE | R² | IC | DM t vs zero | DM t vs clipped ridge |
|---|---|---|---|---|---|
| Predict zero | 12.32 / 32.68 | 0 | – | – | +2.8 / +1.6 |
| Ridge on 55 trailing changes | 12.34 / 32.97 | 0.002 / -0.009 | 0.08 / 0.08 | -0.2 / +0.7 | +2.8 / +3.1 |
| Same, inputs clipped at ±3 std | 12.23 / 32.40 | 0.015 / 0.014 | 0.09 / 0.09 | -2.8 / -1.6 | – |
| Best tree or network on the same inputs | 12.26 / 32.57 | 0.012 / 0.006 | 0.08 / 0.06 | -2.3 / -1.0 | +1.3 / +1.8 |
| **Auction formula (nothing fitted)** | 12.16 / 32.09 | **0.030 / 0.025** | 0.36 / 0.35* | **-7.8 / -3.4** | -2.5 / -1.5 |
| **Full: formula + weekday + changes + residuals** | 12.09 / 31.77 | **0.042 / 0.043** | 0.14 / 0.14 | **-6.1 / -3.1** | **-6.1 / -4.1** |

*First number: 2014–18; second: 2018–23. \*Over the three maturities the formula covers. t-stats of prediction × outcome are in `experiments.csv`.*

![Summary of the overnight results](research/figures/overnight_summary.png)

## Robust signals

**1. Bill yields jump on auction day.**
- *What happens.* The 3 mo yield rises on the first trading day of the week by 1.0 bp on average in 2010–18 and 2.9 bp in 2018–23. Other days average close to zero or slightly negative.
- *Why.* The published yield appears to switch to the newly auctioned bill, which matures 7 days later than the old one. On a rising curve, that means a higher yield.
- *Evidence.* The formula "7 days × curve slope" explains 15% of the variance of daily 3 mo changes in both blocks. After Monday holidays the jump moves to Tuesday. The 1 mo jump moved from Tuesday to Thursday in December 2018, when the 4-week auction moved. Applying the formula to the wrong weekday fails.
- *Limits.* It works when the bill curve is sloped: every year from 2015 to 2018, and 2022. In 2018–23, 95% of the gain comes from 2022. In the other years the curve was flat, the formula predicts almost nothing, and it is no better than zero (DM t = -0.3).
- **It is not a trading profit.** The jump comes from quoting a different bill, not from a price change in one that someone holds.

**2. Relative-value reversal.**
- A yield above the level implied by its two neighbors tends to fall relative to them. The sign is right in all 13 years, for example t = -16.5 in 2010–18 and -6.3 in 2018–23.
- Next-day changes in these residuals are predictable with R² of about 0.06, significant for all 11 maturities.
- Rounding to 1 bp does not explain it, and neither do auctions. Most of it is gone after one day, which suggests quote noise plus some brief mispricing.
- It is small: 0.2 to 2 bp per day for the strongest 20% of signals, before costs. It adds little to forecasts of the yields themselves (DM t = -0.6).

**3. Clipping extreme inputs helps ridge.** This lead from notebook 02 was tested with the threshold fixed in advance, on 2014–18 days where clipping had never been tried. It held up: DM t = -2.8 against raw ridge and -2.8 against zero. Some of its skill is probably the auction cycle showing up in lagged changes, because past changes add nothing significant once the auction inputs are included.

## Inconclusive
- **2 yr yield.** Clipped ridge has R² = 0.027 (t = 5.4) in 2014–18 but only 0.007 (t = 2.3) in 2018–23, below the cut-off for 11 maturities (2.84).
- **52-week bill.** The 1 yr yield jumps every fourth Tuesday (+1.5 bp, then +4.5 bp), but after 2018 the slope does not explain the size. Adding it to the formula helped in 2014–18 (t = -3.8) and not later (+0.7).
- **Month-end.** 2 yr and 3 yr yields fall about 1 bp on the last trading day (t = -4.4 and -3.6 in 2010–18, -1.8 and -2.4 later).
- **Rates near zero.** 63-day momentum is weaker when the 3 mo rate is below 0.25% (t = -2.8 and -2.6). This does not pass a correction for the 30 regime tests.
- **Networks on residuals.** Better than ridge in 2014–18 (t = -2.1), not in 2018–23 (+0.6).

## Rejected

| Idea | Result |
|---|---|
| Momentum or reversal in outright yields | Sign flips from reversal (2010–18) to momentum (2018–23), with or without volatility scaling |
| Curve level, slope, spreads as direct predictors | Slope t = -3.7, then +0.4; adding the family makes ridge worse |
| Volatility and regime interactions | 0 of 17 features pass in 2010–18 |
| PCA factor momentum | Level and curvature moves are not predictable; slope only weakly (R² = 0.006) |
| All families together | R² = -0.13 (raw inputs) and -0.10 (clipped) |
| Trees and small networks for yields | Never beat clipped ridge on the same information |
| Volatility-weighted or scaled ridge, dropping the level move, shorter windows | No gain in both blocks |
| Forecasting longer maturities | Best of 83 models for 2 yr and longer together: mean R² = 0.003 in 2018–23, search-adjusted p = 0.95 |

## What we learned
- **Look at how the data are made before adding model complexity.** One rule about which bill is quoted beat every tree and network trained on past changes.
- **Networks and trees did not find the rule well on their own.** With weekday and slopes as inputs, they did worse than the same models with the formula taken out first.
- **Relative moves are predictable, the level is not.** The level move is about 80% of the variance of the curve, so good relative forecasts barely help yield forecasts.
- **Earlier bill results need rereading.** Lead-lag effects and significant 3 mo and 6 mo forecasts in notebooks 01 and 02 may partly be the auction cycle.

## How far to trust this
- **Searching.** 83 yield models were compared with predicting zero. The search-adjusted p-value of the best one is below 0.001 (2014–18) and 0.003 (2018–23). That test is slightly lenient: it rejects 7.5% of the time at a nominal 5%. Choosing the model on 2014–18 only gives R² = 0.032 in 2018–23 (DM t = -3.6).
- **No untouched data was used for the auction result.** It was found by looking at both periods. The size of the effect and the mechanism make luck unlikely, but it still needs a clean test.
- **Outside knowledge.** The auction schedule is not in the data set. We supplied the December 2018 change from general knowledge; the jump dates in the data agree. It should be checked against Treasury's auction calendar.
- **A few days dominate.** Ten days give 45% of the formula's gain in 2018–23.
- **The two blocks use different training windows** (1,000 and 2,000 days), because the data start in 2010.

## Recommended next steps
1. **Freeze two models and score them once on 2024–2026**: the formula alone (primary) and the full model (secondary). Report the result by curve slope, and note that this test set is not perfectly clean.
2. **Take the auction jump out of bill yields before testing any other signal.** Otherwise lagged changes pick it up.
3. **Check the formula on 2001–2009**, which we left out because the brief was 2010 onward. It has steep and flat periods.
4. **Add the real auction calendar** and each bill's actual maturity date. This may explain why jumps are 1.5 to 2.6 times the formula, and the 1 yr jump.
5. **Inputs for later MLP and GBT work.** For bills: subtract the formula from the target, then use weekday dummies and three residual features (neighbor residual in bp, its 63-day z-score, 1-day PCA residual). For residual targets: the 55 changes plus the compact set from notebook 03.
6. **Stop tuning models for outright yields of 3 years and longer** with this data.

## Files
- `03_data_exploration.ipynb`: feature families, ICs, quintiles, regimes. `04_overnight_research.ipynb`: everything above.
- `research/lab.py`, `models.py`, `mlp.py`: shared code. `run_nonlinear.py`: trees and networks (run before notebook 04; about 6 to 9 minutes).
- `research/results/experiments.csv`: every model configuration, by maturity, with R², IC, t-stats, MSE and DM tests. Other tables are in the same folder.
- `research/EXPERIMENT_LOG.md`: timestamped hypotheses, settings, results and conclusions.
