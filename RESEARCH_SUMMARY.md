# Predicting daily changes in US Treasury yields: research summary

- **Question:** can past yields predict the next day's change in each Treasury yield?
- **Answer:** not reliably. Our two best models beat "predict no change" on 2014–2023 but **failed the final test on 2024–2026**.
- **What we learned:** the predictable part is mostly in short-term bills, around auction days, and depends on the shape of the curve. Complex models did not beat simple ones.

## 1. Data used

- **Source:** daily US Treasury par yield curve, 1990 to 1 December 2026.
- **Main sample:** 11 maturities (1, 3, 6 mo; 1, 2, 3, 5, 7, 10, 20, 30 yr), with data from 2009 on. Model rows start in October 2010. The 2 mo and 4 mo yields start too late to include.
- **Target:** next-day change in basis points (bp). We dropped percent returns because they explode when yields are near zero.
- **Cleaning:** removed one empty holiday row (Columbus Day); no missing values in the main sample.
- **Split:** 2010–2023 for development, 2024–2026 (728 days) for the final test.

## 2. Exploratory analysis

**Found**
- **Auction-day jumps.** The 3 mo yield rises on the first trading day of the week: +1.0 bp on average in 2010–18, +2.9 bp in 2018–23. The likely cause is that the published yield switches to a newly auctioned bill that matures 7 days later. This is a quoting effect, not a trading profit.
- **Relative-value reversal.** A yield that is high compared with its two neighbors tends to fall back relative to them, mostly the next day (right sign in 13 of 13 years, R² ≈ 0.06). It adds little to forecasts of the yield itself.
- **Extreme inputs hurt.** Clipping features at ±3 standard deviations makes ridge regression more accurate.
- **Bills lead and lag each other.** The strongest link was the 2 mo change predicting the 3 mo change two days later (correlation 0.35).

**Rejected**
- **Momentum and reversal in single yields:** the sign flips between 2010–18 and 2018–23.
- **Curve level and slope as direct predictors:** significant early (t = -3.7), gone later (+0.4).
- **Volatility and regime features:** 0 of 17 passed.
- **PCA factor momentum:** only the slope factor, and very weak (R² = 0.006).
- **Return ratios and larger feature sets:** more overfitting, no gain.

**Inconclusive**
- 2 yr yield (R² 0.027, then 0.007), 52-week bill auction jumps, and a drop of about 1 bp in 2–3 yr yields at month-end.
- Nothing was predictable from 3 yr out.

## 3. Models and results

**Architectures**

| Model | Setup |
|---|---|
| OLS | 55 inputs: changes over the last 1, 3, 5, 10 and 30 days for 11 maturities |
| Ridge | Same inputs, penalty chosen by generalized cross-validation; also with inputs clipped at ±3 std |
| Lasso | 182 inputs (1-day and 5-day returns, pairwise ratios), penalty chosen by cross-validation |
| Boosted trees | LightGBM, depth 1–3, 25–200 trees, learning rate 0.01–0.1, tuned inside training data |
| Random features | Random ReLU or Fourier features, up to 10 per training row, linear output layer |
| Neural networks (MLP) | One or two hidden layers of 2–12 units, tanh or ReLU, AdamW, early stopping, average of 10 seeds; one network per maturity or one shared |
| **Auction formula** | 7 days × slope of the curve, on auction days, for 1, 3 and 6 mo; zero otherwise. Nothing is fitted |
| **Full model** | Auction formula + clipped ridge on what it leaves over (55 changes, weekday dummies, 3 relative-value features) |

**Development results** (1,260 days, December 2018 to December 2023, average over 11 maturities)

| Model | MSE | R² | IC | t | DM t vs zero |
|---|---|---|---|---|---|
| Predict zero | 32.68 | 0 | – | – | – |
| OLS | 33.86 | -0.037 | 0.08 | 1.6 | +2.3 |
| Ridge | 32.97 | -0.009 | 0.08 | 1.5 | +0.7 |
| Ridge, clipped inputs | 32.40 | +0.014 | 0.09 | 1.9 | -1.6 |
| Boosted trees | 32.88 | -0.005 | 0.04 | 1.1 | +0.6 |
| Random features | 33.21 | -0.016 | 0.03 | 0.9 | +3.4 |
| MLP, one per maturity | 32.78 | -0.002 | 0.05 | 1.0 | +0.4 |
| MLP, shared | 33.16 | -0.014 | 0.02 | 0.4 | +2.3 |
| **Auction formula** | 32.09 | **+0.025** | 0.35* | 3.9* | **-3.4** |
| **Full model** | 31.77 | **+0.043** | 0.14 | 2.5 | **-3.1** |

*R² and DM t (Diebold-Mariano) compare squared error with predicting zero; negative DM t is better. IC is the correlation of forecast and outcome. \*Over the 3 maturities the formula covers.*

**Final test** (728 days, January 2024 to December 2026, scored once)

| Model | MSE | R² | IC | t | DM t vs zero | Passed? |
|---|---|---|---|---|---|---|
| Predict zero | 21.24 | 0 | – | – | – | – |
| Auction formula | 21.28 | -0.008 | 0.03* | 0.7* | +1.2 | **No** |
| Full model | 21.62 | -0.013 | 0.07 | 1.5 | +1.0 | **No** |

- **Why the formula failed:** the bill curve was inverted for most of 2024–2025, so the formula predicted falling yields on auction days. Yields still rose on average (3 mo: +1.0 bp actual, -0.7 bp predicted).
- **Where it worked:** on the 125 days with a rising curve, R² for 1, 3 and 6 mo together was +0.145 (DM t = -4.8). On the 460 days with an inverted curve it was -0.095 (+3.3).
- **Full model:** some skill at 3 mo (R² 0.049, IC 0.30) and 6 mo (0.029, IC 0.23), but not significantly better than zero in squared error. Worse than zero at 1 mo and from 1 yr out.

![Final test results](research/figures/final_test.png)

**Other results**
- **Early tests on 2024–2026 data:** OLS, lasso, trees and small MLPs gave nothing significant after correcting for multiple tests. Lasso kept no features for 12 of 13 maturities.
- **Lead-lag OLS for 1 mo and 2 mo:** significant from January 2024 to April 2026 (t = 3.1 and 3.5), then failed on May–December 2026 (R² ≈ -0.06).
- **Neural networks:** sharing one network across maturities was worse, and size hardly mattered.
- **Trees and MLPs given the auction inputs:** still did not beat ridge.

## 4. Evaluation strategies

- **Walk-forward validation:** train on the previous 2,000 days, skip 1 day, predict the next 252 days, then roll forward. Five folds cover 2018–2023.
- **Second check:** the main ideas were also scored on 2014–2018, with 1,000-day training windows.
- **Baseline:** predict zero change. R² is measured against this, not against the mean.
- **Significance:** Diebold-Mariano tests on squared error, Newey-West t-statistics, and corrections for testing many maturities and features.
- **Search correction:** a Hansen SPA test over 83 models (p < 0.001 and 0.003 in the two periods).
- **Leak and sanity checks:** features recomputed on cut-off data, scaling fitted on training rows only, and auction rules tested on the wrong weekday.
- **Final test:** models, protocol and pass rule were written down before scoring. The test code first had to reproduce the development scores exactly.

## 5. Limitations and future research goals

**Limitations**
- **The test set is not perfectly clean.** Early notebooks explored 2024–2026 and scored other models on it. It is now used up for these models too.
- **Development gains were concentrated.** In 2018–23, 95% of the formula's gain came from 2022, when the bill curve was steep.
- **Little inverted-curve evidence.** Development data had only about 124 days with a clearly inverted bill curve, and we did not check them separately. The test had 460, and that is where the formula failed.
- **Low power.** Our networks could not reliably detect effects as small as R² = 2%.
- **Outside knowledge.** Auction days, including the December 2018 change for 1 mo, were not checked against Treasury's official calendar.
- **Not a trading result.** Par yields are not tradable prices, and no costs were included.

**Future goals**
- **Explain auction jumps on an inverted curve.** Get the actual bill maturity dates and auction calendar, and model the switch directly.
- **Test "use the formula only when the curve is rising" on data from December 2026 on.** The idea came from the test set, so it needs new data.
- **Forecast bills only.** Models for 3 yr and longer added error.
- **Study relative value with tradable bond prices** and realistic costs.
- **Add outside information,** such as Fed meetings, inflation and jobs releases, and futures.

## Notebooks

- `01_data_exploration.ipynb`: first models on 2024–2026 data
- `02_data_exploration.ipynb`: full history, lead-lag, random features, trees, neural networks
- `03_data_exploration.ipynb`: feature engineering
- `04_overnight_research.ipynb`: auction and relative-value models (details in `OVERNIGHT_FINDINGS.md`)
- `05_final_test.ipynb`: final test
- `research/`: shared code, experiment log and results
