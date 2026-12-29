# Combiner: one regime signal from the four models (plan)

**Status: draft plan for discussion (29 Dec 2026). No code yet.**

The combiner takes the daily outputs of the four paper models and turns them into one answer per coin
(BTC, ETH, LTC, XMR) and day:

* `p_low_vol`, `p_high_vol`: is the market calm or volatile?
* `p_bull`, `p_bear`: is the market going up or down?
* one of four regimes: **bull + calm**, **bull + volatile**, **bear + calm**, **bear + volatile**.

Before we can combine the models, we have to compare them fairly. That is the first half of this plan.

## The four models

| | Paper 1: HMM + FRED (branch `FabreXUYY-PAPER1-HMM&FRED`) | Paper 2: co-movement (branch `paper2-mainak`) | Paper 3: regime LSTM (branch `regime-lstm`) | Paper 4: HMM (branch `paper4-yichi`) |
|---|---|---|---|---|
| Method | Gaussian HMM, 6 states, on 4 coins + 7 FRED macro series | 21-day volatilities → PCA → Ward clustering, 2 regimes | Table 2 regime labels; the known-information forecaster is the best model | GWN-HMM, 2 states |
| One model for | all four coins together (one shared state) | each coin | each coin | each coin |
| Says something about volatility | yes | yes (weak) | yes | yes |
| Says something about up/down | **yes** (Bullish, Bearish, High Volatility, Sideways) | no | a little (Distress = volatile and falling) | no (`p_bull` stays at 0.50–0.53) |
| Writes the standard output file | not yet | yes | not yet | yes |
| Data split today | weekly blocks + chronological holdout | team 90-day blocks, 7 seeds | own 90-day blocks (seed 0) + chronological | 30-day blocks |

## Why the current numbers don't line up

Each paper grades itself with a different test, so the results cannot be compared:

| Paper | Scored against | Metric |
|---|---|---|
| 1 (HMM + FRED) | Its own labels from a 21-day rolling mean/std | Predictive log-likelihood, accuracy |
| 2 (covariance clusters) | Next 20-day vol above the training median | Macro-F1, AUC |
| 3 (regime LSTM) | Its own Table 2 labels for tomorrow | Macro-F1 against persistence, switches caught |
| 4 (HMM) | No label | Log-likelihood against a model with no regimes, how well the states separate vol |

For example, Paper 3's macro-F1 of 0.98 and Paper 2's 0.56 measure different things. Paper 3 scores high
partly because its labels rarely change.

## Step 1. Same exam for every model

1. **Same days.** Every model is trained on the `train` days of the team split `data_split_90_days.csv`
   (branch `paper4-yichi`, folder `data_split`) for all 7 seeds, and gives probabilities for the
   validation and test days. Everyone is graded on exactly the same days.
2. **Same answer file.** Every model writes `<paper>_team90.csv` with the columns
   `date, coin, seed, set, p_bull, p_bear, p_low_vol, p_high_vol` (Paper 2's format). Rules:
   * Probabilities use only data up to the close of that day (for HMMs: filtered, not smoothed).
   * Sequences and filters restart at each block, because neighbouring blocks can belong to different sets.
3. **Same answer key, made from prices only, never from a model's own labels.** For each coin and day,
   look at the next 20 days:
   * **Volatile?** The volatility of the next 20 days is above the median of the training days.
   * **Up?** The return over the next 20 days is above 0.

   A day is scored only if these 20 days stay inside the same block. As a check we also report 5 and 60 days.
4. **Same scores:**

   | Question | Metric |
   |---|---|
   | Does the model know which days are more volatile (or rising)? | **AUC**: 0.5 = coin flip, 1 = perfect |
   | Are its probabilities trustworthy? | **Brier score**: lower is better |
   | How good is its final yes/no call? | **Macro-F1** and balanced accuracy, cutoff 0.5 |
   | Is it useful? | Volatility after HIGH minus after CALM; return after BULL minus after BEAR |
   | Is it stable? | Regime switches per year |

   AUC is the fairest way to compare skill because it needs no cutoff. The models' probabilities are on
   different scales (the HMMs give values close to 0 or 1), so a fixed cutoff of 0.5 suits some models
   better than others. AUC ignores whether the probabilities themselves are right, so we add the Brier score.
5. **A simple rule to beat.** Every table includes these simple rules:
   * **Volatility rule:** "volatile last month means volatile next month", using the coin's own 30-day vol.
   * **Direction rule:** "up last month means up next month", using the 30-day return.
   * **Base rate:** a constant probability.

   Paper 2 found that the volatility rule already beats its model, so a model adds value only if it
   beats these rules.
6. **Average over all 7 seeds and 4 coins**, and show the range. Also count how often a model beats the
   volatility rule out of the 28 coin-and-seed pairs. One lucky split proves nothing.
7. **Each paper's own metrics** (log-likelihood, switches caught and so on) stay in that paper's README as
   extra diagnostics.

Mainak's `paper2/team_test.py` already does most of this for `p_high_vol`. It will move to a shared folder,
and the up/down answer key, the Brier score and the stability numbers will be added.

## Step 2. The combiner

1. **One table.** Join the four answer files on `date, coin, seed`. Paper 1 has one state for all coins, so
   its probabilities are copied to every coin. The two simple rules are added as extra inputs.
2. **Two small models**, fitted on the **validation** days (the paper models never trained on them) and
   tested once on the **test** days:
   * **Volatility model:** logistic regression of "volatile?" on the four models' `p_high_vol` and the
     volatility rule.
   * **Direction model:** logistic regression of "up?" on the four models' `p_bull` and the direction rule.

   Logistic regression is enough here. There are only about 7 validation blocks per seed, so a bigger model
   would learn noise. It also corrects each model's probability scale, and its weights show how much each
   paper contributes.
3. **Four regimes:** for example, `p(bull + volatile) = p_bull × p_high_vol`. A full 4-class model is tried
   on validation and kept only if it is clearly better.
4. **No daily flipping:** the regime changes only when the new regime's probability is clearly above 0.5.
   The margin is chosen on validation, like the buffer zones of Paper 3.
5. **Settings** (regularisation, coin dummies, the margin) are chosen on validation by leaving out one
   90-day block at a time, never on the test days.

The combiner writes the same standard file, so the step 1 test scores it next to the four papers and the
simple rules.

## How we will know it works

* The combiner beats the volatility rule on AUC and Brier score on the test days, on average over seeds and
  coins. If it does not, the result is still useful: the papers then add nothing beyond the coin's own
  volatility.
* **Leave one model out:** does each paper still help once the others and the simple rules are in?
* The combiner's weights keep the same sign across the 7 seeds.

## What each paper needs to deliver

| Paper | To do |
|---|---|
| 1 | Run on the team 90-day split with the 7 seeds; export the standard file (`p_high_vol` = probability of the states with above-median training vol, `p_bull` = probability of a positive return given the states) |
| 2 | Done (`paper2/outputs_notebook/paper2_output_team_split.csv`) |
| 3 | Run the known-information forecaster on the team 90-day split; export `p_high_vol = P_High + P_Distress` |
| 4 | Re-run on `data_split_90_days.csv` instead of 30-day blocks |

## Planned files

| File | What it does |
|---|---|
| `common/team_test.py` | The shared test (moved from `paper2/` and extended) |
| `combiner/build_features.py` | Loads and checks the four answer files and joins them into one table |
| `combiner/stack.py` | The two logistic models, the four regimes and the no-flipping rule; writes `combiner_team90.csv` |
| `combiner/evaluate.py` | Scores the combiner, the four papers and the simple rules; writes the tables |

## Open questions for the team

* Do we agree on the 90-day split for everyone? It has fewer blocks than the 30-day split, but less spill-over
  between neighbouring blocks.
* Is 20 days the right horizon for the answer key?
* Paper 1 uses FRED data. Can it be added to the shared data layer, or does Paper 1 export its own file?
