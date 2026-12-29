# Combiner: results (version 2, 29 Dec 2026)

Four papers, one split (90-day blocks, seven seeds), four coins (BTC, ETH, LTC, XMR), one test. All numbers are averages on the
**test days**. All details and tables: [`combiner.ipynb`](../combiner.ipynb).

## In short

1. **The simple average of the four papers is the best choice so far.** It ties with the best single paper (Paper 1; higher AUC in
   3 of 7 seeds), but its probabilities are much more reliable (Brier 0.208 against 0.308).
2. **No other combiner clearly beats the simple average**, not even the random forest.
3. **No combiner beats the simple rule yet.** The coin's own volatility of the last 30 days has an AUC of 0.73, the best combiner
   0.71.
4. **No model recognises the direction.** Up or down is a coin flip (AUC 0.45 to 0.51), so bull / bear should not be used.

## Volatility: are the coin's next 20 days volatile?

| Model | Macro F1 | AUC | Brier | AUC better than rule | Switches per year |
|---|---|---|---|---|---|
| **Simple rule: the coin's own volatility** | **0.65** | **0.73** | 0.213 | – | 12 |
| **Equal weights** (chosen on the validation days) | **0.63** | **0.70** | 0.208 | 10 of 28 | 25 |
| Paper 1 | 0.63 | 0.70 | 0.308 | 10 of 28 | 20 |
| Logistic regression | 0.63 | 0.67 | 0.216 | 3 of 28 | 24 |
| Logistic + own volatility | 0.63 | 0.70 | 0.206 | 9 of 28 | 25 |
| Random forest + own volatility | 0.62 | 0.71 | 0.207 | 7 of 28 | 21 |
| Winner takes all | 0.62 | 0.65 | 0.294 | 3 of 28 | 9 |
| Paper 3 | 0.61 | 0.64 | 0.307 | 1 of 28 | 6 |
| Random forest | 0.61 | 0.68 | 0.216 | 4 of 28 | 23 |
| Paper 2 | 0.57 | 0.61 | 0.247 | 3 of 28 | 5 |
| Paper 4 | 0.53 | 0.63 | 0.336 | 1 of 28 | 77 |

* **Macro F1:** how good the yes/no call is (guessing: about 0.50). **AUC:** 0.5 = coin flip, 1 = perfect.
* **Brier:** can the probabilities be trusted? Lower is better; always saying 50% gives 0.250.
* **AUC better than rule:** 4 coins × 7 seeds = 28 pairs.

![AUC of all models](chart_all_models_auc.png)

## Which paper matters?

| Paper | Weight in the random forest | AUC of the average without this paper (with all four: 0.704) |
|---|---|---|
| Paper 1 | 29% | 0.681 |
| Paper 2 | 13% | 0.699 |
| Paper 3 | 40% | 0.690 |
| Paper 4 | 19% | 0.710 |

No paper has almost all the weight, so a combination makes sense. Papers 1 and 3 help most. Papers 2 and 4 add little to the
AUC, but the probabilities get slightly worse without them. The weights change a lot between the seeds (Paper 1: 3% to 54%).

![Weights in the random forest](chart_random_forest_weights.png)

## Direction and four regimes

| Model | Macro F1 | AUC |
|---|---|---|
| Simple rule: up last month means up next month | 0.53 | 0.51 |
| Logistic + simple rule | 0.47 | 0.51 |
| Paper 4 | 0.43 | 0.50 |
| Average of Papers 1 and 4 | 0.36 | 0.47 |
| Paper 1 | 0.36 | 0.45 |

The four regimes (bull / bear and calm / volatile) are right on 31% of the test days. Always naming the most common regime of the
training days is right on 27%.

## Checks

* My Paper 2 signal is identical to the file I pushed on 28 Dec.
* Random numbers instead of the four papers give an AUC of 0.49 (0.50 = coin flip), so the test has no leak.
* **Seeds 1 and 2:** in these two splits, one set has no low-volatility block. Without them, the simple average has an AUC of 0.73 and
  the simple rule 0.75, so the conclusion stays the same.
* **Paper 4:** the owner's own 90-day file (29 Dec) was compared with this re-run on Bitcoin. Both have the same test AUC (0.64).

## Limits

* Papers 1 and 3 are re-runs of the owners' methods on the common split, to be confirmed by their owners. Paper 4 is confirmed on
  Bitcoin only.
* **Paper 1 is not the newest version here.** This run uses 4 hidden states (owner's version of 29 Dec, afternoon). The owner's new
  notebook (29 Dec, evening) also uses the 90-day split, but chooses 3 or 5 states per seed. In its own, slightly different test it
  has an AUC of 0.65 for the 20-day volatility (simple rule: 0.75) and 0.45 for the direction. The next run should use its output.
* There are only 7 test blocks per seed and the coins move together, so differences of 0.01 to 0.02 can be luck.
* On a random split, training days can lie after test days. The results do not show how the models would have performed live.
* Still open from the team's plan: a rule against daily flipping, and the check with 5 and 60 days.
