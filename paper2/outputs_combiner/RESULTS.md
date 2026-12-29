# Combiner: results (version 2)

Test days, averages over four coins and seven seeds. Papers 1, 3 and 4 are re-runs of the owners' methods on the common
90-day split, to be confirmed by their owners. All details: `combiner.ipynb`.

## Volatility: is the coin's next 20 days volatile?

| model | macro F1 | AUC | Brier | AUC better than rule | switches per year |
|---|---|---|---|---|---|
| Benchmark (own volatility) | 0.65 | 0.73 | 0.213 | 0 of 28 | 12 |
| Equal weights | 0.63 | 0.7 | 0.208 | 10 of 28 | 25 |
| Paper 1 | 0.63 | 0.7 | 0.308 | 10 of 28 | 20 |
| Logistic regression | 0.63 | 0.67 | 0.216 | 3 of 28 | 24 |
| Logistic + own volatility | 0.63 | 0.7 | 0.206 | 9 of 28 | 25 |
| Random forest + own volatility | 0.62 | 0.71 | 0.207 | 7 of 28 | 21 |
| Winner takes all | 0.62 | 0.65 | 0.294 | 3 of 28 | 9 |
| Paper 3 | 0.61 | 0.64 | 0.307 | 1 of 28 | 6 |
| Random forest | 0.61 | 0.68 | 0.216 | 4 of 28 | 23 |
| Paper 2 | 0.57 | 0.61 | 0.247 | 3 of 28 | 5 |
| Paper 4 | 0.53 | 0.63 | 0.336 | 1 of 28 | 77 |

* Combiner chosen on the validation days: **Equal weights**.
* The simple average of the four papers beats 4 of 4 single papers on both macro F1 and AUC: Paper 1, Paper 2, Paper 3, Paper 4.
* The coin's own volatility has an AUC of 0.73, the best combiner 0.71.
* Average weights in the random forest: Paper 1 29%, Paper 2 13%, Paper 3 40%, Paper 4 19%.
* Check with random numbers instead of the papers: AUC 0.49 (0.50 = coin flip).

## Direction: does the coin rise over the next 20 days?

| model | macro F1 | AUC | Brier | AUC better than rule |
|---|---|---|---|---|
| Simple rule (last 30 days) | 0.53 | 0.51 | 0.328 | 0 of 28 |
| Logistic + simple rule | 0.47 | 0.51 | 0.253 | 20 of 28 |
| Paper 4 | 0.43 | 0.5 | 0.25 | 13 of 28 |
| Paper 1 | 0.36 | 0.45 | 0.254 | 6 of 28 |
| Average of Papers 1 and 4 | 0.36 | 0.47 | 0.252 | 9 of 28 |

## Four regimes

The final regime (bull or bear, calm or volatile) is right on 31% of the test days. Always naming the most common regime
of the training days is right on 27%.

![AUC of all models](chart_all_models_auc.png)

![Weights in the random forest](chart_random_forest_weights.png)
