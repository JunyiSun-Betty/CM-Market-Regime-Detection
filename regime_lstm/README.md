# LSTM regime forecasting (BTC)

Following Agakishiev, Härdle, Becker & Zuo (2025), *Regime switching forecasting for
cryptocurrencies*, Digital Finance 7:107–131 (`literature/` folder). This folder
covers step 1 of the paper (regime forecasting); the reinforcement-learning trader is
out of scope.

## Run

From the repo root (`CM-Market-Regime-Detection/`), with the project `.venv`
(pandas, numpy, matplotlib, torch CPU, scikit-learn, lime):

```powershell
.venv\Scripts\python regime_lstm/label_regimes.py                    # step 1: regime labels + plot
.venv\Scripts\python regime_lstm/build_dataset.py --features base     # step 2: 3 price features
.venv\Scripts\python regime_lstm/build_dataset.py --features regime   # step 2: + regime history
.venv\Scripts\python regime_lstm/train_lstm.py --features base        # step 3: 5 lambdas x 5 seeds (~6 min on CPU)
.venv\Scripts\python regime_lstm/train_lstm.py --features regime
.venv\Scripts\python regime_lstm/evaluate_test.py                     # step 4: selection, test, LIME
```

Input: `data_preprocessing/data/btc_daily_date_fixed_filled.csv`. All outputs go to `regime_lstm/outputs/`.

## Status

| Step | Script | Status |
| --- | --- | --- |
| 1. Label regimes | `label_regimes.py` | Done |
| 2. Build LSTM inputs and Eq. 2 weights | `build_dataset.py` | Done, two feature sets (`base`, `regime`) |
| 3. Train LSTM for each λ, evaluate on validation | `train_lstm.py` | Done for both feature sets; see results |
| 4. Select on validation, final test, LIME | `evaluate_test.py` | Done; see step 4 results |

## Decisions so far

**Data**
- Rows from 2014-04-28 to 2026-10-31 (4,570 days). Before 2014-04-28 the 30-day features have blanks.
- Splits: train to 2021-12-31, validation 2022–2023, test 2024 onward.

**Regime labels (step 1)**
- p_σ = percentile rank of `volatility_30d_annualized`; p_r = percentile rank of the 1-day `log_return`.
- Percentile cutoffs come from the training period (2014-04-28 to 2021-12-31) only and are applied to every day.
- p_d = (p_σ + 1 − p_r) / 2.
- Each day is first placed in a paper Table 2 zone, checked in this order:
  1. p_d > 0.85 → Distress
  2. p_σ < 0.3 → Low
  3. 0.3 ≤ p_σ ≤ 0.4 → Buffer 1 (Table 2 says 0.3 < p_σ; p_σ = 0.3 exactly is put here)
  4. 0.4 < p_σ ≤ 0.6 → High
  5. 0.6 < p_σ ≤ 0.7, or p_d ≤ 0.85 → Buffer 2 (the "or" covers p_σ > 0.7 without distress)
- Low, High and Distress days take that regime. A buffer zone is not a regime: on a buffer day
  the previous day's regime is kept until another regime is properly reached.
  p_d > 0.85 is only possible when p_σ > 0.7, so Distress never conflicts with Low or High.
- If the very first day is in a buffer, it gets Low when p_σ ≤ 0.5, else High.
- The zone is saved in the `zone` column next to `regime`.

**LSTM inputs (step 2)**
- Two input sets, compared on validation:
  - `base`: `log_return`, `volatility_30d_annualized`, `drawdown_from_30d_peak` (3 per day).
  - `regime`: the same 3 plus a one-hot of that day's regime (6 per day), as in the paper's Table 8
    (`Low_t-0`, `Distress_t-1`, …). The regime on day t is known at the close of day t, so no look-ahead.
  - The paper's on-chain metadata (Table 1) is not available from the CryptoMatter API and is not used.
- Window: days t−2, t−1, t → target = regime on day t+1 (paper Table 3 / Fig. 2 / Table 8).
- A sample belongs to the split of its target day.
- Standardization uses the mean and std of training rows only (`outputs/scaler.json`).
- Eq. 2 loss weights, computed on training targets for λ ∈ {0, 0.25, 0.5, 0.75, 1}:
  `w = (1−λ)·T/n_class + λ·S/n_switch_class · I{switch}`.
  The printed Eq. 2 has no switch indicator on the second term; without it switch days get no extra weight,
  which contradicts the paper's text, so the indicator is included.
- The weights are saved as computed, not rescaled. Their mean falls from 3.0 (λ = 0) to 0.08 (λ = 1);
  Adam scales each update by the gradient's own size, so this barely affects training, but
  training-loss values are not comparable across λ.

## Results so far

| Split | Days | Low | High | Distress | Switches |
| --- | --- | --- | --- | --- | --- |
| Train | 2,805 | 1,090 | 933 | 782 | 78 |
| Validation | 730 | 480 | 184 | 66 | 17 |
| Test | 1,035 | 845 | 190 | 0 | 12 |

- Typical regime run lasts 24–35 days; only 4 runs last a single day.
- Zones over all 4,570 days: Low 2,018, Buffer 2 1,158, High 747, Buffer 1 455, Distress 192.
  820 of the 1,158 Buffer 2 days have p_σ > 0.7 without distress; on those days the previous
  regime carries over, even when it is Low.
- Distress is persistent because buffer 2 keeps it while volatility stays high (e.g. much of 2017).
  This follows the paper's rule as written.
- The test period has no Distress days: BTC volatility is lower since 2024 (median 0.43 vs 0.62 in training),
  and the cutoffs are fixed on 2014–2021.
- At λ = 0.5 switch days get roughly 2× the weight of normal days (5% of total weight);
  at λ = 1 non-switch days get zero weight, so only 78 training samples count.

## Step 3 results (validation 2022–2023, 730 days, 17 switches)

Model: LSTM(18, ReLU cell) → Dense(18, ReLU) → Dropout 0.4 → Dense(3, softmax); Adam lr 3e-4,
batch 32, 100 epochs, Eq. 2 weighted cross-entropy; best epoch by validation macro-F1; 5 seeds per λ.

Metrics: macro-F1 over the classes present; switch recall = share of the 17 true switches predicted
correctly; switch precision = share of predicted switches that were correct; switch F1 combines the two
(0 for a model that never predicts a switch); false switch = share of non-switch days with a predicted change.
Mean ± std over 5 seeds.

| Model | Macro-F1 | Switch recall | Switch precision | Switch F1 | False switch |
| --- | --- | --- | --- | --- | --- |
| Persistence (tomorrow = today) | 0.966 | 0 | — | 0 | 0% |
| `base` λ = 0 | 0.865 ± 0.004 | 0.39 | 0.11 | 0.168 | 7.6% |
| `base` λ = 0.25 | 0.863 ± 0.003 | 0.44 | 0.12 | 0.184 | 7.8% |
| `base` λ = 0.5 | 0.861 ± 0.005 | 0.40 | 0.11 | 0.169 | 7.9% |
| `base` λ = 0.75 | 0.855 ± 0.008 | 0.41 | 0.10 | 0.166 | 8.4% |
| `base` λ = 1 | 0.475 ± 0.181 | 0.57 | 0.03 | 0.063 | 48.7% |
| `regime` λ = 0 | 0.966 ± 0.001 | 0.01 | 0.50* | 0.021 | 0.0% |
| `regime` λ = 0.25 | 0.966 ± 0.001 | 0.01 | 0.25* | 0.021 | 0.1% |
| `regime` λ = 0.5 | 0.967 ± 0.002 | 0.04 | 0.46* | 0.063 | 0.1% |
| `regime` λ = 0.75 | 0.966 ± 0.001 | 0.07 | 0.30 | 0.113 | 0.4% |
| `regime` λ = 1 | 0.222 ± 0.113 | 0.64 | 0.02 | 0.041 | 75.4% |

\* averaged over the seeds that predicted at least one switch.

- `base`: without the current regime the LSTM cannot tell which side of a buffer zone it is on, so it
  calls many false switches (about 54 of 713 normal days); most of its predicted switches are wrong.
- `regime`: with the regime history it learns persistence (macro-F1 equal to the baseline) and only
  rarely predicts a switch. Raising λ from 0 to 0.75 slowly trades a few false switches for a few
  caught switches (λ = 0.75: about 1.2 of 17 caught, 0.4% false switches).
- λ = 1 trains on the 78 switch samples only and is unstable for both sets.

### Selection rule for the final model (fixed before the test set is used)

Among all 10 configurations (2 feature sets × λ ∈ {0, 0.25, 0.5, 0.75, 1}), keep those whose mean
validation macro-F1 is at least persistence − 0.02 (= 0.946). Pick the one with the highest mean
validation switch F1. If none qualifies, pick the highest mean validation macro-F1.
`evaluate_test.py` applies this rule mechanically. With the results above it picks **`regime`, λ = 0.75**.
The 5 seeds of that configuration are evaluated once on the test set; the best-validation seed is used
for the confusion matrix, the plot and LIME.

## Step 4 results (test 2024-01-01 to 2026-10-31, 1,035 days, 12 switches)

Chosen model: `regime`, λ = 0.75. The 5 seeds were retrained and reproduce step 3 exactly
(same best epoch and validation macro-F1). The test period has only Low and High days, so macro-F1
is over those two classes.

| Model | Macro-F1 | Accuracy | Switches caught | Switch F1 | False switch |
| --- | --- | --- | --- | --- | --- |
| Persistence | 0.981 | 0.988 | 0 of 12 | 0 | 0% |
| LSTM `regime` λ = 0.75 (5 seeds) | 0.973 ± 0.004 | 0.983 ± 0.002 | 0 of 12 | 0 | 0.5% ± 0.2% |

- The LSTM catches none of the 12 test switches and adds a few false ones (best seed: 5 false switches,
  4 of them to Distress during the February 2026 sell-off; Distress never occurs in the test labels).
  It is slightly below persistence on every metric.
- So with the 3 price features + regime history, the model learns persistence and cannot
  anticipate switches out of sample. The paper's Table 4 F1 of 1.000 at λ = 0.5 is not reproduced;
  the paper does not define which F1 it reports, and it also used on-chain metadata.
- LIME (average |weight| rank over all test windows, 1 = most influential; `outputs/step4_test/lime_average_rank.csv`):
  - Low and High: today's regime dominates (`regime_High_t-0` average rank 1.0 for High;
    `regime_Low_t-0` 2.8 and `volatility_t-0` 3.1 for Low).
  - Distress: 30-day volatility dominates (`volatility_t-0` 1.5, `volatility_t-1` 2.5), then regime history.
  - Daily return and drawdown rank low for all classes.
  This matches the paper's Table 8, where `vol_t-0` and the regime of day t-0 also rank highest.

## Outputs

| File | Contents |
| --- | --- |
| `outputs/btc_regimes.csv` | Date, close, 3 features, p_σ, p_r, p_d, Table 2 zone, regime, switch flag, split |
| `outputs/btc_regimes.png` | BTC price colored by regime, split boundaries dashed |
| `outputs/regime_summary.txt` | Regime counts, switches and run lengths per split |
| `outputs/lstm_dataset_<set>.npz` | `X_*` (n×3×3 for `base`, n×3×6 for `regime`), `y_*` (0 Low, 1 High, 2 Distress), `prev_*` (regime on day t), `date_*` (target dates), `w_train_lambda_*`, `input_names` |
| `outputs/scaler.json` | Training mean and std per feature |
| `outputs/dataset_summary_<set>.txt` | Sample counts and weight table |
| `outputs/step3_training_<set>/validation_summary.txt` | Mean/std per λ, baseline, confusion matrices |
| `outputs/step3_training_<set>/runs.csv` | Best epoch and metrics for each of the 25 runs |
| `outputs/step3_training_<set>/training_curves.csv` | Loss and validation metrics per epoch per run |
| `outputs/step3_training_<set>/models/*.pt` | Best-seed weights per λ (PyTorch state_dict) |
| `outputs/step3_training_<set>/config.json` | Dataset and hyperparameters |
| `outputs/step4_test/test_summary.txt` | Selection table, chosen model, test metrics vs persistence, confusion matrices, LIME top 10 |
| `outputs/step4_test/test_runs.csv` | Test metrics per seed, with a check that each seed reproduces step 3 |
| `outputs/step4_test/test_predictions.csv` | Per test day: true, today's and predicted regime (best-validation seed) |
| `outputs/step4_test/test_regimes.png` | Test-period price coloured by defined vs predicted regime |
| `outputs/step4_test/lime_average_rank.csv` | Average LIME rank of every input × day per class (paper Table 8) |
| `outputs/step4_test/selection.json`, `*.pt` | Chosen configuration and its best-validation model |
