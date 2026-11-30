# Paper 4: Regime-Switching HMMs for Bitcoin

This folder contains the Paper 4 model of the regime detection project: hidden Markov models (HMMs) for the daily price changes of Bitcoin, following Figà-Talamanca, Focardi and Patacca (2021), "Regime switches and commonalities of the cryptocurrencies asset class", *North American Journal of Economics and Finance* 57, 101425.

Two univariate models are estimated, compared and validated out of sample:

- **GWN-HMM**: the mean and volatility of daily changes switch with a hidden state.
- **AR(1)-HMM**: adds a state-dependent autoregressive term.

The selected configuration (**GWN-HMM, 2 states, log returns**) produces daily low- and high-volatility probabilities in the team's standard output format.

## Files

| File | Content |
|---|---|
| `paper4_model_data.ipynb` | Describes the Bitcoin data, stationarity tests, and exports the model inputs (price differences, log returns) |
| `hmm_gwn.ipynb` | GWN-HMM: training (k = 1–5), in-sample regime analysis, rolling-window validation |
| `hmm_ar1.ipynb` | AR(1)-HMM: training (k = 1–5), in-sample regime analysis, rolling-window validation |
| `hmm_compare.ipynb` | Model comparison, final selection, test, standard output and summary |
| `hmm_function.py` | All estimation, validation, comparison and output functions used by the notebooks |

## How to Run

Run the notebooks in this order:

1. `paper4_model_data.ipynb`: writes `data_preparation/model_input_data/bitcoin_model_input.csv`
2. `hmm_gwn.ipynb` and `hmm_ar1.ipynb`: training (Sections 1–8) and validation (Section 9)
3. `hmm_compare.ipynb`: set the saved run IDs and the final `SELECTION` in Section 1, then run all sections

All settings are defined in Section 1 of each notebook. Every run is saved to a new, never-overwritten folder in `model_hmm/outputs/`.

## Data

The notebooks use daily Bitcoin data from the Crypto Matter API, prepared in `data_preparation/`. **The data and the `outputs/` folder are not included in this repository**, so the notebooks cannot be re-run without access to the data. The results are visible in the notebook outputs.

| Period | Dates | Use |
|---|---|---|
| Training | 2014-03-31 to 2021-12-31 | Model estimation and in-sample analysis |
| Validation | 2022-01-01 to 2023-12-31 | Comparison of models, inputs and numbers of states |
| Test | 2024-01-01 to 2026-10-31 | Evaluation of the selected configuration (run once) |

Validation and test use a rolling window of 1284 days, re-estimated monthly with past data only.

## Requirements

Python 3.13 with numpy, pandas, scipy, statsmodels, hmmlearn and matplotlib. The versions used for the results are recorded in each saved run (`config.json`).

## Main Results

- More than three states overfit out of sample; two states give the most stable regimes.
- The AR(1) term adds no value: with two states both models identify the same regime on about 98% of the validation days.
- On the test set, the two states separate calm days (about 1.1% daily volatility) from volatile days (about 4.3%), and the state parameters stay stable across refits.
- Regimes are short (about 3 days on average), and the forecasts do not beat a random walk, so the model is useful as a volatility-regime indicator, not as a trend or forecasting model.

See the summary at the end of `hmm_compare.ipynb` for details.
