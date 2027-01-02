# Paper 4: Market Regimes with Hidden Markov Models

This branch contains the Paper 4 model of the regime detection project: hidden Markov models (HMMs) for the daily log returns of Bitcoin, Ethereum, Litecoin and Monero, following Figà-Talamanca, Focardi and Patacca (2021), "Regime switches and commonalities of the cryptocurrencies asset class", *North American Journal of Economics and Finance* 57, 101425.

**Start with `model_hmm/random_split/hmm_compare_random_split.ipynb`.** It contains the final model, the test results and the standard output.

## Folders

| Folder | Content |
|---|---|
| `data_split/` | Random data split into blocks, with seven seeds |
| `data_preparation/` | Earlier own data preparation, replaced by the common group data |
| `model_hmm/` | Model input and the functions used by the model notebooks |
| `model_hmm/random_split/` | **Main results:** four coins, random split into 90-day blocks |
| `model_hmm/rolling_window/` | Earlier approach of the paper: Bitcoin only, chronological test with a rolling window |

## Files

| File | Content |
|---|---|
| `data_preparation/fetch_cm_data.py` | Downloads the data from the Crypto Matter API |
| `data_preparation/data_check.ipynb` | Checks the data quality |
| `data_preparation/data_prep.ipynb` | Corrects the dates and fills missing prices |
| `model_hmm/paper4_model_data.ipynb` | Describes the data and exports the model input |
| `model_hmm/hmm_function.py` | Functions shared by all model notebooks |
| `model_hmm/hmm_random_split_function.py` | Functions for the random split |
| `model_hmm/random_split/hmm_gwn_random_split.ipynb` | GWN-HMM: training and validation |
| `model_hmm/random_split/hmm_ar1_random_split.ipynb` | AR(1)-HMM: training and validation |
| `model_hmm/random_split/hmm_compare_random_split.ipynb` | Model comparison, selection, test, standard output and seven seeds |
| `model_hmm/random_split/paper4_team90.csv` | Daily probabilities for the common test and the combiner |
| `model_hmm/rolling_window/` | The same three steps for the rolling-window approach |

## How to Run

1. Place the four common coin files (branch `regime-lstm`, folder `data_preprocessing/data/`) in `data_preparation/clean/group_input/`
2. `paper4_model_data.ipynb`
3. `hmm_gwn_random_split.ipynb` and `hmm_ar1_random_split.ipynb`
4. `hmm_compare_random_split.ipynb`

The API key is read from the environment variable `CM_API_KEY`. The company data, the `outputs/` folders and all outputs that show prices are not included in this repository.

## Data

All results use the common group data, prepared by Junyi Sun: daily closes of the four coins with corrected dates and gaps filled from Yahoo Finance.

## Models

- **GWN-HMM:** the mean and the volatility of the daily returns depend on a hidden market state.
- **AR(1)-HMM:** adds the return of the previous day.

Both models are trained with one to five states on the training blocks and compared on the validation blocks. The selected model is tested on the test blocks, and the experiment is repeated with seven random splits.

## Main Results

- **Selected model:** GWN-HMM with two states for all four coins, a calm and a volatile state.
- **Test:** the volatile state has a daily volatility of 6.78% to 8.69%, compared with 1.65% to 2.44% in the calm state.
- **Seven random splits:** two states are better than a model without regimes for every seed and every coin.
- **Seeds 1 and 2:** with 90-day blocks, one volatility level is missing in the test set of seed 1 and in the validation set of seed 2.
- **Limitation:** the model separates calm and volatile days, but it does not show whether the market rises or falls. `p_bull` stays close to 0.5.

## Output for the Combiner

`hmm_compare_random_split.ipynb` creates the file `paper4_team90.csv` with the columns `date, coin, seed, set, p_bull, p_bear, p_low_vol, p_high_vol`. It contains the validation and test days of all seven seeds. The column `set` shows whether a day belongs to the validation or the test set. The file contains no prices.
