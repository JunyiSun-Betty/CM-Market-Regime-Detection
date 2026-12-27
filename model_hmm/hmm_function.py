"""Reusable functions for the Paper 4 regime-switching models (GWN-HMM and AR(1)-HMM).

Method reference: Figà-Talamanca et al. (2021), "Regime switches and commonalities of the
cryptocurrencies asset class", North American Journal of Economics and Finance 57, 101425.

This module holds the methods only. All choices (coins, input variable, k values,
initializations, split dates, run name) are passed in from the notebooks, so changing a
setting never requires editing this file. The notebooks that use it are:

    hmm_gwn.ipynb      - GWN-HMM training and validation
    hmm_ar1.ipynb      - AR(1)-HMM training and validation
    hmm_compare.ipynb  - model comparison, test evaluation, and team output

Every univariate model follows the same five stages, and the functions below are grouped
in that order so that the notebooks only call them and display their results:

    1. Sample preparation    - shared by both models: build each input's one-day lag on the
                               full series, drop the first row, then split into
                               train / validation / test by date
    2. Estimation            - maximum likelihood for k = 1..K with several initializations
    3. Parameter summary     - order states by volatility; means, SDs, AR terms, transitions
    4. State probabilities   - filtered and smoothed probabilities in volatility order
    5. Regime identification - labels (probability > 0.5), charts, characteristics

Out-of-sample checks use rolling-window validation (paper Section 4): models are
re-estimated on a moving window with the unchanged estimation functions, and the results
are saved by save_rolling_validation() to outputs/hmm_gwn_validation/run_001 (or
hmm_ar1_validation), ... with one
row per configuration appended to outputs/validation_log.csv. The last section serves
hmm_compare.ipynb: it reads saved runs, compares both models, evaluates the selected
configuration on the test period, and builds the standard output
(date, p_bull, p_bear, p_low_vol, p_high_vol).

Shared steps that use several models (in-sample model selection, model agreement, and the
report) follow after the five stages. The last section handles experiment tracking: each
call to save_experiment_run() creates a new, never-overwritten run folder
(outputs/hmm_gwn/run_001, ...) with the configuration, logs, tables, charts and fitted
models, and appends one row per configuration to outputs/experiment_log.csv.

Both estimation functions take a prepared sample and the name of the input column
("price_diff" or "log_return") and return
{"coin", "input", "model", "response_start", "response_end", "nobs",
 "best_models": {k: fit or None}, "attempts": [...]}.
Every fit dictionary holds the same core keys: log_likelihood, means, standard_deviations,
transition_matrix, sorted_to_original_state, original_to_sorted_state, convergence_status.
Results, probabilities, and fits are keyed by (coin, input, model, k) where relevant.
"""

from datetime import datetime
from importlib import metadata as importlib_metadata
from pathlib import Path
import hashlib
import json
import os
import pickle
import platform
import re
import warnings

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Inputs and units
# ---------------------------------------------------------------------------

# Candidate model inputs and the unit in which their state parameters are reported.
INPUT_UNITS = {
    "price_diff": "USD/day",
    "log_return": "log return/day",
}
MODEL_INPUT_COLUMNS = ["date", "coin", "close", *INPUT_UNITS]


def input_unit(input_name):
    """Unit label for parameters estimated on the given input column."""
    if input_name not in INPUT_UNITS:
        raise ValueError(f"Unsupported input {input_name!r}; expected one of {list(INPUT_UNITS)}.")
    return INPUT_UNITS[input_name]


# ---------------------------------------------------------------------------
# Project paths
# ---------------------------------------------------------------------------

def find_project_root(notebook_file=None):
    """Locate the project folder that contains model_hmm and data_preparation."""
    configured_root = os.environ.get("CM_PROJECT_ROOT")
    candidates = [Path(configured_root).expanduser().resolve()] if configured_root else []
    notebook_file = notebook_file or os.environ.get("VSCODE_NOTEBOOK_FILE")
    if notebook_file:
        # Notebooks live in <root>/model_hmm, so the project root is one level up.
        candidates.append(Path(notebook_file).expanduser().resolve().parents[1])
    current = Path.cwd().resolve()
    candidates.extend([current, *current.parents])
    for candidate in candidates:
        if (candidate / "model_hmm").is_dir() and (candidate / "data_preparation").is_dir():
            return candidate
    raise FileNotFoundError(
        "Project root not found. Open this notebook in the project or set CM_PROJECT_ROOT."
    )


# ---------------------------------------------------------------------------
# Data loading and validation
# ---------------------------------------------------------------------------

def load_model_inputs(selected_coins, input_dir):
    """Read each coin's model-input file and check it without changing values or rows.

    The file is the export of paper4_model_data.ipynb and must contain date, coin, close,
    price_diff and log_return. Returns (inputs by coin, summary table, validation errors).
    """
    required_columns = MODEL_INPUT_COLUMNS
    numeric_columns = ["close", *INPUT_UNITS]
    loaded = {}
    summary_rows = []
    validation_errors = []

    for coin in selected_coins:
        input_path = Path(input_dir) / f"{coin}_model_input.csv"
        if not input_path.is_file():
            raise FileNotFoundError(f"Model input file not found: {input_path}")

        raw = pd.read_csv(input_path)
        missing_columns = [column for column in required_columns if column not in raw.columns]
        if missing_columns:
            raise ValueError(f"{input_path} is missing required columns: {missing_columns}")

        frame = raw[required_columns].copy()
        parsed_dates = pd.to_datetime(frame["date"], errors="coerce")
        numeric = frame[numeric_columns].apply(pd.to_numeric, errors="coerce")
        invalid_date_count = int(parsed_dates.isna().sum())
        duplicate_date_count = int(parsed_dates.dropna().duplicated().sum())
        missing_value_count = int(frame[required_columns].isna().sum().sum())
        non_finite_count = int((~np.isfinite(numeric.to_numpy(dtype=float))).sum())
        non_positive_close_count = int((numeric["close"] <= 0).sum())
        coin_matches = bool(frame["coin"].notna().all() and frame["coin"].astype(str).eq(coin).all())

        date_index = pd.DatetimeIndex(parsed_dates.dropna().sort_values())
        if len(date_index):
            expected_dates = pd.date_range(date_index.min(), date_index.max(), freq="D")
            dates_are_continuous = bool(date_index.equals(expected_dates))
            start_date = date_index.min()
            end_date = date_index.max()
        else:
            dates_are_continuous = False
            start_date = pd.NaT
            end_date = pd.NaT

        checks = {
            "valid dates": invalid_date_count == 0,
            "unique dates": duplicate_date_count == 0,
            "no missing values": missing_value_count == 0,
            "finite numeric values": non_finite_count == 0,
            "positive Close": non_positive_close_count == 0,
            "continuous daily dates": dates_are_continuous,
            "coin column matches file": coin_matches,
        }
        failed_checks = [name for name, passed in checks.items() if not passed]
        if failed_checks:
            validation_errors.append(f"{coin}: " + ", ".join(failed_checks))

        frame["date"] = parsed_dates
        frame[numeric_columns] = numeric
        # Sorting is required for estimation; no observations are removed or imputed.
        frame = frame.sort_values("date").reset_index(drop=True)
        loaded[coin] = frame

        summary_rows.append({
            "Coin": coin,
            "Start Date": start_date,
            "End Date": end_date,
            "Observations": len(frame),
            "Duplicate Dates": duplicate_date_count,
            "Invalid Dates": invalid_date_count,
            "Missing Values": missing_value_count,
            "Non-finite Values": non_finite_count,
            "Non-positive Close": non_positive_close_count,
            "Continuous Daily Dates": "PASS" if dates_are_continuous else "FAIL",
            "Coin Match": "PASS" if coin_matches else "FAIL",
            "Validation": "PASS" if not failed_checks else "FAIL",
        })

    return loaded, pd.DataFrame(summary_rows), validation_errors


def close_by_date(model_input):
    """Close price series indexed by date, taken from the loaded model-input frame."""
    close = model_input.set_index("date")["close"].astype(float).sort_index()
    if close.index.has_duplicates:
        raise ValueError("Close series contains duplicate dates.")
    return close


# ---------------------------------------------------------------------------
# Stage 1: sample preparation (shared by GWN-HMM and AR(1)-HMM)
# ---------------------------------------------------------------------------

SPLIT_NAMES = ["train", "validation", "test"]


def prepare_model_data(input_frame, split_dates, input_columns=tuple(INPUT_UNITS)):
    """Build one-day lags on the full series, drop the first row, and split by date.

    The lag of each input is created before splitting, so the first validation and test
    days use the last observation of the preceding period as their lag (past information
    only). The first row has no lag and is dropped for every model, so GWN-HMM and
    AR(1)-HMM are estimated on exactly the same response dates.

    split_dates = {"train_end": "YYYY-MM-DD", "validation_end": "YYYY-MM-DD"}:
    train <= train_end < validation <= validation_end < test.

    Returns (samples, summary) where samples = {"full", "train", "validation", "test"}.
    """
    input_columns = list(input_columns)
    for input_name in input_columns:
        input_unit(input_name)
    required_columns = ["date", "coin", "close", *input_columns]
    missing_columns = [column for column in required_columns if column not in input_frame.columns]
    if missing_columns:
        raise ValueError(f"Model input is missing required columns: {missing_columns}")

    frame = input_frame[required_columns].copy()
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    for column in ["close", *input_columns]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    if frame[required_columns].isna().any().any():
        raise ValueError("Model input contains invalid or missing values; no automatic cleaning is applied.")
    if not np.isfinite(frame[["close", *input_columns]].to_numpy(dtype=float)).all():
        raise ValueError("Model input contains non-finite values.")
    frame = frame.sort_values("date").reset_index(drop=True)
    if frame["date"].duplicated().any():
        raise ValueError("Model input contains duplicate dates.")
    if frame["coin"].nunique() != 1:
        raise ValueError("Prepare one coin series at a time.")
    observed_dates = pd.DatetimeIndex(frame["date"])
    if not observed_dates.equals(pd.date_range(observed_dates.min(), observed_dates.max(), freq="D")):
        raise ValueError("Model input dates are not consecutive calendar days.")

    # Lags are built on the full series before any split.
    for input_name in input_columns:
        frame[f"{input_name}_lag"] = frame[input_name].shift(1)
    frame["lag_date"] = frame["date"].shift(1)
    first_date = frame["date"].iloc[0]
    full = frame.iloc[1:].reset_index(drop=True)
    if full[[f"{name}_lag" for name in input_columns]].isna().any().any():
        raise ValueError("A lagged value is unavailable after dropping the first row.")

    train_end = pd.Timestamp(split_dates["train_end"]).normalize()
    validation_end = pd.Timestamp(split_dates["validation_end"]).normalize()
    if not train_end < validation_end:
        raise ValueError("train_end must be earlier than validation_end.")
    full["split"] = np.select(
        [full["date"] <= train_end, full["date"] <= validation_end],
        ["train", "validation"],
        default="test",
    )

    samples = {"full": full}
    summary_rows = []
    for split_name in SPLIT_NAMES:
        subset = full.loc[full["split"] == split_name].reset_index(drop=True)
        if subset.empty:
            raise ValueError(f"The {split_name} set is empty for the given split dates.")
        samples[split_name] = subset
        summary_rows.append({
            "Coin": str(full["coin"].iloc[0]),
            "Set": split_name,
            "Start Date": subset["date"].min(),
            "End Date": subset["date"].max(),
            "Observations": len(subset),
            "Share (%)": 100.0 * len(subset) / len(full),
            "First Lag Date": subset["lag_date"].iloc[0],
        })
    if sum(len(samples[name]) for name in SPLIT_NAMES) != len(full):
        raise ValueError("The train, validation and test sets do not cover the full sample.")

    summary = pd.DataFrame(summary_rows)
    summary.attrs["dropped_first_date"] = first_date
    return samples, summary


def _validate_model_sample(sample, value_column):
    """Validate a sample returned by prepare_model_data for one input column."""
    input_unit(value_column)
    lag_column = f"{value_column}_lag"
    required_columns = ["date", "coin", value_column, lag_column, "lag_date"]
    missing_columns = [column for column in required_columns if column not in sample.columns]
    if missing_columns:
        raise ValueError(f"Prepared sample is missing required columns: {missing_columns}")
    validated = sample[required_columns].copy()
    validated["date"] = pd.to_datetime(validated["date"], errors="coerce")
    validated["lag_date"] = pd.to_datetime(validated["lag_date"], errors="coerce")
    for column in (value_column, lag_column):
        validated[column] = pd.to_numeric(validated[column], errors="coerce")
    if validated[required_columns].isna().any().any():
        raise ValueError("Prepared sample contains invalid or missing values.")
    if not np.isfinite(validated[[value_column, lag_column]].to_numpy(dtype=float)).all():
        raise ValueError("Prepared sample contains non-finite values.")
    dates = pd.DatetimeIndex(validated["date"])
    lag_dates = pd.DatetimeIndex(validated["lag_date"])
    if dates.has_duplicates or not dates.is_monotonic_increasing:
        raise ValueError("Prepared response dates must be unique and sorted.")
    if len(dates) == 0 or not lag_dates.equals(dates - pd.Timedelta(days=1)):
        raise ValueError("Prepared lag dates must be the immediately preceding calendar days.")
    if len(dates) > 1 and not dates.equals(pd.date_range(dates.min(), dates.max(), freq="D")):
        raise ValueError("Prepared response dates are not consecutive calendar days.")
    if len(dates) > 1 and not np.array_equal(
        validated[lag_column].to_numpy(dtype=float)[1:],
        validated[value_column].to_numpy(dtype=float)[:-1],
    ):
        raise ValueError("Prepared lagged values do not match the preceding response values.")
    if validated["coin"].isna().any() or validated["coin"].astype(str).nunique() != 1:
        raise ValueError("Prepare one coin series at a time.")
    return validated.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Stage 2: estimation
# ---------------------------------------------------------------------------

def _validate_estimation_settings(config, sample_size):
    state_counts = list(config["k_values"])
    if any(int(k) != k or k < 1 or k > sample_size for k in state_counts):
        raise ValueError("Each candidate state count must be an integer between 1 and the sample size.")
    max_iter = int(config["max_iter"])
    tolerance = float(config["tolerance"])
    n_initializations = int(config["n_initializations"])
    base_seed = int(config["random_seed"])
    if max_iter < 1 or tolerance <= 0 or n_initializations < 1:
        raise ValueError("max_iter, tolerance, and n_initializations must be positive.")
    return state_counts, max_iter, tolerance, n_initializations, base_seed


def order_states_by_volatility(fit, k, extra_keys=()):
    """Relabel states from lowest to highest SD; the fitted model object keeps native labels."""
    state_order = np.argsort(fit["standard_deviations"], kind="stable")
    original_to_sorted = np.empty_like(state_order)
    original_to_sorted[state_order] = np.arange(k)
    # These maps are applied once to filtered/smoothed probability columns in Stage 4.
    fit["sorted_to_original_state"] = state_order.copy()
    fit["original_to_sorted_state"] = original_to_sorted
    for key in ("means", *extra_keys, "standard_deviations"):
        fit[key] = fit[key][state_order]
    fit["transition_matrix"] = fit["transition_matrix"][np.ix_(state_order, state_order)]
    return fit


# --- GWN-HMM ---------------------------------------------------------------

def _fit_gwn_one_state(observations):
    """The one-state model has a closed-form Gaussian maximum-likelihood estimate."""
    mean = float(observations.mean())
    variance = float(np.mean((observations - mean) ** 2))
    standard_deviation = float(np.sqrt(variance))
    log_likelihood = float(
        -0.5 * observations.size * (np.log(2.0 * np.pi * variance) + 1.0)
    )
    fit = {
        "model": None,
        "log_likelihood": log_likelihood,
        "means": np.array([mean]),
        "standard_deviations": np.array([standard_deviation]),
        "transition_matrix": np.array([[1.0]]),
        "iterations": 1,
        "converged": True,
    }
    attempt = {
        "Number of States": 1,
        "Initialization": 1,
        "Convergence Status": "Converged (closed-form Gaussian MLE)",
        "hmmlearn Monitor Converged": "Not applicable (closed-form fit)",
        "Final Log-Likelihood Change": np.nan,
        "Log-Likelihood": log_likelihood,
        "Iterations": 1,
        "Warnings": "",
        "Error Message": "",
    }
    return fit, attempt


def _fit_gwn_single_start(observations, k, initialization, global_variance,
                          max_iter, tolerance, base_seed):
    """Run EM once from a seeded random start; return (fit or None, attempt log row)."""
    from hmmlearn.hmm import GaussianHMM

    run_seed = base_seed + 1009 * k + initialization
    rng = np.random.default_rng(run_seed)
    initial_means = rng.choice(observations, size=k, replace=False)
    initial_persistence = float(rng.uniform(0.65, 0.90))
    initial_transition = np.full(
        (k, k), (1.0 - initial_persistence) / (k - 1), dtype=float
    )
    np.fill_diagonal(initial_transition, initial_persistence)
    initial_startprob = rng.dirichlet(np.ones(k))

    fit = None
    warning_messages = []
    log_likelihood = np.nan
    iterations = 0
    monitor_converged = False
    final_improvement = np.nan
    converged = False
    status = "Failed"
    error_message = ""
    caught = []
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model = GaussianHMM(
                n_components=k,
                covariance_type="diag",
                n_iter=max_iter,
                tol=tolerance,
                random_state=run_seed,
                init_params="",
                params="stmc",
                # Uniform transition priors and zero emission priors give the unregularized ML updates.
                startprob_prior=1.0,
                transmat_prior=1.0,
                means_prior=0.0,
                means_weight=0.0,
                covars_prior=0.0,
                covars_weight=0.0,
            )
            model.startprob_ = initial_startprob
            model.transmat_ = initial_transition
            model.means_ = initial_means.reshape(k, 1)
            model.covars_ = np.full((k, 1), global_variance, dtype=float)
            model.fit(observations.reshape(-1, 1))
            log_likelihood = float(model.score(observations.reshape(-1, 1)))
            history = np.asarray(list(model.monitor_.history), dtype=float)
            iterations = int(model.monitor_.iter)
            monitor_converged = bool(model.monitor_.converged)
            final_improvement = (
                float(history[-1] - history[-2]) if history.size >= 2 else np.nan
            )
            # Allow only a tiny numerical decrease; the main likelihood change must still meet hmmlearn's tolerance.
            numerical_slack = max(1e-10, tolerance * 1e-3)
            likelihood_is_stable = bool(
                np.isfinite(final_improvement)
                and -numerical_slack <= final_improvement < tolerance
            )
            converged = bool(
                monitor_converged
                and np.isfinite(log_likelihood)
                and likelihood_is_stable
            )

            if converged:
                state_variances = np.asarray(model.covars_, dtype=float)[:, 0, 0]
                if not np.isfinite(state_variances).all() or (state_variances <= 0).any():
                    raise ValueError("The fit returned a non-positive or non-finite state variance.")
                fit = {
                    "model": model,
                    "log_likelihood": log_likelihood,
                    "means": np.asarray(model.means_, dtype=float)[:, 0],
                    "standard_deviations": np.sqrt(state_variances),
                    "transition_matrix": np.asarray(model.transmat_, dtype=float),
                    "iterations": iterations,
                    "converged": True,
                }

        warning_messages = [str(item.message) for item in caught]
        if converged:
            status = "Converged"
        else:
            status = "Not converged"
            if not monitor_converged:
                error_message = "hmmlearn monitor did not report convergence."
            elif not likelihood_is_stable:
                error_message = (
                    f"Final likelihood change {final_improvement:.6g} "
                    f"did not meet tolerance {tolerance:g}."
                )
            else:
                error_message = "The final log-likelihood was not finite."

    except Exception as error:
        fit = None
        warning_messages = [str(item.message) for item in caught]
        status = "Failed"
        error_message = f"{error.__class__.__name__}: {error}"

    attempt = {
        "Number of States": k,
        "Initialization": initialization,
        "Convergence Status": status,
        "hmmlearn Monitor Converged": monitor_converged,
        "Final Log-Likelihood Change": final_improvement,
        "Log-Likelihood": log_likelihood,
        "Iterations": iterations,
        "Warnings": " | ".join(warning_messages),
        "Error Message": error_message,
    }
    return fit, attempt


def fit_gwn_hmm(sample, value_column, config):
    """Estimate GWN-HMMs (paper Eq. 1) for every k in config["k_values"] on one input column.

    sample is a train/validation/test frame from prepare_model_data; value_column is
    "price_diff" or "log_return". The lag column is not used by this model. For each k the
    highest-likelihood converged initialization is kept and its states are ordered by SD.
    """
    validated = _validate_model_sample(sample, value_column)
    coin = str(validated["coin"].iloc[0])
    response_dates = pd.DatetimeIndex(validated["date"])
    observations = validated[value_column].to_numpy(dtype=float)
    if observations.size < 2:
        raise ValueError("At least two observations are required for a Gaussian model.")

    global_variance = float(np.var(observations, ddof=0))
    if not np.isfinite(global_variance) or global_variance <= 0:
        raise ValueError(f"{value_column} must have positive variance for Gaussian estimation.")

    state_counts, max_iter, tolerance, n_initializations, base_seed = (
        _validate_estimation_settings(config, observations.size)
    )

    attempt_rows = []
    best_models = {}
    for k in state_counts:
        candidate_fits = []
        if k == 1:
            fit, attempt = _fit_gwn_one_state(observations)
            candidate_fits.append(fit)
            attempt_rows.append(attempt)
        else:
            for initialization in range(1, n_initializations + 1):
                fit, attempt = _fit_gwn_single_start(
                    observations, k, initialization, global_variance,
                    max_iter, tolerance, base_seed,
                )
                if fit is not None:
                    candidate_fits.append(fit)
                attempt_rows.append(attempt)

        if candidate_fits:
            # Select the highest-likelihood converged initialization and order states by volatility.
            best_fit = max(candidate_fits, key=lambda result: result["log_likelihood"])
            best_fit = order_states_by_volatility(best_fit, k)
            best_fit["convergence_status"] = (
                "Converged (closed-form Gaussian MLE)" if k == 1 else "Converged"
            )
            best_models[k] = best_fit
        else:
            best_models[k] = None

    attempts = [
        {"Coin": coin, "Input": value_column, "Model": "GWN-HMM", **attempt}
        for attempt in attempt_rows
    ]
    return {
        "coin": coin,
        "input": value_column,
        "model": "GWN-HMM",
        "response_start": response_dates.min(),
        "response_end": response_dates.max(),
        "nobs": len(observations),
        "best_models": best_models,
        "attempts": attempts,
    }


# --- AR(1)-HMM -------------------------------------------------------------

def _fit_ar1_one_state(coin, response, lagged_response, response_dates):
    """The one-state conditional Gaussian AR(1) model has a closed-form MLE."""
    try:
        design = np.column_stack([np.ones(len(response)), lagged_response])
        coefficients, _, _, _ = np.linalg.lstsq(design, response, rcond=None)
        residuals = response - design @ coefficients
        variance = float(np.mean(residuals ** 2))
        if (
            not np.isfinite(coefficients).all()
            or not np.isfinite(variance)
            or variance <= 0
        ):
            raise ValueError("The one-state AR(1) fit returned invalid coefficients or variance.")

        log_likelihood = float(
            -0.5 * len(response) * (np.log(2.0 * np.pi * variance) + 1.0)
        )
        probability_frame = pd.DataFrame(
            np.ones((len(response), 1)),
            index=response_dates,
            columns=["Original State 0"],
        )
        fit = {
            "model": None,
            "fit_result": None,
            "log_likelihood": log_likelihood,
            "means": np.array([float(coefficients[0])]),
            "ar_coefficients": np.array([float(coefficients[1])]),
            "standard_deviations": np.array([float(np.sqrt(variance))]),
            "transition_matrix": np.array([[1.0]]),
            "filtered_probabilities_native": probability_frame.copy(),
            "smoothed_probabilities_native": probability_frame.copy(),
            "iterations": 1,
            "converged": True,
            "parameter_valid": True,
        }
        attempt = {
            "Coin": coin,
            "Model": "AR(1)-HMM",
            "Number of States": 1,
            "Initialization": 1,
            "Log-Likelihood": log_likelihood,
            "Convergence Status": "Converged (closed-form conditional Gaussian MLE)",
            "Iterations": 1,
            "Final Max Gradient": np.nan,
            "Parameter Valid": True,
            "Warnings": "",
            "Error Message": "",
        }
        return fit, attempt
    except Exception as error:
        attempt = {
            "Coin": coin,
            "Model": "AR(1)-HMM",
            "Number of States": 1,
            "Initialization": 1,
            "Log-Likelihood": np.nan,
            "Convergence Status": "Failed",
            "Iterations": 0,
            "Final Max Gradient": np.nan,
            "Parameter Valid": False,
            "Warnings": "",
            "Error Message": f"{error.__class__.__name__}: {error}",
        }
        return None, attempt


def _extract_ar1_parameters(fit_result, k):
    """Read state-specific intercepts, AR coefficients, SDs and the p_ij transition matrix."""
    fitted_model = fit_result.model
    fitted_params = np.asarray(fit_result.params, dtype=float)
    state_intercepts = []
    state_ar_coefficients = []
    state_standard_deviations = []
    for state in range(k):
        exog_indices = np.asarray(
            fitted_model.parameters[state, "exog"], dtype=int
        ).reshape(-1)
        variance_indices = np.asarray(
            fitted_model.parameters[state, "variance"], dtype=int
        ).reshape(-1)
        state_coefficients = fitted_params[exog_indices]
        state_variance = float(fitted_params[variance_indices][0])
        if state_coefficients.size != 2:
            raise ValueError(
                f"Expected an intercept and one AR coefficient for state {state}."
            )
        state_intercepts.append(float(state_coefficients[0]))
        state_ar_coefficients.append(float(state_coefficients[1]))
        state_standard_deviations.append(float(np.sqrt(state_variance)))

    # statsmodels stores next-state rows and previous-state columns; transpose to p_ij convention.
    transition_values = np.asarray(fit_result.regime_transition, dtype=float)
    if transition_values.ndim == 3:
        if transition_values.shape[2] != 1:
            raise ValueError("Expected a fixed, time-invariant transition matrix.")
        transition_from_to = transition_values[:, :, 0].T
    elif transition_values.ndim == 2:
        transition_from_to = transition_values.T
    else:
        raise ValueError("Unexpected statsmodels transition-matrix shape.")
    return (fitted_params, state_intercepts, state_ar_coefficients,
            state_standard_deviations, transition_from_to)


def _fit_ar1_single_start(coin, endog, exog, response_dates, k, initialization, config,
                          max_iter, tolerance, base_seed):
    """Seeded random search plus Hamilton-filter MLE; return (fit or None, attempt log row)."""
    from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression

    run_seed = base_seed + 1009 * k + initialization
    fit = None
    fit_result = None
    log_likelihood = np.nan
    iterations = 0
    optimizer_converged = False
    parameter_valid = False
    final_max_gradient = np.nan
    warnings_text = ""
    error_messages = []
    caught = []

    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model = MarkovRegression(
                endog=endog,
                k_regimes=k,
                trend="c",
                exog=exog,
                switching_trend=True,
                switching_exog=True,
                switching_variance=True,
                exog_tvtp=None,
                missing="raise",
            )
            fit_result = model.fit(
                method="bfgs",
                maxiter=max_iter,
                gtol=tolerance,
                disp=False,
                em_iter=int(config.get("em_iter", 5)),
                search_reps=1,
                search_iter=int(config.get("search_iter", 5)),
                search_scale=float(config.get("search_scale", 1.0)),
                rng=run_seed,
            )
        warnings_text = " | ".join(str(item.message) for item in caught)
        log_likelihood = float(fit_result.llf)
        mle_diagnostics = fit_result.mle_retvals or {}
        optimizer_converged = bool(mle_diagnostics.get("converged", False))
        # statsmodels' BFGS reports no iteration count ("nit"/"iterations"); fall back to the
        # number of gradient evaluations ("gcalls"), which is close to the BFGS iterations.
        iterations = int(
            mle_diagnostics.get(
                "nit", mle_diagnostics.get("iterations", mle_diagnostics.get("gcalls", 0))
            )
        )
        # Largest absolute gradient at the solution; BFGS stops when it falls below gtol.
        final_gradient = mle_diagnostics.get("gopt")
        if final_gradient is not None and np.size(final_gradient):
            final_max_gradient = float(np.max(np.abs(np.asarray(final_gradient, dtype=float))))

        (fitted_params, state_intercepts, state_ar_coefficients,
         state_standard_deviations, transition_from_to) = _extract_ar1_parameters(fit_result, k)

        transition_valid = bool(
            np.isfinite(transition_from_to).all()
            and (transition_from_to >= -1e-8).all()
            and (transition_from_to <= 1.0 + 1e-8).all()
            and np.allclose(
                transition_from_to.sum(axis=1),
                1.0,
                atol=1e-6,
                rtol=1e-6,
            )
        )
        parameter_valid = bool(
            np.isfinite(log_likelihood)
            and np.isfinite(fitted_params).all()
            and np.isfinite(state_intercepts).all()
            and np.isfinite(state_ar_coefficients).all()
            and np.isfinite(state_standard_deviations).all()
            and (np.asarray(state_standard_deviations) > 0).all()
            and transition_valid
        )
        if not transition_valid:
            error_messages.append(
                "Transition probabilities are non-finite, out of range, or rows do not sum to one."
            )
        if not parameter_valid and not error_messages:
            error_messages.append("One or more estimated parameters are invalid.")

        if optimizer_converged and parameter_valid:
            probability_columns = [f"Original State {state}" for state in range(k)]
            # Probabilities are stored here in native state order; Stage 4 reorders them.
            filtered_probabilities = pd.DataFrame(
                np.asarray(fit_result.filtered_marginal_probabilities, dtype=float),
                index=response_dates,
                columns=probability_columns,
            )
            smoothed_probabilities = pd.DataFrame(
                np.asarray(fit_result.smoothed_marginal_probabilities, dtype=float),
                index=response_dates,
                columns=probability_columns,
            )
            fit = {
                "model": fit_result.model,
                "fit_result": fit_result,
                "log_likelihood": log_likelihood,
                "means": np.asarray(state_intercepts, dtype=float),
                "ar_coefficients": np.asarray(state_ar_coefficients, dtype=float),
                "standard_deviations": np.asarray(state_standard_deviations, dtype=float),
                "transition_matrix": transition_from_to,
                "filtered_probabilities_native": filtered_probabilities,
                "smoothed_probabilities_native": smoothed_probabilities,
                "iterations": iterations,
                "converged": True,
                "parameter_valid": True,
            }
            convergence_status = "Converged"
        elif not optimizer_converged:
            convergence_status = "Not converged"
            optimizer_message = mle_diagnostics.get(
                "task",
                mle_diagnostics.get("warnflag", "Optimizer did not report convergence."),
            )
            error_messages.append(f"Optimizer diagnostic: {optimizer_message}")
        else:
            convergence_status = "Invalid parameters"

    except Exception as error:
        fit = None
        convergence_status = "Failed"
        error_messages.append(f"{error.__class__.__name__}: {error}")
        warnings_text = " | ".join(str(item.message) for item in caught)

    attempt = {
        "Coin": coin,
        "Model": "AR(1)-HMM",
        "Number of States": k,
        "Initialization": initialization,
        "Log-Likelihood": log_likelihood,
        "Convergence Status": convergence_status,
        "Iterations": iterations,
        "Final Max Gradient": final_max_gradient,
        "Parameter Valid": parameter_valid,
        "Warnings": warnings_text,
        "Error Message": " | ".join(error_messages),
    }
    return fit, attempt


def fit_ar1_hmm(sample, value_column, config):
    """Estimate AR(1)-HMMs (paper Eq. 2) for every k in config["k_values"] on one input column.

    sample is a train/validation/test frame from prepare_model_data; the response is
    value_column ("price_diff" or "log_return") and the regressor is its lag column
    built on the full series. The intercept, AR coefficient and variance all switch.
    """
    validated = _validate_model_sample(sample, value_column)
    coin = str(validated["coin"].iloc[0])
    lag_column = f"{value_column}_lag"

    response = validated[value_column].to_numpy(dtype=float)
    lagged_response = validated[lag_column].to_numpy(dtype=float)
    response_dates = pd.DatetimeIndex(validated["date"])

    state_counts, max_iter, tolerance, n_initializations, base_seed = (
        _validate_estimation_settings(config, len(response))
    )

    endog = pd.Series(response, index=response_dates, name=value_column)
    exog = pd.DataFrame({lag_column: lagged_response}, index=response_dates)
    attempts = []
    best_models = {}

    for k in state_counts:
        successful_fits = []
        if k == 1:
            fit, attempt = _fit_ar1_one_state(coin, response, lagged_response, response_dates)
            if fit is not None:
                successful_fits.append(fit)
            attempts.append(attempt)
        else:
            for initialization in range(1, n_initializations + 1):
                fit, attempt = _fit_ar1_single_start(
                    coin, endog, exog, response_dates, k, initialization, config,
                    max_iter, tolerance, base_seed,
                )
                if fit is not None:
                    successful_fits.append(fit)
                attempts.append(attempt)

        if successful_fits:
            # Keep the best converged, valid initialization and sort all state outputs by volatility.
            best_fit = max(successful_fits, key=lambda result: result["log_likelihood"])
            best_fit = order_states_by_volatility(best_fit, k, extra_keys=("ar_coefficients",))
            best_fit["convergence_status"] = (
                "Converged (closed-form conditional Gaussian MLE)"
                if k == 1 else "Converged"
            )
            best_fit["convergence_diagnostics"] = [
                attempt for attempt in attempts
                if attempt["Coin"] == coin and attempt["Number of States"] == k
            ]
            best_models[k] = best_fit
        else:
            best_models[k] = None

    # Put the input name next to the coin in every diagnostic row.
    attempts = [
        {"Coin": attempt["Coin"], "Input": value_column,
         **{key: value for key, value in attempt.items() if key != "Coin"}}
        for attempt in attempts
    ]
    return {
        "coin": coin,
        "input": value_column,
        "model": "AR(1)-HMM",
        "response_start": response_dates.min(),
        "response_end": response_dates.max(),
        "nobs": len(response),
        "best_models": best_models,
        "attempts": attempts,
    }


# ---------------------------------------------------------------------------
# Stage 3: parameter summaries
# ---------------------------------------------------------------------------

def gwn_attempts_table(results):
    """One row per GWN initialization (full diagnostic log); results = {(coin, input): result}."""
    return pd.DataFrame([
        attempt
        for result in results.values()
        for attempt in result["attempts"]
    ])


def ar1_attempts_table(results):
    """One row per AR(1) initialization (full diagnostic log); results = {(coin, input): result}."""
    return pd.DataFrame([
        attempt
        for result in results.values()
        for attempt in result["attempts"]
    ])


def initialization_overview(attempts, k_column="Number of States",
                            status_column="Convergence Status",
                            loglik_column="Log-Likelihood"):
    """Compact convergence summary per coin, input, model and k, shown instead of the full log."""
    rows = []
    group_columns = ["Coin", "Input", "Model", k_column]
    for (coin, input_name, model_name, k), group in attempts.groupby(group_columns, sort=False):
        converged = group[status_column].astype(str).str.startswith("Converged")
        loglik = pd.to_numeric(group.loc[converged, loglik_column], errors="coerce")
        rows.append({
            "Coin": coin,
            "Input": input_name,
            "Model": model_name,
            "Number of States": int(k),
            "Initializations": len(group),
            "Converged": int(converged.sum()),
            "Best Log-Likelihood": loglik.max() if len(loglik) else np.nan,
            "Worst Converged Log-Likelihood": loglik.min() if len(loglik) else np.nan,
        })
    return pd.DataFrame(rows)


def gwn_parameter_table(results, k_values):
    """Ordered state means and SDs for every GWN candidate (paper Tables 9-11)."""
    parameter_rows = []
    for result in results.values():
        coin, input_name = result["coin"], result["input"]
        unit = input_unit(input_name)
        for k in k_values:
            fit = result["best_models"][k]
            if fit is None:
                parameter_rows.append({
                    "Coin": coin,
                    "Input": input_name,
                    "Number of States": k,
                    "State (ordered by SD)": "Not available",
                    "Original Model State": "Not available",
                    "Log-Likelihood": np.nan,
                    "Estimated Mean": np.nan,
                    "Estimated Standard Deviation": np.nan,
                    "Unit": unit,
                    "Convergence Status": "No converged fit",
                    "Observations": result["nobs"],
                })
                continue

            for state_index, (original_state_index, mean, standard_deviation) in enumerate(
                zip(
                    fit["sorted_to_original_state"],
                    fit["means"],
                    fit["standard_deviations"],
                ),
                start=1,
            ):
                parameter_rows.append({
                    "Coin": coin,
                    "Input": input_name,
                    "Number of States": k,
                    "State (ordered by SD)": f"State {state_index}",
                    "Original Model State": f"State {int(original_state_index) + 1}",
                    "Log-Likelihood": fit["log_likelihood"],
                    "Estimated Mean": mean,
                    "Estimated Standard Deviation": standard_deviation,
                    "Unit": unit,
                    "Convergence Status": fit["convergence_status"],
                    "Observations": result["nobs"],
                })
    return pd.DataFrame(parameter_rows)


def ar1_summary_tables(results, k_values):
    """Fit summary and ordered state parameters for every AR(1) candidate (paper Tables 15-17)."""
    fit_summary_rows = []
    state_parameter_rows = []
    for result in results.values():
        coin, input_name = result["coin"], result["input"]
        unit = input_unit(input_name)
        for k in k_values:
            fit = result["best_models"][k]
            successful_initializations = sum(
                attempt["Convergence Status"].startswith("Converged")
                for attempt in result["attempts"]
                if attempt["Number of States"] == k
            )
            fit_summary_rows.append({
                "Coin": coin,
                "Input": input_name,
                "Model": "AR(1)-HMM",
                "Number of States": k,
                "Number of Observations": result["nobs"],
                "Log-Likelihood": fit["log_likelihood"] if fit is not None else np.nan,
                "Convergence Status": fit["convergence_status"] if fit is not None else "No converged fit",
                "Successful Initializations": successful_initializations,
            })

            if fit is None:
                state_parameter_rows.append({
                    "Coin": coin,
                    "Input": input_name,
                    "Model": "AR(1)-HMM",
                    "Number of States": k,
                    "State": "Not available",
                    "Intercept": np.nan,
                    "AR(1) Coefficient": np.nan,
                    "Standard Deviation": np.nan,
                    "Unit": unit,
                    "Original State ID": "Not available",
                })
                continue

            for ordered_state, (original_state, intercept, ar_coefficient, standard_deviation) in enumerate(
                zip(
                    fit["sorted_to_original_state"],
                    fit["means"],
                    fit["ar_coefficients"],
                    fit["standard_deviations"],
                ),
                start=1,
            ):
                state_parameter_rows.append({
                    "Coin": coin,
                    "Input": input_name,
                    "Model": "AR(1)-HMM",
                    "Number of States": k,
                    "State": f"State {ordered_state}",
                    "Intercept": intercept,
                    "AR(1) Coefficient": ar_coefficient,
                    "Standard Deviation": standard_deviation,
                    "Unit": unit,
                    "Original State ID": int(original_state),
                })
    return pd.DataFrame(fit_summary_rows), pd.DataFrame(state_parameter_rows)


def transition_table(fit, k, row_label, column_label):
    """Transition matrix in volatility order; rows are origin states, columns destinations."""
    state_names = [f"State {index}" for index in range(1, k + 1)]
    table = pd.DataFrame(fit["transition_matrix"], index=state_names, columns=state_names)
    table.index.name = row_label
    table.columns.name = column_label
    return table


# ---------------------------------------------------------------------------
# Stage 4: state probabilities
# ---------------------------------------------------------------------------

def validate_probability_matrix(values, expected_shape, label):
    """Validate probabilities and normalize only small numerical rounding drift."""
    probabilities = np.asarray(values, dtype=float)
    if probabilities.shape != expected_shape or not np.isfinite(probabilities).all():
        raise ValueError(f"{label}: probability values have an invalid shape or non-finite entries.")
    tolerance = 1e-8
    if (probabilities < -tolerance).any() or (probabilities > 1.0 + tolerance).any():
        raise ValueError(f"{label}: probabilities fall outside [0, 1].")
    probabilities = np.clip(probabilities, 0.0, 1.0)
    row_sums = probabilities.sum(axis=1)
    if (row_sums <= 0).any() or not np.allclose(row_sums, 1.0, atol=tolerance, rtol=tolerance):
        raise ValueError(f"{label}: state probabilities do not sum to one.")
    return probabilities / row_sums[:, None]


def _logsumexp(values):
    """Stable log-sum-exp for forward filtering."""
    values = np.asarray(values, dtype=float)
    maximum = np.max(values)
    if not np.isfinite(maximum):
        return -np.inf
    return float(maximum + np.log(np.exp(values - maximum).sum()))


def gwn_filtered_probabilities(model, observations):
    """Apply the forward recursion using the fitted Gaussian emissions and transition matrix."""
    values = np.asarray(observations, dtype=float).reshape(-1)
    means = np.asarray(model.means_, dtype=float).reshape(-1)
    covariance = np.asarray(model.covars_, dtype=float)
    variances = covariance[:, 0, 0] if covariance.ndim == 3 else covariance.reshape(len(means), -1)[:, 0]
    transition = np.asarray(model.transmat_, dtype=float)
    initial = np.asarray(model.startprob_, dtype=float)
    k = len(means)
    if transition.shape != (k, k) or len(variances) != k or len(values) == 0:
        raise ValueError("The fitted GWN-HMM parameters have incompatible dimensions.")
    if not np.isfinite(variances).all() or (variances <= 0).any():
        raise ValueError("The fitted GWN-HMM variances must be finite and positive.")
    if not np.allclose(transition.sum(axis=1), 1.0, atol=1e-8, rtol=1e-8):
        raise ValueError("The fitted GWN-HMM transition rows do not sum to one.")
    if not np.isclose(initial.sum(), 1.0, atol=1e-8, rtol=1e-8):
        raise ValueError("The fitted GWN-HMM initial probabilities do not sum to one.")

    log_emission = -0.5 * (
        np.log(2.0 * np.pi * variances)[None, :]
        + (values[:, None] - means[None, :]) ** 2 / variances[None, :]
    )
    log_transition = np.full((k, k), -np.inf)
    np.log(transition, out=log_transition, where=transition > 0)
    log_initial = np.full(k, -np.inf)
    np.log(initial, out=log_initial, where=initial > 0)

    filtered = np.empty((len(values), k), dtype=float)
    current = log_initial + log_emission[0]
    normalizer = _logsumexp(current)
    if not np.isfinite(normalizer):
        raise ValueError("The GWN-HMM filter could not normalize its first observation.")
    filtered[0] = np.exp(current - normalizer)
    for t in range(1, len(values)):
        predicted = np.array([
            _logsumexp(current + log_transition[:, state])
            for state in range(k)
        ])
        current = predicted + log_emission[t]
        normalizer = _logsumexp(current)
        if not np.isfinite(normalizer):
            raise ValueError(f"The GWN-HMM filter could not normalize observation {t}.")
        filtered[t] = np.exp(current - normalizer)
    return validate_probability_matrix(filtered, (len(values), k), "GWN filtered probabilities")


def reorder_state_probabilities(values, sorted_to_original_state, label):
    """Apply the saved volatility-based native-state mapping exactly once."""
    order = np.asarray(sorted_to_original_state, dtype=int)
    k = values.shape[1]
    if sorted(order.tolist()) != list(range(k)):
        raise ValueError(f"{label}: saved state ordering is not a valid permutation.")
    ordered = values[:, order]
    return validate_probability_matrix(ordered, (values.shape[0], k), label)


def classify_state_probabilities(probabilities):
    """Assign a state only when its probability is strictly greater than 0.5."""
    probabilities = np.asarray(probabilities, dtype=float)
    maxima = probabilities.max(axis=1)
    winners = probabilities.argmax(axis=1)
    labels = np.full(len(probabilities), "Uncertain", dtype=object)
    identified = maxima > 0.5
    labels[identified] = [f"State {state + 1}" for state in winners[identified]]
    return labels


def native_state_probabilities(model_name, fit, dates, observations, coin, k):
    """Return (filtered, smoothed) probabilities in the fitted model's native state order."""
    expected_shape = (len(dates), k)
    if model_name == "GWN-HMM" and k == 1:
        # The closed-form one-state fit has no hmmlearn object; its state probability is 1.
        ones = np.ones(expected_shape)
        return ones, ones.copy()
    if model_name == "GWN-HMM":
        fitted_model = fit["model"]
        if fitted_model is None:
            raise ValueError(f"{coin}, GWN-HMM k={k}: fitted model object is missing.")
        smoothed_native = validate_probability_matrix(
            fitted_model.predict_proba(observations.reshape(-1, 1)),
            expected_shape,
            f"{coin} GWN-HMM k={k} smoothed",
        )
        filtered_native = gwn_filtered_probabilities(fitted_model, observations)
        return filtered_native, smoothed_native

    filtered_frame = fit.get("filtered_probabilities_native")
    smoothed_frame = fit.get("smoothed_probabilities_native")
    expected_columns = [f"Original State {state}" for state in range(k)]
    if filtered_frame is None or smoothed_frame is None:
        raise ValueError(f"{coin}, AR(1)-HMM k={k}: saved probabilities are missing.")
    if (
        not filtered_frame.columns.equals(pd.Index(expected_columns))
        or not smoothed_frame.columns.equals(pd.Index(expected_columns))
    ):
        raise ValueError(f"{coin}, AR(1)-HMM k={k}: native probability columns are inconsistent.")
    if (
        not pd.DatetimeIndex(filtered_frame.index).equals(dates)
        or not pd.DatetimeIndex(smoothed_frame.index).equals(dates)
    ):
        raise ValueError(f"{coin}, AR(1)-HMM k={k}: probability dates do not match its response sample.")
    filtered_native = validate_probability_matrix(
        filtered_frame.to_numpy(dtype=float), expected_shape,
        f"{coin} AR(1)-HMM k={k} filtered",
    )
    smoothed_native = validate_probability_matrix(
        smoothed_frame.to_numpy(dtype=float), expected_shape,
        f"{coin} AR(1)-HMM k={k} smoothed",
    )
    return filtered_native, smoothed_native


def state_probability_frame(model_name, fit, dates, observations, coin, k, input_name):
    """Return validated filtered and smoothed probabilities in volatility order."""
    filtered_native, smoothed_native = native_state_probabilities(
        model_name, fit, dates, observations, coin, k
    )
    order = fit["sorted_to_original_state"]
    filtered = reorder_state_probabilities(
        filtered_native, order, f"{coin} {model_name} k={k} filtered"
    )
    smoothed = reorder_state_probabilities(
        smoothed_native, order, f"{coin} {model_name} k={k} smoothed"
    )
    output = pd.DataFrame({
        "date": dates, "coin": coin, "input": input_name, "model": model_name, "n_states": k,
        "state_ordering": "Ascending estimated standard deviation; State 1 is lowest",
    })
    # One column per fitted state; columns up to MIN_EXPORTED_STATES stay blank beyond k so
    # models with k <= 4 share one export layout, and k > 4 keeps all of its states.
    for state_index in range(max(k, MIN_EXPORTED_STATES)):
        if state_index < k:
            output[f"smoothed_p_state_{state_index + 1}"] = smoothed[:, state_index]
            output[f"filtered_p_state_{state_index + 1}"] = filtered[:, state_index]
        else:
            output[f"smoothed_p_state_{state_index + 1}"] = np.nan
            output[f"filtered_p_state_{state_index + 1}"] = np.nan
    return output


def identify_regimes(probability_frames, probability_type="both"):
    """Add regime labels to estimated probabilities using the strict > 0.5 rule.

    probability_frames may be one frame or a mapping of model keys to frames. Set
    probability_type to "filtered", "smoothed", or "both".
    """
    if probability_type not in {"filtered", "smoothed", "both"}:
        raise ValueError("probability_type must be 'filtered', 'smoothed', or 'both'.")
    is_mapping = isinstance(probability_frames, dict)
    items = probability_frames.items() if is_mapping else [(None, probability_frames)]
    identified = {}
    for key, probability_frame in items:
        output = probability_frame.copy()
        for method in ("filtered", "smoothed"):
            if probability_type not in ("both", method):
                continue
            columns = [column for column in output.columns if column.startswith(f"{method}_p_state_")]
            if not columns:
                raise ValueError(f"No {method} state-probability columns were found.")
            columns = sorted(columns, key=lambda column: int(column.rsplit("_", 1)[1]))
            values = output[columns].to_numpy(dtype=float)
            if any(output[column].isna().any() for column in columns[: int(output["n_states"].iloc[0])]):
                raise ValueError(f"No {method} state probabilities are available.")
            state_count = int(output["n_states"].iloc[0])
            values = values[:, :state_count]
            values = validate_probability_matrix(
                values, (len(output), state_count), f"{method} regime identification"
            )
            output[f"{method}_state_label"] = classify_state_probabilities(values)
        identified[key] = output
    return identified if is_mapping else identified[None]


def collect_state_probabilities(result, sample, k_values, probabilities, fits, status_rows):
    """Estimate and collect Stage 4 probabilities without assigning regime labels.

    result comes from fit_gwn_hmm or fit_ar1_hmm and sample is the frame it was fitted on.
    probabilities and fits are filled in place, keyed by (coin, input, model, k).
    """
    coin, input_name, model_name = result["coin"], result["input"], result["model"]
    validated = _validate_model_sample(sample, input_name)
    dates = pd.DatetimeIndex(validated["date"])
    observations = validated[input_name].to_numpy(dtype=float)
    if (
        len(dates) != result["nobs"]
        or dates.min() != pd.Timestamp(result["response_start"])
        or dates.max() != pd.Timestamp(result["response_end"])
    ):
        raise ValueError(f"{coin}, {input_name}, {model_name}: sample does not match the fitted result.")
    for k in k_values:
        fit = result["best_models"].get(k)
        status = {
            "Coin": coin, "Input": input_name, "Model": model_name, "Number of States": k,
            "Observations": len(dates), "Start Date": dates.min(), "End Date": dates.max(),
        }
        if fit is None:
            status_rows.append({**status, "Status": "No converged valid fit; probabilities unavailable"})
            continue
        key = (coin, input_name, model_name, k)
        fits[key] = fit
        probabilities[key] = state_probability_frame(
            model_name, fit, dates, observations, coin, k, input_name
        )
        status_rows.append({**status, "Status": fit.get("convergence_status", "Converged")})


# ---------------------------------------------------------------------------
# In-sample model selection (AIC / BIC)
# ---------------------------------------------------------------------------

MODEL_ORDER = {"GWN-HMM": 0, "AR(1)-HMM": 1}


def count_model_parameters(model_name, k):
    """Count free parameters, including implementation-specific initial probabilities."""
    transition_parameters = k * (k - 1)
    if model_name == "GWN-HMM":
        # hmmlearn estimates k-1 initial probabilities when k > 1; k=1 has a fixed initial state.
        initial_probability_parameters = k - 1
        return 2 * k + transition_parameters + initial_probability_parameters
    if model_name == "AR(1)-HMM":
        # statsmodels uses steady-state initial probabilities implied by the transition matrix.
        return 3 * k + transition_parameters
    raise ValueError(f"Unsupported model name: {model_name}")


def _fit_is_valid(model_name, fit, k):
    fit_is_valid = bool(
        fit.get("converged", False)
        and np.isfinite(float(fit["log_likelihood"]))
        and len(fit["means"]) == k
        and len(fit["standard_deviations"]) == k
        and np.isfinite(np.asarray(fit["means"], dtype=float)).all()
        and np.isfinite(np.asarray(fit["standard_deviations"], dtype=float)).all()
        and (np.asarray(fit["standard_deviations"], dtype=float) > 0).all()
    )
    if model_name == "AR(1)-HMM":
        fit_is_valid = bool(
            fit_is_valid
            and fit.get("parameter_valid", False)
            and len(fit["ar_coefficients"]) == k
            and np.isfinite(np.asarray(fit["ar_coefficients"], dtype=float)).all()
        )
    return fit_is_valid


def model_comparison_table(results_by_model, k_values):
    """AIC and BIC per model, input and k on identical response dates (paper Tables 3 and 7).

    results_by_model = {"GWN-HMM": {(coin, input): result}, "AR(1)-HMM": {...}}; one model
    alone is also accepted. Both models are fitted on samples from prepare_model_data, so
    their response dates must match exactly; this is checked before any value is compared.
    """
    comparison_rows = []
    sample_by_series = {}
    for model_name, results in results_by_model.items():
        if model_name not in MODEL_ORDER:
            raise ValueError(f"Unsupported model name: {model_name}")
        for result in results.values():
            coin, input_name = result["coin"], result["input"]
            sample_key = (result["nobs"], pd.Timestamp(result["response_start"]),
                          pd.Timestamp(result["response_end"]))
            previous = sample_by_series.setdefault((coin, input_name), sample_key)
            if previous != sample_key:
                raise ValueError(
                    f"{coin}, {input_name}: models were fitted on different samples; "
                    "AIC and BIC are not comparable."
                )
            n_observations = result["nobs"]
            for k in k_values:
                fit = result["best_models"].get(k)
                log_likelihood = np.nan
                aic = np.nan
                bic = np.nan
                parameter_count = count_model_parameters(model_name, k)

                if fit is None:
                    attempt_rows = [row for row in result["attempts"] if row["Number of States"] == k]
                    successful_count = sum(
                        row["Convergence Status"].startswith("Converged")
                        for row in attempt_rows
                    )
                    convergence_status = (
                        f"No converged valid fit ({successful_count}/{len(attempt_rows)} initializations)"
                    )
                elif not _fit_is_valid(model_name, fit, k):
                    convergence_status = "Invalid fit; excluded from selection"
                else:
                    log_likelihood = float(fit["log_likelihood"])
                    aic = 2 * parameter_count - 2 * log_likelihood
                    bic = parameter_count * np.log(n_observations) - 2 * log_likelihood
                    convergence_status = fit.get("convergence_status", "Converged")

                comparison_rows.append({
                    "Coin": coin,
                    "Input": input_name,
                    "Model": model_name,
                    "Number of States": k,
                    "Number of Observations": n_observations,
                    "Log-Likelihood": log_likelihood,
                    "Number of Parameters": parameter_count,
                    "AIC": aic,
                    "BIC": bic,
                    "Convergence Status": convergence_status,
                    "Lowest AIC": "",
                    "Lowest BIC": "",
                })

    comparison = pd.DataFrame(comparison_rows)
    if not comparison.empty:
        comparison["_model_order"] = comparison["Model"].map(MODEL_ORDER)
        comparison["_input_order"] = comparison["Input"].map({name: i for i, name in enumerate(INPUT_UNITS)})
        comparison = (
            comparison
            .sort_values(["Coin", "_input_order", "_model_order", "Number of States"])
            .drop(columns=["_model_order", "_input_order"])
            .reset_index(drop=True)
        )
    return comparison


def mark_criterion_minima(comparison):
    """Mark the AIC/BIC minimum within each coin and input (ties stay marked).

    Likelihoods of different inputs are not comparable, so minima are never taken across
    inputs. Returns (table, short summary, report summary).
    """
    comparison = comparison.copy()
    selection_rows = []
    report_rows = []
    for (coin, input_name), series_rows in comparison.groupby(["Coin", "Input"], sort=False):
        for criterion in ("AIC", "BIC"):
            eligible = series_rows.loc[np.isfinite(series_rows[criterion])]
            if eligible.empty:
                selection_rows.append({
                    "Coin": coin, "Input": input_name,
                    "Criterion": f"Lowest {criterion}",
                    "Selection": "Unavailable: no converged valid model",
                })
                report_rows.append({
                    "Coin": coin, "Input": input_name, "Criterion": criterion,
                    "Selected Model": "Unavailable", "Number of States": np.nan,
                    "Minimum Value": np.nan,
                })
                continue

            minimum = float(eligible[criterion].min())
            winners = eligible.loc[
                np.isclose(eligible[criterion].to_numpy(dtype=float), minimum, rtol=1e-10, atol=1e-10)
            ]
            for index in winners.index:
                comparison.loc[index, f"Lowest {criterion}"] = "Selected"
            labels = [
                f"{row['Model']}, k={int(row['Number of States'])}"
                for _, row in winners.iterrows()
            ]
            selection_rows.append({
                "Coin": coin, "Input": input_name,
                "Criterion": f"Lowest {criterion}",
                "Selection": "; ".join(labels),
            })
            for _, winner in winners.iterrows():
                report_rows.append({
                    "Coin": coin, "Input": input_name, "Criterion": criterion,
                    "Selected Model": winner["Model"],
                    "Number of States": int(winner["Number of States"]),
                    "Minimum Value": minimum,
                })
    return comparison, pd.DataFrame(selection_rows), pd.DataFrame(report_rows)


# ---------------------------------------------------------------------------
# Stage 5: regime identification and characteristics
# ---------------------------------------------------------------------------

def regime_characteristics(probabilities, fits):
    """State parameters, transitions, durations and identified-day counts for every fit."""
    characteristics_rows = []
    transition_rows = []
    identification_rows = []

    for key, probability_frame in probabilities.items():
        coin, input_name, model_name, k = key
        unit = input_unit(input_name)
        fit = fits[key]
        n_observations = len(probability_frame)
        smoothed_labels = probability_frame["smoothed_state_label"]
        uncertain_count = int(smoothed_labels.eq("Uncertain").sum())
        identified_count = n_observations - uncertain_count

        identification_rows.append({
            "Coin": coin, "Input": input_name, "Model": model_name, "Number of States": k,
            "Observations": n_observations, "Identified Days": identified_count,
            "Identified Days (%)": 100.0 * identified_count / n_observations,
            "Uncertain Days": uncertain_count,
            "Uncertain Days (%)": 100.0 * uncertain_count / n_observations,
        })

        means = np.asarray(fit["means"], dtype=float)
        standard_deviations = np.asarray(fit["standard_deviations"], dtype=float)
        transition = np.asarray(fit["transition_matrix"], dtype=float)
        ar_coefficients = (
            np.asarray(fit["ar_coefficients"], dtype=float)
            if model_name == "AR(1)-HMM" else np.full(k, np.nan)
        )
        if (
            transition.shape != (k, k)
            or not np.isfinite(transition).all()
            or (transition < -1e-8).any()
            or (transition > 1.0 + 1e-8).any()
            or not np.allclose(transition.sum(axis=1), 1.0, atol=1e-6, rtol=1e-6)
        ):
            raise ValueError(f"{coin}, {model_name}, k={k}: transition matrix is invalid.")

        for state_index in range(k):
            state = f"State {state_index + 1}"
            state_days = int(smoothed_labels.eq(state).sum())
            p_ss = float(transition[state_index, state_index])
            # Model-implied average duration AT_s = 1 / (1 - p_ss).
            expected_duration = np.inf if np.isclose(p_ss, 1.0) else 1.0 / (1.0 - p_ss)
            characteristics_rows.append({
                "Coin": coin, "Input": input_name, "Model": model_name,
                "Number of States": k, "State": state,
                "Estimated Mean / Intercept": means[state_index],
                "Estimated Standard Deviation": standard_deviations[state_index],
                "Unit": unit,
                "AR(1) Coefficient": ar_coefficients[state_index],
                "Self-Transition Probability": p_ss,
                "Model-Implied Average State Duration (Days)": expected_duration,
                "Identified Days": state_days,
                "Identified Days (%)": 100.0 * state_days / n_observations,
                "Uncertain Days": uncertain_count,
                "Uncertain Days (%)": 100.0 * uncertain_count / n_observations,
            })
            for destination in range(k):
                transition_rows.append({
                    "Coin": coin, "Input": input_name, "Model": model_name, "Number of States": k,
                    "From State": state, "To State": f"State {destination + 1}",
                    "Transition Probability": transition[state_index, destination],
                })

    return (
        pd.DataFrame(characteristics_rows),
        pd.DataFrame(transition_rows),
        pd.DataFrame(identification_rows),
    )


STATE_COLORS = {1: "#4C78A8", 2: "#72B7B2", 3: "#F2CF5B", 4: "#E45756", 5: "#B279A2"}
UNCERTAIN_COLOR = "#B8B8B8"


def plot_regime_bands(coin, input_name, model_name, probabilities, close_by_date, k_values,
                      label_column="smoothed_state_label"):
    """Close price with background bands from volatility-ordered regime labels.

    close_by_date is the Series from close_by_date(model_input). label_column selects the
    smoothed (default, retrospective) or filtered labels.
    """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    k_values = list(k_values)
    if not k_values:
        raise ValueError("k_values must contain at least one state count.")
    fig, axes = plt.subplots(
        len(k_values), 1, figsize=(15, max(3.5 * len(k_values), 4)),
        sharex=True, constrained_layout=False, squeeze=False,
    )
    axes = axes[:, 0]
    states_seen = set()
    uncertain_seen = False

    for axis, k in zip(axes, k_values):
        probability_frame = probabilities.get((coin, input_name, model_name, k))
        axis.set_title(f"{coin.upper()} {model_name} on {input_name}, k={k}")
        axis.set_ylabel("Close Price (USD)")
        axis.grid(axis="y", alpha=0.25)
        if probability_frame is None:
            axis.text(0.5, 0.5, "No converged valid fit available",
                      transform=axis.transAxes, ha="center", va="center")
            continue

        probability_frame = probability_frame.sort_values("date").reset_index(drop=True)
        dates = pd.DatetimeIndex(probability_frame["date"])
        if dates.has_duplicates or not dates.is_monotonic_increasing:
            raise ValueError(f"{coin}, {model_name}, k={k}: plotting dates are invalid.")
        missing_dates = dates.difference(close_by_date.index)
        if len(missing_dates):
            raise ValueError(
                f"{coin}, {model_name}, k={k}: Close data do not cover all probability dates."
            )
        close_values = close_by_date.reindex(dates).to_numpy(dtype=float)

        # Shade contiguous daily label segments; the right edge is exclusive.
        labels = probability_frame[label_column].to_numpy(dtype=object)
        boundaries = np.r_[0, np.flatnonzero(labels[1:] != labels[:-1]) + 1, len(labels)]
        for start, stop in zip(boundaries[:-1], boundaries[1:]):
            label = labels[start]
            if label == "Uncertain":
                color = UNCERTAIN_COLOR
                uncertain_seen = True
            else:
                state_number = int(label.split()[-1])
                if state_number not in STATE_COLORS:
                    raise ValueError(
                        f"No regime color is defined for State {state_number}; extend STATE_COLORS."
                    )
                color = STATE_COLORS[state_number]
                states_seen.add(state_number)
            axis.axvspan(
                dates[start],
                dates[stop - 1] + pd.Timedelta(days=1),
                color=color,
                alpha=0.23,
                linewidth=0,
            )
        axis.plot(dates, close_values, color="#202020", linewidth=1.15, zorder=3)

    axes[-1].set_xlabel("Date")
    handles = [Line2D([0], [0], color="#202020", linewidth=1.4, label="Close Price")]
    handles.extend(
        Patch(facecolor=STATE_COLORS[state], alpha=0.4, label=f"State {state}")
        for state in sorted(states_seen)
    )
    if uncertain_seen:
        handles.append(Patch(facecolor=UNCERTAIN_COLOR, alpha=0.45, label="Uncertain"))
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.025),
        ncol=max(1, min(len(handles), 5)),
        frameon=False,
        borderaxespad=0.0,
    )
    fig.subplots_adjust(bottom=0.20, top=0.96, hspace=0.42)
    return fig


def close_returns_for_dates(close, coin, dates):
    """Close-to-Close percentage returns on each date, aligned by exact calendar date."""
    available_close = close.dropna().to_numpy(dtype=float)
    if not np.isfinite(available_close).all() or (available_close <= 0).any():
        raise ValueError(f"{coin}: Close data contain non-finite or non-positive non-missing values.")

    dates = pd.DatetimeIndex(dates)
    prior_dates = dates - pd.Timedelta(days=1)
    missing_dates = dates.union(prior_dates).difference(close.index)
    if len(missing_dates):
        raise ValueError(f"{coin}: Close data do not cover model dates and their prior calendar days.")

    current = close.reindex(dates).to_numpy(dtype=float)
    previous = close.reindex(prior_dates).to_numpy(dtype=float)
    valid = np.isfinite(current) & np.isfinite(previous) & (current > 0) & (previous > 0)
    returns = np.full(len(dates), np.nan, dtype=float)
    returns[valid] = 100.0 * (current[valid] / previous[valid] - 1.0)
    return pd.Series(returns, index=dates, name="daily_return_pct")


def _observed_episodes(labels, dates, k):
    """Lengths of uninterrupted runs per state; Uncertain dates and calendar gaps end a run."""
    episodes = {f"State {state + 1}": [] for state in range(k)}
    current_label, run_length = None, 0
    for index, label in enumerate(labels):
        consecutive = index > 0 and dates[index] == dates[index - 1] + pd.Timedelta(days=1)
        if label == current_label and consecutive:
            run_length += 1
            continue
        if current_label in episodes and run_length:
            episodes[current_label].append(run_length)
        if label in episodes:
            current_label, run_length = label, 1
        else:
            current_label, run_length = None, 0
    if current_label in episodes and run_length:
        episodes[current_label].append(run_length)
    return episodes


def direction_and_duration_tables(probabilities, fits, close_by_coin):
    """Realized return profile per state and observed episode durations.

    close_by_coin = {coin: close_by_date(model_input)}; the loaded input still contains the
    first date dropped from the model sample, so every model date has a prior-day Close.
    """
    direction_rows = []
    duration_rows = []
    coins = list(dict.fromkeys(key[0] for key in probabilities))
    for coin in coins:
        model_frames = [
            frame for (frame_coin, _, _, _), frame in probabilities.items()
            if frame_coin == coin
        ]
        if not model_frames:
            continue
        all_dates = pd.DatetimeIndex(sorted({
            pd.Timestamp(date) for frame in model_frames for date in frame["date"]
        }))
        coin_returns = close_returns_for_dates(close_by_coin[coin], coin, all_dates)

        for (frame_coin, input_name, model_name, k), frame in probabilities.items():
            if frame_coin != coin:
                continue
            fit = fits[(coin, input_name, model_name, k)]
            unit = input_unit(input_name)
            dates = pd.DatetimeIndex(frame["date"])
            returns = coin_returns.reindex(dates).to_numpy(dtype=float)
            labels = frame["smoothed_state_label"].to_numpy(dtype=object)
            means = np.asarray(fit["means"], dtype=float)

            for state_index in range(k):
                state = f"State {state_index + 1}"
                selected = labels == state
                values = returns[selected & np.isfinite(returns)]
                n_returns = len(values)
                direction_rows.append({
                    "Coin": coin, "Input": input_name, "Model": model_name,
                    "Number of States": k, "State": state,
                    "Estimated Mean / AR(1) Intercept": means[state_index],
                    "Unit": unit,
                    "Valid Daily Return Days": n_returns,
                    "Mean Daily Return (%)": float(np.mean(values)) if n_returns else np.nan,
                    "Median Daily Return (%)": float(np.median(values)) if n_returns else np.nan,
                    "Positive Return Days (%)": 100.0 * np.mean(values > 0) if n_returns else np.nan,
                    "Negative Return Days (%)": 100.0 * np.mean(values < 0) if n_returns else np.nan,
                    "Zero Return Days (%)": 100.0 * np.mean(values == 0) if n_returns else np.nan,
                    "Daily Return Standard Deviation (%)": float(np.std(values, ddof=1)) if n_returns > 1 else np.nan,
                    "Mean Absolute Daily Return (%)": float(np.mean(np.abs(values))) if n_returns else np.nan,
                    "Identified Regime Days": int(selected.sum()),
                })

            for state, lengths in _observed_episodes(labels, dates, k).items():
                duration_rows.append({
                    "Coin": coin, "Input": input_name, "Model": model_name,
                    "Number of States": k, "State": state,
                    "Number of Regime Episodes": len(lengths),
                    "Average Observed Episode Duration (Days)": float(np.mean(lengths)) if lengths else np.nan,
                    "Median Observed Episode Duration (Days)": float(np.median(lengths)) if lengths else np.nan,
                    "Maximum Observed Episode Duration (Days)": int(max(lengths)) if lengths else np.nan,
                })
    return pd.DataFrame(direction_rows), pd.DataFrame(duration_rows)


# ---------------------------------------------------------------------------
# GWN vs AR(1) agreement
# ---------------------------------------------------------------------------

def _empty_agreement_row(coin, input_name, k, status):
    return {
        "Coin": coin, "Input": input_name, "Number of States": k, "Common Dates": 0,
        "Both Identified Dates": 0, "Agreement Dates": 0,
        "Overall State Agreement Rate (%)": np.nan,
        "Agreement Rate Among Both Identified (%)": np.nan,
        "GWN Uncertain Dates": np.nan, "AR(1) Uncertain Dates": np.nan,
        "Either Model Uncertain Dates": np.nan,
        "Status": status,
    }


def model_agreement(probabilities, k_values):
    """Compare GWN and AR(1) smoothed labels per coin, input and k on shared dates.

    Uncertain dates never count as agreement. Matrices are keyed by (coin, input, k).
    """
    summary_rows = []
    matrices = {}
    matrix_report_rows = []
    series_keys = list(dict.fromkeys((key[0], key[1]) for key in probabilities))

    for coin, input_name in series_keys:
        for k in k_values:
            gwn = probabilities.get((coin, input_name, "GWN-HMM", k))
            ar = probabilities.get((coin, input_name, "AR(1)-HMM", k))
            if gwn is None or ar is None:
                summary_rows.append(_empty_agreement_row(
                    coin, input_name, k, "Unavailable: one or both fits did not converge"))
                continue
            gwn_labels = gwn.set_index("date")["smoothed_state_label"]
            ar_labels = ar.set_index("date")["smoothed_state_label"]
            if gwn_labels.index.has_duplicates or ar_labels.index.has_duplicates:
                raise ValueError(f"{coin}, k={k}: duplicate labels prevent agreement analysis.")
            common_dates = gwn_labels.index.intersection(ar_labels.index).sort_values()
            if common_dates.empty:
                summary_rows.append(_empty_agreement_row(coin, input_name, k, "Unavailable: no common dates"))
                continue

            paired = pd.DataFrame({
                "GWN State": gwn_labels.reindex(common_dates).to_numpy(),
                "AR(1) State": ar_labels.reindex(common_dates).to_numpy(),
            }, index=common_dates)
            if paired.isna().any().any():
                raise ValueError(f"{coin}, k={k}: missing labels remain after date alignment.")
            gwn_uncertain = paired["GWN State"].eq("Uncertain")
            ar_uncertain = paired["AR(1) State"].eq("Uncertain")
            both_identified = ~gwn_uncertain & ~ar_uncertain
            agreed = both_identified & paired["GWN State"].eq(paired["AR(1) State"])
            n_both = int(both_identified.sum())
            n_agreed = int(agreed.sum())
            summary_rows.append({
                "Coin": coin, "Input": input_name, "Number of States": k,
                "Common Dates": len(common_dates),
                "Both Identified Dates": n_both, "Agreement Dates": n_agreed,
                "Overall State Agreement Rate (%)": 100.0 * n_agreed / len(common_dates),
                "Agreement Rate Among Both Identified (%)": 100.0 * n_agreed / n_both if n_both else np.nan,
                "GWN Uncertain Dates": int(gwn_uncertain.sum()),
                "AR(1) Uncertain Dates": int(ar_uncertain.sum()),
                "Either Model Uncertain Dates": int((~both_identified).sum()),
                "Status": "Available",
            })

            states = [f"State {i + 1}" for i in range(k)]
            matrix = pd.crosstab(paired.loc[both_identified, "GWN State"],
                                 paired.loc[both_identified, "AR(1) State"])
            matrix = matrix.reindex(index=states, columns=states, fill_value=0)
            matrix.index.name = "GWN State"
            matrix.columns = [f"AR State {i + 1}" for i in range(k)]
            matrices[(coin, input_name, k)] = matrix
            matrix_report = matrix.reset_index()
            matrix_report.insert(0, "Number of States", k)
            matrix_report.insert(0, "Input", input_name)
            matrix_report.insert(0, "Coin", coin)
            matrix_report_rows.append(matrix_report)

    matrix_report = (
        pd.concat(matrix_report_rows, ignore_index=True, sort=False)
        if matrix_report_rows else pd.DataFrame()
    )
    return pd.DataFrame(summary_rows), matrices, matrix_report


# ---------------------------------------------------------------------------
# Export and report
# ---------------------------------------------------------------------------

MIN_EXPORTED_STATES = 4


def probability_columns(max_states=MIN_EXPORTED_STATES):
    """Export column order with smoothed and filtered probabilities for states 1..max_states."""
    max_states = max(int(max_states), MIN_EXPORTED_STATES)
    return [
        "date", "coin", "input", "model", "n_states", "smoothed_state_label", "filtered_state_label",
        *[f"smoothed_p_state_{state}" for state in range(1, max_states + 1)],
        *[f"filtered_p_state_{state}" for state in range(1, max_states + 1)],
        "state_ordering",
    ]


PROBABILITY_COLUMNS = probability_columns()


def export_state_probabilities(probabilities, output_dir, file_stem="regime_probabilities",
                               file_name=None):
    """Write state probabilities with every input, model and state count; return the file paths.

    By default one CSV per coin is written as <coin>_<file_stem>.csv. When file_name is
    given, all coins are written to that single file instead (the coin column identifies
    them) and the result is {"all": path}.
    """
    combined = (
        pd.concat(probabilities.values(), ignore_index=True)
        if probabilities
        else pd.DataFrame(columns=PROBABILITY_COLUMNS)
    )
    export_columns = probability_columns(
        max((int(key[3]) for key in probabilities), default=MIN_EXPORTED_STATES)
    )
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    coins = list(dict.fromkeys(key[0] for key in probabilities))
    groups = [("all", coins)] if file_name is not None else [(coin, [coin]) for coin in coins]
    for group_key, group_coins in groups:
        coin_export = combined.loc[combined["coin"].isin(group_coins)].copy()
        coin_export["_input_order"] = coin_export["input"].map({name: i for i, name in enumerate(INPUT_UNITS)})
        coin_export["_model_order"] = coin_export["model"].map(MODEL_ORDER)
        coin_export = (
            coin_export.sort_values(["coin", "_input_order", "_model_order", "n_states", "date"])
            .drop(columns=["_input_order", "_model_order"])
            .loc[:, export_columns]
        )
        export_path = output_dir / (file_name if file_name is not None else f"{group_key}_{file_stem}.csv")
        coin_export.to_csv(export_path, index=False, date_format="%Y-%m-%d")
        paths[group_key] = export_path
    return paths


def export_training_log(model_name, results, config, output_path, overwrite=False):
    """Export initialization diagnostics with the sample and configuration used.

    results = {(coin, input): result} or one estimator result. The sample dates and size
    come from each result. If the destination exists, a numbered filename is chosen
    unless overwrite=True.
    """
    if model_name not in MODEL_ORDER:
        raise ValueError("model_name must be 'GWN-HMM' or 'AR(1)-HMM'.")
    if isinstance(results, dict) and "attempts" in results:
        result_items = [results]
    elif isinstance(results, dict):
        result_items = list(results.values())
    else:
        raise TypeError("results must be an estimator result or a (coin, input)-to-result mapping.")

    split_dates = config.get("split_dates", {})
    config_fields = {
        "Config run_name": config.get("run_name", ""),
        "Config train_end": split_dates.get("train_end", ""),
        "Config validation_end": split_dates.get("validation_end", ""),
        "Config k_values": ",".join(str(k) for k in config.get("k_values", [])),
        "Config random_seed": config.get("random_seed"),
        "Config max_iter": config.get("max_iter"),
        "Config tolerance": config.get("tolerance"),
        "Config n_initializations": config.get("n_initializations"),
        "Config em_iter": config.get("em_iter", np.nan) if model_name == "AR(1)-HMM" else np.nan,
        "Config search_reps": 1 if model_name == "AR(1)-HMM" else np.nan,
        "Config search_iter": config.get("search_iter", np.nan) if model_name == "AR(1)-HMM" else np.nan,
        "Config search_scale": config.get("search_scale", np.nan) if model_name == "AR(1)-HMM" else np.nan,
    }

    rows = []
    for result in result_items:
        if result.get("model") != model_name:
            raise ValueError(f"A {result.get('model')} result was passed to the {model_name} log.")
        for attempt in result.get("attempts", []):
            row = dict(attempt)
            row.update({
                "Sample Start Date": result["response_start"],
                "Sample End Date": result["response_end"],
                "Sample Size": result["nobs"],
                **config_fields,
            })
            rows.append(row)
    log_frame = pd.DataFrame(rows)

    destination = Path(output_path)
    if not destination.suffix:
        destination = destination.with_suffix(".csv")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and not overwrite:
        base, suffix = destination.stem, destination.suffix or ".csv"
        index = 2
        while destination.exists():
            destination = destination.with_name(f"{base}_{index}{suffix}")
            index += 1
    log_frame.to_csv(destination, index=False, date_format="%Y-%m-%d")
    return destination


def markdown_table(frame):
    """Render a DataFrame as a Markdown table with four-decimal floats."""
    if frame.empty:
        return "_No results available._"
    headers = [str(column) for column in frame.columns]
    rows = []
    for values in frame.itertuples(index=False, name=None):
        formatted = []
        for value in values:
            if pd.isna(value):
                text = ""
            elif isinstance(value, (float, np.floating)):
                if np.isposinf(value):
                    text = "Infinity"
                elif np.isneginf(value):
                    text = "-Infinity"
                else:
                    text = f"{value:.4f}"
            elif isinstance(value, (pd.Timestamp, np.datetime64)):
                text = pd.Timestamp(value).strftime("%Y-%m-%d")
            else:
                text = str(value)
            formatted.append(text.replace("|", "\\|").replace("\n", " "))
        rows.append(formatted)
    separator = ["---"] * len(headers)
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(separator) + " |",
    ]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(lines)


def build_regime_report(model_status, selection_summary, characteristics, transitions,
                        identification_summary, direction_volatility, observed_duration,
                        agreement_summary, agreement_matrix_report, figure_paths,
                        probability_paths):
    """Assemble the univariate Markdown report from the current results."""
    figure_summary = pd.DataFrame([
        {"Coin": coin, "Model": model, "File": path.name}
        for (coin, model), path in figure_paths.items()
    ])
    csv_summary = pd.DataFrame([
        {"Coin": coin, "File": path.name}
        for coin, path in probability_paths.items()
    ])
    matrix_display = agreement_matrix_report.copy()
    for column in matrix_display.columns:
        if column.startswith("AR State "):
            matrix_display[column] = matrix_display[column].map(
                lambda value: "" if pd.isna(value) else str(int(value))
            )

    content = [
        "# Cryptocurrency Market Regime Identification Report",
        "",
        "## 1. Data & Model Overview",
        "",
        "The models are estimated on the training set of the prepared daily inputs (price differences and log returns). One-day lags are built on the full series before splitting and the first observation is dropped, so GWN-HMM and AR(1)-HMM use exactly the same response dates. Only converged valid fits have probability and state-characteristic results.",
        "",
        markdown_table(model_status),
        "",
        "## 2. Model Selection Summary",
        "",
        "The following table summarizes the lowest available in-sample AIC and BIC for each coin and input. Likelihoods of different inputs are not comparable, so minima are taken within each input only; the input itself is chosen on the validation set. These criteria measure in-sample fit relative to model complexity and are not forecast evaluation metrics.",
        "",
        markdown_table(selection_summary),
        "",
        "## 3. Regime Characteristics",
        "",
        "Parameters and identified-day counts are reported for each state of every successfully fitted model and state count. AR(1) intercepts and AR coefficients are separate conditional parameters; the intercept is not an unconditional mean price change.",
        "",
        markdown_table(characteristics),
        "",
        "## 4. Transition Probabilities & Average Duration",
        "",
        "Transition rows identify the previous state and columns identify the next state. Model-implied average duration is $1/(1-p_{ss})$, based on the estimated self-transition probability. This expectation is distinct from observed consecutive runs, which are not calculated in this module.",
        "",
        markdown_table(transitions),
        "",
        "## 5. Regime Identification Summary",
        "",
        "Historical labels use smoothed probabilities and require a state probability strictly greater than 0.5. Days without such a probability remain Uncertain.",
        "",
        markdown_table(identification_summary),
        "",
        "## 6. Regime Direction & Volatility Characteristics",
        "",
        "Daily returns are Close-to-Close percentage changes matched to the model label on the return date. The model mean or AR(1) intercept is a fitted parameter in the unit of its input, not an observed return. Return summaries use valid daily observations within each identified state; positive and negative percentages use that valid-return count as their denominator.",
        "",
        markdown_table(direction_volatility),
        "",
        "Positive, negative, and zero return percentages are mutually exclusive shares of the same valid-return sample and sum to 100% before display rounding.",
        "",
        "## 7. Observed Regime Duration",
        "",
        "Episode statistics describe uninterrupted smoothed state labels. Uncertain dates and calendar gaps break episodes. These observed durations are distinct from the transition-based model-implied average duration above.",
        "",
        markdown_table(observed_duration),
        "",
        "## 8. Model Agreement",
        "",
        "Agreement is evaluated on dates shared by both models. The overall rate divides matching identified states by all common dates, so dates uncertain for either model do not count as agreements. The conditional rate uses only dates both models identify. Confusion matrices include only jointly identified dates; uncertain counts are listed separately.",
        "",
        markdown_table(agreement_summary),
        "",
        "### State Agreement / Confusion Matrices",
        "",
        markdown_table(matrix_display),
        "",
        "## 9. Visualization Files",
        "",
        markdown_table(figure_summary),
        "",
        "Probability exports are saved separately by coin:",
        "",
        markdown_table(csv_summary),
        "",
        "## 10. Data and Model Limitations",
        "",
        "- Smoothed probabilities use the full sample and are appropriate for retrospective analysis, not real-time signals or direct use in a look-ahead-free backtest.",
        "- Filtered probabilities condition on observations available through each date, but the fitted parameters here use the full sample. Strict real-time assessment requires rolling or expanding-window parameter estimation.",
        "- Close values missing from CM were filled from Yahoo Finance (no forward fill); mixing two price sources may slightly affect the estimated probabilities and regime labels.",
        "- Daily price differences are absolute changes in USD. Their magnitude grows with the asset price level, so price-difference states may partly reflect price-level eras rather than market conditions; log returns are estimated alongside as the scale-free alternative.",
        "- The first observation has no lag and is dropped for both models, so GWN-HMM and AR(1)-HMM share identical response dates in all charts and exports.",
        "- States are numbered by ascending estimated standard deviation. No Bull/Bear or other economic labels are assigned.",
        "",
        "The probability CSV contains native fitted-model outputs, not a team-standardized state classification. Its smoothed and filtered columns are distinct, state columns follow ascending estimated volatility, and unused state columns remain blank.",
    ]
    return "\n".join(content) + "\n"


# ---------------------------------------------------------------------------
# Experiment tracking: run folders, configuration, results, models, experiment log
# ---------------------------------------------------------------------------
#
# Layout written by save_experiment_run():
#
#   outputs/
#   ├── experiment_log.csv          one row per (run, model, coin, input, k); append-only
#   ├── hmm_gwn/run_001/ ...
#   └── hmm_ar1/run_001/
#       ├── config.json
#       ├── training_log.csv
#       ├── model_comparison.csv
#       ├── parameters.csv
#       ├── state_probabilities.csv
#       ├── regime_plot_<coin>_<input>.png
#       └── models/
#           ├── <coin>_<input>_k<k>.pkl          full fitted object (library-version dependent)
#           ├── <coin>_<input>_k<k>_params.json  plain parameters (version independent)
#           └── model_manifest.csv
#
# Existing run folders are never overwritten or deleted.

MODEL_DIR_NAMES = {"GWN-HMM": "hmm_gwn", "AR(1)-HMM": "hmm_ar1"}
INPUT_DISPLAY_NAMES = {"price_diff": "Price Difference", "log_return": "Log Return"}
EXPERIMENT_LOG_NAME = "experiment_log.csv"
EXPERIMENT_LOG_KEY = ["Run ID", "Model Type", "Coin", "Input Type", "K"]
TRACKED_PACKAGES = ["numpy", "pandas", "scipy", "statsmodels", "hmmlearn", "matplotlib"]


def _json_safe(value):
    """Convert numpy, pandas and path objects into plain JSON values (NaN becomes null)."""
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return [_json_safe(item) for item in value.tolist()]
    if isinstance(value, (pd.Timestamp, np.datetime64)):
        return None if pd.isna(value) else pd.Timestamp(value).strftime("%Y-%m-%d")
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    return value


def _write_json(path, payload):
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(_json_safe(payload), handle, indent=2, ensure_ascii=False)
        handle.write("\n")


def create_run_dir(output_root, model_name):
    """Create the next unique run folder (run_001, run_002, ...) for one model.

    The folder is created with exist_ok=False, so an existing run is never reused or
    overwritten; if the candidate ID already exists, the next free number is taken.
    Returns (run_id, run_dir).
    """
    if model_name not in MODEL_DIR_NAMES:
        raise ValueError(f"Unsupported model name: {model_name}")
    model_dir = Path(output_root) / MODEL_DIR_NAMES[model_name]
    model_dir.mkdir(parents=True, exist_ok=True)
    existing_numbers = [
        int(match.group(1))
        for path in model_dir.iterdir()
        if path.is_dir() and (match := re.fullmatch(r"run_(\d+)", path.name))
    ]
    number = max(existing_numbers, default=0) + 1
    for _ in range(1000):
        run_id = f"run_{number:03d}"
        run_dir = model_dir / run_id
        try:
            run_dir.mkdir(exist_ok=False)
            return run_id, run_dir
        except FileExistsError:
            number += 1
    raise RuntimeError(f"Could not create a unique run folder in {model_dir}.")


def data_fingerprint(input_path):
    """Identify the exact model-input file used: path, SHA-256, rows, date range, modified time."""
    input_path = Path(input_path)
    if not input_path.is_file():
        raise FileNotFoundError(f"Model input file not found: {input_path}")
    digest = hashlib.sha256()
    with open(input_path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    dates = pd.to_datetime(pd.read_csv(input_path, usecols=["date"])["date"], errors="coerce")
    return {
        "file": input_path.name,
        "path": input_path.as_posix(),
        "sha256": digest.hexdigest(),
        "rows": int(len(dates)),
        "first_date": dates.min(),
        "last_date": dates.max(),
        "modified_time": datetime.fromtimestamp(input_path.stat().st_mtime).isoformat(timespec="seconds"),
        "source": "Exported by model_hmm/paper4_model_data.ipynb from the cleaned CM Close series "
                  "(missing CM values filled from Yahoo Finance; no forward fill).",
    }


def environment_info():
    """Python and main library versions, recorded with every run and saved model."""
    versions = {}
    for package in TRACKED_PACKAGES:
        try:
            versions[package] = importlib_metadata.version(package)
        except importlib_metadata.PackageNotFoundError:
            versions[package] = "not installed"
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": versions,
    }


def estimation_settings(model_name, config):
    """Fixed estimation settings of this module, recorded for reproducibility.

    These describe the code in the estimation functions above; they are documentation
    only and must be updated by hand if that code changes.
    """
    seed_rule = "run seed = random_seed + 1009 * k + initialization (initialization = 1..n)"
    selection = "Highest log-likelihood among converged, valid initializations; states then ordered by ascending SD."
    if model_name == "GWN-HMM":
        return {
            "equation": "d_t = mu(s) + sigma(s) * eps_t (paper Eq. 1)",
            "library": "hmmlearn GaussianHMM",
            "algorithm": "EM (Baum-Welch), unregularized maximum likelihood",
            "covariance_type": "diag",
            "estimated_parameters": "start probabilities, transition matrix, means, variances",
            "initial_means": "k distinct random draws from the observations",
            "initial_variances": "sample variance of the observations for every state",
            "initial_transition": "self-transition drawn from U(0.65, 0.90); remaining mass split equally",
            "initial_start_probabilities": "Dirichlet(1, ..., 1)",
            "convergence_rule": "hmmlearn monitor converged, finite log-likelihood, final change within tolerance",
            "k_equals_1": "closed-form Gaussian MLE",
            "max_iter": config.get("max_iter"),
            "tolerance": config.get("tolerance"),
            "seed_rule": seed_rule,
            "selection": selection,
        }
    if model_name == "AR(1)-HMM":
        return {
            "equation": "d_t = mu(s) + a(s) * d_(t-1) + sigma(s) * eps_t (paper Eq. 2)",
            "library": "statsmodels MarkovRegression",
            "specification": "trend='c', exog=one-day lag, switching_trend, switching_exog, switching_variance",
            "algorithm": "EM warm-up, random start search, then BFGS maximum likelihood (Hamilton filter)",
            "optimizer": "bfgs",
            "max_iter": config.get("max_iter"),
            "gtol": config.get("tolerance"),
            "em_iter": config.get("em_iter", 5),
            "search_reps": 1,
            "search_iter": config.get("search_iter", 5),
            "search_scale": config.get("search_scale", 1.0),
            "initial_state_probabilities": "steady state implied by the transition matrix",
            "k_equals_1": "closed-form conditional Gaussian MLE (OLS)",
            "seed_rule": seed_rule,
            "selection": selection,
        }
    raise ValueError(f"Unsupported model name: {model_name}")


def parameter_table(probabilities, fits):
    """State parameters with the full transition row per state, in volatility order.

    Combines regime_characteristics() (mean / intercept, SD, AR coefficient, self-transition,
    average duration, identified days) with columns "Transition to State j". probabilities
    must already carry regime labels from identify_regimes().
    """
    characteristics, transitions, _ = regime_characteristics(probabilities, fits)
    if characteristics.empty:
        return characteristics
    keys = ["Coin", "Input", "Model", "Number of States"]
    wide = transitions.pivot_table(
        index=[*keys, "From State"], columns="To State",
        values="Transition Probability", aggfunc="first",
    )
    wide.columns = [f"Transition to {state}" for state in wide.columns]
    wide = wide.reset_index().rename(columns={"From State": "State"})
    return characteristics.merge(wide, on=[*keys, "State"], how="left", validate="one_to_one")


def save_fitted_models(run_dir, results, environment=None):
    """Save every best valid fit in two forms and return a manifest table.

    - <coin>_<input>_k<k>.pkl: the complete fit (hmmlearn model / statsmodels results).
      Pickle files load reliably only with the same library versions, recorded inside.
    - <coin>_<input>_k<k>_params.json: plain parameters in volatility order, independent of
      library versions; enough to recompute filtered probabilities and forecasts.
    Candidates without a converged valid fit are listed in the manifest, never skipped silently.
    """
    environment = environment or environment_info()
    models_dir = Path(run_dir) / "models"
    models_dir.mkdir(exist_ok=False)
    manifest_rows = []
    for result in results.values():
        coin, input_name, model_name = result["coin"], result["input"], result["model"]
        for k, fit in result["best_models"].items():
            stem = f"{coin}_{input_name}_k{k}"
            row = {
                "Coin": coin, "Input Type": input_name, "Model Type": model_name, "K": k,
                "Pickle File": "", "Pickle Status": "", "Params File": "", "Params Status": "",
            }
            if fit is None:
                row.update({"Pickle Status": "Not saved: no converged valid fit",
                            "Params Status": "Not saved: no converged valid fit"})
                manifest_rows.append(row)
                continue

            header = {
                "coin": coin, "input": input_name, "model": model_name, "k": k,
                "training_start": result["response_start"], "training_end": result["response_end"],
                "training_observations": result["nobs"], "environment": environment,
            }
            params = {
                **header,
                "state_ordering": "Ascending estimated standard deviation; State 1 is lowest",
                "log_likelihood": fit["log_likelihood"],
                "convergence_status": fit.get("convergence_status", ""),
                "means_or_intercepts": fit["means"],
                "standard_deviations": fit["standard_deviations"],
                "ar_coefficients": fit.get("ar_coefficients"),
                "transition_matrix_from_row_to_column": fit["transition_matrix"],
                "sorted_to_original_state": fit.get("sorted_to_original_state"),
                "unit": input_unit(input_name),
            }
            fitted_model = fit.get("model")
            if model_name == "GWN-HMM" and fitted_model is not None:
                order = np.asarray(fit["sorted_to_original_state"], dtype=int)
                params["start_probabilities"] = np.asarray(fitted_model.startprob_, dtype=float)[order]
            elif model_name == "GWN-HMM":
                params["start_probabilities"] = [1.0]
            else:
                params["start_probabilities"] = "steady state implied by the transition matrix"

            params_path = models_dir / f"{stem}_params.json"
            _write_json(params_path, params)
            row.update({"Params File": params_path.name, "Params Status": "Saved"})

            pickle_path = models_dir / f"{stem}.pkl"
            try:
                with open(pickle_path, "xb") as handle:
                    pickle.dump({**header, "fit": fit}, handle, protocol=pickle.HIGHEST_PROTOCOL)
                row.update({"Pickle File": pickle_path.name, "Pickle Status": "Saved"})
            except Exception as error:
                # The JSON parameters above remain the reproducible fallback.
                if pickle_path.exists() and pickle_path.stat().st_size == 0:
                    pickle_path.unlink()
                row.update({"Pickle Status": f"Failed ({error.__class__.__name__}: {error}); use the params JSON"})
            manifest_rows.append(row)

    manifest = pd.DataFrame(manifest_rows)
    manifest.to_csv(models_dir / "model_manifest.csv", index=False)
    return manifest


def load_fitted_model(pickle_path):
    """Load a pickled fit saved by save_fitted_models and warn if library versions differ."""
    with open(pickle_path, "rb") as handle:
        payload = pickle.load(handle)
    saved = payload.get("environment", {}).get("packages", {})
    current = environment_info()["packages"]
    differences = {name: (saved[name], current.get(name)) for name in saved if saved[name] != current.get(name)}
    if differences:
        warnings.warn(f"Library versions differ from the saved model (saved, current): {differences}")
    return payload


def append_experiment_log(output_root, rows):
    """Append rows to outputs/experiment_log.csv without overwriting or duplicating records.

    A row is a duplicate when Run ID, Model Type, Coin, Input Type and K already exist.
    Different runs with the same settings are kept, since reruns are valid experiments.
    Returns (path, rows added, rows skipped).
    """
    log_path = Path(output_root) / EXPERIMENT_LOG_NAME
    new_rows = pd.DataFrame(rows)
    if new_rows.empty:
        return log_path, 0, 0
    missing_key = [column for column in EXPERIMENT_LOG_KEY if column not in new_rows.columns]
    if missing_key:
        raise ValueError(f"Experiment log rows are missing key columns: {missing_key}")

    if log_path.is_file():
        existing = pd.read_csv(log_path, dtype=str, keep_default_na=False)
        existing_keys = set(map(tuple, existing[EXPERIMENT_LOG_KEY].astype(str).to_numpy()))
    else:
        existing = pd.DataFrame()
        existing_keys = set()
    new_keys = new_rows[EXPERIMENT_LOG_KEY].astype(str).apply(tuple, axis=1)
    is_new = ~new_keys.isin(existing_keys) & ~new_keys.duplicated()
    to_add = new_rows.loc[is_new]
    if to_add.empty:
        return log_path, 0, int((~is_new).sum())

    if existing.empty:
        combined = to_add
    else:
        combined = pd.concat([existing, to_add.astype(object)], ignore_index=True, sort=False)
    # Write to a temporary file first so an interrupted write never damages the existing log.
    temporary_path = log_path.with_suffix(".csv.tmp")
    combined.to_csv(temporary_path, index=False, date_format="%Y-%m-%d")
    os.replace(temporary_path, log_path)
    return log_path, int(is_new.sum()), int((~is_new).sum())


def save_experiment_run(model_name, results, probabilities, fits, config, input_dir,
                        close_by_coin, output_root):
    """Save one complete training experiment into a new run folder and log it.

    model_name    "GWN-HMM" or "AR(1)-HMM"
    results       {(coin, input): result} from fit_gwn_hmm / fit_ar1_hmm
    probabilities labelled probabilities from collect_state_probabilities + identify_regimes
    fits          the fits dictionary filled by collect_state_probabilities
    config        the notebook CONFIG (k_values, random_seed, n_initializations, max_iter,
                  tolerance, split_dates, run_name, and the AR search settings)
    input_dir     folder of the <coin>_model_input.csv files used for training
    close_by_coin {coin: close_by_date(model_input)} for the regime charts
    output_root   model_hmm/outputs

    All tables and charts are built before the run folder is created; the experiment log
    is appended last, so it only lists runs whose files were written. Nothing existing is
    overwritten. Returns a summary dictionary with the run ID, folder and file paths.
    """
    import matplotlib.pyplot as plt

    if model_name not in MODEL_DIR_NAMES:
        raise ValueError(f"Unsupported model name: {model_name}")
    if not results:
        raise ValueError("No training results were supplied.")
    for result in results.values():
        if result.get("model") != model_name:
            raise ValueError(f"A {result.get('model')} result was passed to save a {model_name} run.")
    for key, frame in probabilities.items():
        if key[2] != model_name:
            raise ValueError(f"Probabilities for {key[2]} were passed to save a {model_name} run.")
        if "smoothed_state_label" not in frame.columns or "filtered_state_label" not in frame.columns:
            raise ValueError("Probabilities have no regime labels; call identify_regimes() first.")
    k_values = list(config["k_values"])
    output_root = Path(output_root)
    created_at = datetime.now().isoformat(timespec="seconds")
    environment = environment_info()
    series_keys = [(result["coin"], result["input"]) for result in results.values()]
    coins = list(dict.fromkeys(coin for coin, _ in series_keys))
    fingerprints = {coin: data_fingerprint(Path(input_dir) / f"{coin}_model_input.csv") for coin in coins}

    # Build every table and chart first, so a failure leaves no half-written run folder.
    comparison = model_comparison_table({model_name: results}, k_values)
    comparison, _, _ = mark_criterion_minima(comparison)
    parameters = parameter_table(probabilities, fits)
    figures = {}
    for coin, input_name in series_keys:
        figures[(coin, input_name)] = plot_regime_bands(
            coin, input_name, model_name, probabilities, close_by_coin[coin], k_values
        )

    run_id, run_dir = create_run_dir(output_root, model_name)
    files = {}
    try:
        config_payload = {
            "run_id": run_id,
            "run_name": config.get("run_name", ""),
            "created_at": created_at,
            "model_type": model_name,
            "coins": coins,
            "input_types": {name: INPUT_DISPLAY_NAMES.get(name, name)
                            for name in dict.fromkeys(input_name for _, input_name in series_keys)},
            "k_values": k_values,
            "random_seed": config.get("random_seed"),
            "n_initializations": config.get("n_initializations"),
            "max_iter": config.get("max_iter"),
            "tolerance": config.get("tolerance"),
            "estimation_settings": estimation_settings(model_name, config),
            "split_dates": config.get("split_dates", {}),
            "training_data": [
                {"coin": result["coin"], "input": result["input"],
                 "start": result["response_start"], "end": result["response_end"],
                 "observations": result["nobs"]}
                for result in results.values()
            ],
            "data_source": fingerprints,
            "environment": environment,
            "notebook_config": config,
        }
        files["config"] = run_dir / "config.json"
        _write_json(files["config"], config_payload)

        files["training_log"] = export_training_log(
            model_name, results, config, run_dir / "training_log.csv", overwrite=False
        )
        files["model_comparison"] = run_dir / "model_comparison.csv"
        comparison.to_csv(files["model_comparison"], index=False)
        files["parameters"] = run_dir / "parameters.csv"
        parameters.to_csv(files["parameters"], index=False)
        files["state_probabilities"] = export_state_probabilities(
            probabilities, run_dir, file_name="state_probabilities.csv"
        )["all"]
        for (coin, input_name), figure in figures.items():
            path = run_dir / f"regime_plot_{coin}_{input_name}.png"
            figure.savefig(path, dpi=150, bbox_inches="tight")
            files[f"regime_plot_{coin}_{input_name}"] = path
        manifest = save_fitted_models(run_dir, results, environment)
        files["model_manifest"] = run_dir / "models" / "model_manifest.csv"
    finally:
        for figure in figures.values():
            plt.close(figure)

    # One experiment-log row per coin, input and k; appended only after all files exist.
    log_rows = []
    result_by_series = {(result["coin"], result["input"]): result for result in results.values()}
    for _, row in comparison.iterrows():
        result = result_by_series[(row["Coin"], row["Input"])]
        attempts = [attempt for attempt in result["attempts"] if attempt["Number of States"] == row["Number of States"]]
        converged = sum(str(attempt["Convergence Status"]).startswith("Converged") for attempt in attempts)
        log_rows.append({
            "Run ID": run_id,
            "Run Name": config.get("run_name", ""),
            "Created At": created_at,
            "Model Type": model_name,
            "Coin": row["Coin"],
            "Input Type": row["Input"],
            "K": int(row["Number of States"]),
            "Training Start": pd.Timestamp(result["response_start"]).strftime("%Y-%m-%d"),
            "Training End": pd.Timestamp(result["response_end"]).strftime("%Y-%m-%d"),
            "Training Observations": result["nobs"],
            "Random Seed": config.get("random_seed"),
            "Number of Initializations": config.get("n_initializations"),
            "Converged Initializations": f"{converged}/{len(attempts)}",
            "Convergence Status": row["Convergence Status"],
            "Best Log-Likelihood": row["Log-Likelihood"],
            "Number of Parameters": row["Number of Parameters"],
            "AIC": row["AIC"],
            "BIC": row["BIC"],
            "Lowest AIC Within Input": row["Lowest AIC"],
            "Lowest BIC Within Input": row["Lowest BIC"],
            "Data SHA-256": fingerprints[row["Coin"]]["sha256"][:12],
            "Result Folder": f"outputs/{MODEL_DIR_NAMES[model_name]}/{run_id}",
        })
    log_path, added, skipped = append_experiment_log(output_root, log_rows)

    return {
        "run_id": run_id,
        "run_dir": run_dir,
        "files": files,
        "model_manifest": manifest,
        "experiment_log": log_path,
        "experiment_log_rows_added": added,
        "experiment_log_rows_skipped": skipped,
    }


# ---------------------------------------------------------------------------
# Rolling-window validation (paper Section 4)
# ---------------------------------------------------------------------------
#
# For every validation day t, the model used was estimated on the most recent
# window_length observations that end before the current refit block starts, so only past
# data are used. Models are re-estimated at the start of every refit block (daily, weekly
# or monthly); within a block the parameters stay fixed and the filtered state
# probabilities are updated day by day with the forward recursion. Re-estimation calls the
# unchanged fit_gwn_hmm(), so validation uses exactly the training method.
#
# Out of sample only filtered probabilities are used (smoothed probabilities use future
# observations). The one-day-ahead forecast made at day t-1 for day t is
#     d_hat_t = sum_s mu(s) * P(s_t = s | data up to t-1),
#     P(s_t | data up to t-1) = filtered_(t-1) @ T,
# i.e. paper Eq. (5) with the filtered probabilities propagated one step by the transition
# matrix. Forecasts are converted to a Close-price forecast so both inputs are comparable:
#     price_diff: P_hat_t = P_(t-1) + d_hat_t;   log_return: P_hat_t = P_(t-1) * exp(r_hat_t).

VALIDATION_DIR_NAMES = {"GWN-HMM": "hmm_gwn_validation", "AR(1)-HMM": "hmm_ar1_validation"}
VALIDATION_LOG_NAME = "validation_log.csv"
REFIT_PERIODS = {"daily": "D", "weekly": "W", "monthly": "M"}


def _rolling_settings(settings):
    """Validate the rolling-validation settings from the notebook."""
    required = ["k_values", "window_length", "refit_frequency", "n_initializations",
                "max_iter", "tolerance", "random_seed"]
    missing = [key for key in required if key not in settings]
    if missing:
        raise ValueError(f"Validation settings are missing: {missing}")
    if settings["refit_frequency"] not in REFIT_PERIODS:
        raise ValueError(f"refit_frequency must be one of {list(REFIT_PERIODS)}.")
    window_length = int(settings["window_length"])
    if window_length < 2:
        raise ValueError("window_length must be at least 2.")
    fit_config = {key: settings[key] for key in
                  ("k_values", "n_initializations", "max_iter", "tolerance", "random_seed")}
    return window_length, REFIT_PERIODS[settings["refit_frequency"]], fit_config


def _rolling_filtered_probabilities(fit, k, observations, label):
    """Filtered probabilities in volatility order for a fitted GWN-HMM (k = 1 is trivially one)."""
    if k == 1:
        return np.ones((len(observations), 1))
    native = gwn_filtered_probabilities(fit["model"], observations)
    return reorder_state_probabilities(native, fit["sorted_to_original_state"], label)


def rolling_window_gwn(full_sample, input_name, settings, verbose=True, evaluation_split="validation"):
    """Rolling-window out-of-sample validation of the GWN-HMM for every k in settings.

    full_sample is samples["full"] from prepare_model_data (it carries the close price and
    the split column); evaluation_split selects the evaluated period ("validation" or
    "test"); input_name is "price_diff" or "log_return"; settings holds
    k_values, window_length, refit_frequency ("daily", "weekly" or "monthly"),
    n_initializations, max_iter, tolerance and random_seed.

    Returns {"coin", "input", "model", "daily", "refits", "attempts"}:
      daily    one row per validation day and k: refit date, fit window, filtered state
               probabilities and label, one-day-ahead forecast and realized values
      refits   one row per refit, k and state: estimated mean, SD and self-transition
      attempts one row per refit and k: converged initializations and log-likelihood
    """
    window_length, period_code, fit_config = _rolling_settings(settings)
    k_values = list(fit_config["k_values"])
    frame = full_sample.sort_values("date").reset_index(drop=True)
    if "close" not in frame.columns or "split" not in frame.columns:
        raise ValueError("full_sample must be samples['full'] from prepare_model_data.")
    validated = _validate_model_sample(frame, input_name)
    coin = str(validated["coin"].iloc[0])
    dates = pd.DatetimeIndex(validated["date"])
    values = validated[input_name].to_numpy(dtype=float)
    close = pd.to_numeric(frame["close"], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(close).all() or (close <= 0).any():
        raise ValueError("Close prices must be finite and positive.")

    if evaluation_split not in ("validation", "test"):
        raise ValueError("evaluation_split must be 'validation' or 'test'.")
    validation_positions = np.flatnonzero(frame["split"].to_numpy() == evaluation_split)
    if validation_positions.size == 0:
        raise ValueError(f"The sample has no {evaluation_split} days.")
    periods = dates[validation_positions].to_period(period_code)
    blocks = [validation_positions[periods == period] for period in periods.unique()]

    max_k = max(k_values)
    daily_frames, refit_rows, attempt_rows = [], [], []
    for block_number, block in enumerate(blocks, start=1):
        window_end = int(block[0]) - 1
        window_start = window_end - window_length + 1
        if window_start < 0:
            raise ValueError(
                f"Not enough history for a {window_length}-day window before {dates[block[0]].date()}."
            )
        refit_date = dates[block[0]]
        window_sample = frame.iloc[window_start:window_end + 1]
        result = fit_gwn_hmm(window_sample, input_name, fit_config)
        sequence = values[window_start:int(block[-1]) + 1]
        positions = block - window_start
        if verbose:
            print(f"  refit {block_number}/{len(blocks)}: {refit_date.date()} "
                  f"(window {dates[window_start].date()} to {dates[window_end].date()})")

        for k in k_values:
            fit = result["best_models"].get(k)
            attempts = [a for a in result["attempts"] if a["Number of States"] == k]
            converged = sum(str(a["Convergence Status"]).startswith("Converged") for a in attempts)
            common = {"coin": coin, "input": input_name, "model": "GWN-HMM", "n_states": k,
                      "refit_date": refit_date, "window_start": dates[window_start],
                      "window_end": dates[window_end]}
            attempt_rows.append({
                **common, "window_observations": window_end - window_start + 1,
                "converged_initializations": f"{converged}/{len(attempts)}",
                "log_likelihood": np.nan if fit is None else fit["log_likelihood"],
                "status": "No converged valid fit" if fit is None else fit.get("convergence_status", "Converged"),
            })

            day = pd.DataFrame({**common, "date": dates[block]})
            previous_close = close[block - 1]
            day["previous_close"] = previous_close
            day["close"] = close[block]
            day["actual_value"] = values[block]
            if fit is None:
                day["status"] = "No converged valid fit"
                for state in range(1, max_k + 1):
                    day[f"filtered_p_state_{state}"] = np.nan
                day["filtered_state_label"] = pd.NA
                day["max_filtered_probability"] = np.nan
                day["forecast_value"] = np.nan
                day["forecast_close"] = np.nan
                daily_frames.append(day)
                continue

            means = np.asarray(fit["means"], dtype=float)
            transition = np.asarray(fit["transition_matrix"], dtype=float)
            for state, (mean, sd) in enumerate(zip(means, fit["standard_deviations"]), start=1):
                refit_rows.append({**common, "state": f"State {state}", "mean": float(mean),
                                   "standard_deviation": float(sd),
                                   "self_transition": float(transition[state - 1, state - 1])})

            filtered = _rolling_filtered_probabilities(
                fit, k, sequence, f"{coin} {input_name} k={k} rolling filtered"
            )
            current = filtered[positions]
            predicted = filtered[positions - 1] @ transition
            forecast = predicted @ means
            day["status"] = "Converged"
            for state in range(1, max_k + 1):
                day[f"filtered_p_state_{state}"] = current[:, state - 1] if state <= k else np.nan
            day["filtered_state_label"] = classify_state_probabilities(current)
            day["max_filtered_probability"] = current.max(axis=1)
            day["forecast_value"] = forecast
            day["forecast_close"] = (
                previous_close + forecast if input_name == "price_diff"
                else previous_close * np.exp(forecast)
            )
            daily_frames.append(day)

    daily = pd.concat(daily_frames, ignore_index=True).sort_values(["n_states", "date"]).reset_index(drop=True)
    daily["forecast_error"] = daily["forecast_close"] - daily["close"]
    return {
        "coin": coin, "input": input_name, "model": "GWN-HMM",
        "daily": daily,
        "refits": pd.DataFrame(refit_rows),
        "attempts": pd.DataFrame(attempt_rows),
    }


def _ar1_filtered_probabilities(fit, k, response, lagged_response, dates, lag_column, label):
    """Filtered probabilities in volatility order for a fitted AR(1)-HMM over a new sequence.

    The fitted parameters are kept fixed and the Hamilton filter of statsmodels is run on
    the sequence (window plus the days of the current block); it starts from the steady
    state of the transition matrix, as in estimation. On the window itself this reproduces
    the filtered probabilities of the fit exactly.
    """
    if k == 1:
        return np.ones((len(response), 1))
    from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression

    fit_result = fit.get("fit_result")
    if fit_result is None:
        raise ValueError(f"{label}: fitted statsmodels result is missing.")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = MarkovRegression(
            endog=pd.Series(response, index=dates),
            k_regimes=k, trend="c",
            exog=pd.DataFrame({lag_column: lagged_response}, index=dates),
            switching_trend=True, switching_exog=True, switching_variance=True,
            exog_tvtp=None, missing="raise",
        )
        if list(model.param_names) != list(fit_result.model.param_names):
            raise ValueError(f"{label}: parameter names differ from the fitted model.")
        filtered = model.filter(np.asarray(fit_result.params, dtype=float))
    native = validate_probability_matrix(
        np.asarray(filtered.filtered_marginal_probabilities, dtype=float), (len(response), k), label
    )
    return reorder_state_probabilities(native, fit["sorted_to_original_state"], label)


def rolling_window_ar1(full_sample, input_name, settings, verbose=True, evaluation_split="validation"):
    """Rolling-window out-of-sample validation of the AR(1)-HMM for every k in settings.

    Same design and outputs as rolling_window_gwn(): the model is re-estimated with the
    unchanged fit_ar1_hmm() on the most recent window_length observations before each refit
    block, and the filtered probabilities are updated day by day with fixed parameters.
    settings may also hold em_iter, search_iter and search_scale for the statsmodels fit.

    The one-day-ahead forecast made at day t-1 for day t follows paper Eq. (6), with the
    filtered probabilities propagated one step by the transition matrix:
        d_hat_t = sum_s (mu(s) + a(s) * d_(t-1)) * P(s_t = s | data up to t-1).
    """
    window_length, period_code, fit_config = _rolling_settings(settings)
    for key in ("em_iter", "search_iter", "search_scale"):
        if key in settings:
            fit_config[key] = settings[key]
    k_values = list(fit_config["k_values"])
    frame = full_sample.sort_values("date").reset_index(drop=True)
    if "close" not in frame.columns or "split" not in frame.columns:
        raise ValueError("full_sample must be samples['full'] from prepare_model_data.")
    validated = _validate_model_sample(frame, input_name)
    coin = str(validated["coin"].iloc[0])
    lag_column = f"{input_name}_lag"
    dates = pd.DatetimeIndex(validated["date"])
    values = validated[input_name].to_numpy(dtype=float)
    lagged_values = validated[lag_column].to_numpy(dtype=float)
    close = pd.to_numeric(frame["close"], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(close).all() or (close <= 0).any():
        raise ValueError("Close prices must be finite and positive.")

    if evaluation_split not in ("validation", "test"):
        raise ValueError("evaluation_split must be 'validation' or 'test'.")
    validation_positions = np.flatnonzero(frame["split"].to_numpy() == evaluation_split)
    if validation_positions.size == 0:
        raise ValueError(f"The sample has no {evaluation_split} days.")
    periods = dates[validation_positions].to_period(period_code)
    blocks = [validation_positions[periods == period] for period in periods.unique()]

    max_k = max(k_values)
    daily_frames, refit_rows, attempt_rows = [], [], []
    for block_number, block in enumerate(blocks, start=1):
        window_end = int(block[0]) - 1
        window_start = window_end - window_length + 1
        if window_start < 0:
            raise ValueError(
                f"Not enough history for a {window_length}-day window before {dates[block[0]].date()}."
            )
        refit_date = dates[block[0]]
        result = fit_ar1_hmm(frame.iloc[window_start:window_end + 1], input_name, fit_config)
        sequence = slice(window_start, int(block[-1]) + 1)
        positions = block - window_start
        if verbose:
            print(f"  refit {block_number}/{len(blocks)}: {refit_date.date()} "
                  f"(window {dates[window_start].date()} to {dates[window_end].date()})")

        for k in k_values:
            fit = result["best_models"].get(k)
            attempts = [a for a in result["attempts"] if a["Number of States"] == k]
            converged = sum(str(a["Convergence Status"]).startswith("Converged") for a in attempts)
            common = {"coin": coin, "input": input_name, "model": "AR(1)-HMM", "n_states": k,
                      "refit_date": refit_date, "window_start": dates[window_start],
                      "window_end": dates[window_end]}
            attempt_rows.append({
                **common, "window_observations": window_end - window_start + 1,
                "converged_initializations": f"{converged}/{len(attempts)}",
                "log_likelihood": np.nan if fit is None else fit["log_likelihood"],
                "status": "No converged valid fit" if fit is None else fit.get("convergence_status", "Converged"),
            })

            day = pd.DataFrame({**common, "date": dates[block]})
            previous_close = close[block - 1]
            day["previous_close"] = previous_close
            day["close"] = close[block]
            day["actual_value"] = values[block]
            if fit is None:
                day["status"] = "No converged valid fit"
                for state in range(1, max_k + 1):
                    day[f"filtered_p_state_{state}"] = np.nan
                day["filtered_state_label"] = pd.NA
                day["max_filtered_probability"] = np.nan
                day["forecast_value"] = np.nan
                day["forecast_close"] = np.nan
                daily_frames.append(day)
                continue

            means = np.asarray(fit["means"], dtype=float)
            ar_coefficients = np.asarray(fit["ar_coefficients"], dtype=float)
            transition = np.asarray(fit["transition_matrix"], dtype=float)
            for state in range(1, k + 1):
                refit_rows.append({**common, "state": f"State {state}",
                                   "mean": float(means[state - 1]),
                                   "ar_coefficient": float(ar_coefficients[state - 1]),
                                   "standard_deviation": float(fit["standard_deviations"][state - 1]),
                                   "self_transition": float(transition[state - 1, state - 1])})

            filtered = _ar1_filtered_probabilities(
                fit, k, values[sequence], lagged_values[sequence], dates[sequence], lag_column,
                f"{coin} {input_name} k={k} rolling filtered",
            )
            current = filtered[positions]
            predicted = filtered[positions - 1] @ transition
            # Paper Eq. (6): state means plus AR term on yesterday's value (the lag of day t).
            state_forecasts = means[None, :] + ar_coefficients[None, :] * lagged_values[block][:, None]
            forecast = (predicted * state_forecasts).sum(axis=1)
            day["status"] = "Converged"
            for state in range(1, max_k + 1):
                day[f"filtered_p_state_{state}"] = current[:, state - 1] if state <= k else np.nan
            day["filtered_state_label"] = classify_state_probabilities(current)
            day["max_filtered_probability"] = current.max(axis=1)
            day["forecast_value"] = forecast
            day["forecast_close"] = (
                previous_close + forecast if input_name == "price_diff"
                else previous_close * np.exp(forecast)
            )
            daily_frames.append(day)

    daily = pd.concat(daily_frames, ignore_index=True).sort_values(["n_states", "date"]).reset_index(drop=True)
    daily["forecast_error"] = daily["forecast_close"] - daily["close"]
    return {
        "coin": coin, "input": input_name, "model": "AR(1)-HMM",
        "daily": daily,
        "refits": pd.DataFrame(refit_rows),
        "attempts": pd.DataFrame(attempt_rows),
    }


def _combine_rolling(rolling_results, key):
    frames = [result[key] for result in rolling_results.values() if not result[key].empty]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def rolling_refit_overview(rolling_results):
    """Per input and k: number of refits, refits without a converged fit, log-likelihood range."""
    attempts = _combine_rolling(rolling_results, "attempts")
    rows = []
    for (coin, input_name, k), group in attempts.groupby(["coin", "input", "n_states"], sort=False):
        rows.append({
            "Coin": coin, "Input": input_name, "Number of States": int(k),
            "Refits": len(group),
            "Refits Without Converged Fit": int((group["status"] == "No converged valid fit").sum()),
            "First Refit": group["refit_date"].min(), "Last Refit": group["refit_date"].max(),
            "First Window": f"{group['window_start'].iloc[0].date()} to {group['window_end'].iloc[0].date()}",
        })
    return pd.DataFrame(rows)


def _run_lengths(labels):
    """Lengths of uninterrupted runs of identical labels, as (label, length) pairs."""
    runs, start = [], 0
    for index in range(1, len(labels) + 1):
        if index == len(labels) or labels[index] != labels[start]:
            runs.append((labels[start], index - start))
            start = index
    return runs


def rolling_regime_summary(rolling_results):
    """Out-of-sample regime stability per input and k (filtered labels, > 0.5 rule)."""
    daily = _combine_rolling(rolling_results, "daily")
    rows = []
    for (coin, input_name, k), group in daily.groupby(["coin", "input", "n_states"], sort=False):
        group = group.sort_values("date")
        available = group.loc[group["filtered_state_label"].notna()]
        labels = available["filtered_state_label"].astype(str).to_numpy()
        identified = labels != "Uncertain"
        switches = int((labels[1:] != labels[:-1]).sum()) if len(labels) > 1 else 0
        identified_runs = [length for label, length in _run_lengths(labels) if label != "Uncertain"]
        rows.append({
            "Coin": coin, "Input": input_name, "Number of States": int(k),
            "Evaluation Days": len(group),
            "Days With Model": len(available),
            "Identified Days (%)": 100.0 * identified.mean() if len(labels) else np.nan,
            "Uncertain Days (%)": 100.0 * (~identified).mean() if len(labels) else np.nan,
            "Label Switches": switches,
            "Switches per 30 Days": 30.0 * switches / max(len(labels) - 1, 1),
            "Mean Identified Run Length (Days)": float(np.mean(identified_runs)) if identified_runs else np.nan,
            "Median Identified Run Length (Days)": float(np.median(identified_runs)) if identified_runs else np.nan,
            "Mean Max Filtered Probability": float(available["max_filtered_probability"].mean()),
        })
    return pd.DataFrame(rows)


def rolling_state_summary(rolling_results):
    """Per state: validation days assigned, realized mean and SD of the input on those days,
    and the model SD of that state (averaged over the days, using each day's refit)."""
    daily = _combine_rolling(rolling_results, "daily")
    refits = _combine_rolling(rolling_results, "refits")
    if refits.empty:
        return pd.DataFrame()
    assigned = daily.loc[daily["filtered_state_label"].notna()
                         & (daily["filtered_state_label"].astype(str) != "Uncertain")].copy()
    assigned["state"] = assigned["filtered_state_label"].astype(str)
    assigned = assigned.merge(
        refits[["coin", "input", "n_states", "refit_date", "state", "standard_deviation"]],
        on=["coin", "input", "n_states", "refit_date", "state"], how="left", validate="many_to_one",
    )
    rows = []
    for (coin, input_name, k), group in daily.groupby(["coin", "input", "n_states"], sort=False):
        total = int(group["filtered_state_label"].notna().sum())
        for state in range(1, int(k) + 1):
            name = f"State {state}"
            days = assigned.loc[(assigned["coin"] == coin) & (assigned["input"] == input_name)
                                & (assigned["n_states"] == k) & (assigned["state"] == name)]
            realized_sd = float(days["actual_value"].std(ddof=0)) if len(days) > 1 else np.nan
            model_sd = float(days["standard_deviation"].mean()) if len(days) else np.nan
            rows.append({
                "Coin": coin, "Input": input_name, "Number of States": int(k), "State": name,
                "Days": len(days),
                "Share of Days (%)": 100.0 * len(days) / total if total else np.nan,
                "Realized Mean": float(days["actual_value"].mean()) if len(days) else np.nan,
                "Realized SD": realized_sd,
                "Mean Model SD": model_sd,
                "Realized / Model SD": realized_sd / model_sd if model_sd and np.isfinite(realized_sd) else np.nan,
            })
    return pd.DataFrame(rows)


def rolling_parameter_drift(rolling_results):
    """How much each state's estimates move across refits (state labels ordered by SD)."""
    refits = _combine_rolling(rolling_results, "refits")
    rows = []
    for (coin, input_name, k, state), group in refits.groupby(
            ["coin", "input", "n_states", "state"], sort=False):
        sd = group["standard_deviation"]
        rows.append({
            "Coin": coin, "Input": input_name, "Number of States": int(k), "State": state,
            "Refits": len(group),
            "Mean of Mean": float(group["mean"].mean()),
            "Mean SD": float(sd.mean()), "Min SD": float(sd.min()), "Max SD": float(sd.max()),
            "SD Coefficient of Variation (%)": 100.0 * float(sd.std(ddof=0) / sd.mean()),
            "Mean Self-Transition": float(group["self_transition"].mean()),
            **({"Mean AR(1) Coefficient": float(group["ar_coefficient"].mean()),
                "Min AR(1) Coefficient": float(group["ar_coefficient"].min()),
                "Max AR(1) Coefficient": float(group["ar_coefficient"].max())}
               if "ar_coefficient" in group.columns and group["ar_coefficient"].notna().any() else {}),
        })
    return pd.DataFrame(rows)


def rolling_forecast_summary(rolling_results):
    """One-day-ahead Close forecasts per input and k, with a random-walk (no change) benchmark.

    RMSE and MAE are in USD on the Close price, so both inputs are comparable. Directional
    accuracy counts days where the forecast and realized price change have the same sign
    (days with a zero forecast or zero realized change are excluded).
    """
    daily = _combine_rolling(rolling_results, "daily")
    rows = []
    benchmarks = {}
    for (coin, input_name, model_name, k), group in daily.groupby(
            ["coin", "input", "model", "n_states"], sort=False):
        group = group.loc[group["forecast_close"].notna()]
        benchmark_error = group["previous_close"] - group["close"]
        benchmarks.setdefault(coin, group[["date", "previous_close", "close"]])
        benchmark_rmse = float(np.sqrt(np.mean(benchmark_error ** 2)))
        error = group["forecast_error"]
        forecast_sign = np.sign(group["forecast_close"] - group["previous_close"])
        actual_sign = np.sign(group["close"] - group["previous_close"])
        usable = (forecast_sign != 0) & (actual_sign != 0)
        rmse = float(np.sqrt(np.mean(error ** 2)))
        rows.append({
            "Coin": coin, "Input": input_name, "Model": model_name, "Number of States": int(k),
            "Forecasts": len(group),
            "RMSE (USD)": rmse,
            "MAE (USD)": float(np.mean(np.abs(error))),
            "RMSE / Random-Walk RMSE": rmse / benchmark_rmse,
            "Directional Accuracy (%)": 100.0 * float((forecast_sign[usable] == actual_sign[usable]).mean()),
            "RMSE (Input Unit)": float(np.sqrt(np.mean((group["forecast_value"] - group["actual_value"]) ** 2))),
        })
    for coin, frame in benchmarks.items():
        error = frame["previous_close"] - frame["close"]
        rows.append({
            "Coin": coin, "Input": "none", "Model": "Random Walk (no change)", "Number of States": np.nan,
            "Forecasts": len(frame),
            "RMSE (USD)": float(np.sqrt(np.mean(error ** 2))),
            "MAE (USD)": float(np.mean(np.abs(error))),
            "RMSE / Random-Walk RMSE": 1.0,
            "Directional Accuracy (%)": np.nan,
            "RMSE (Input Unit)": np.nan,
        })
    summary = pd.DataFrame(rows)
    summary["Number of States"] = summary["Number of States"].astype("Int64")
    models = summary["Model"] != "Random Walk (no change)"
    summary["Lowest RMSE Within Input"] = ""
    for _, group in summary.loc[models].groupby(["Coin", "Model", "Input"]):
        summary.loc[group["RMSE (USD)"].idxmin(), "Lowest RMSE Within Input"] = "Selected"
    return summary


def rolling_probability_frames(rolling_results):
    """Filtered-label frames keyed by (coin, input, model, k) for plot_regime_bands().

    A k with a validation day without a converged fit is left out (the chart then shows
    'No converged valid fit available' for it) instead of mislabelling those days.
    """
    frames = {}
    for result in rolling_results.values():
        for k, group in result["daily"].groupby("n_states"):
            if group["filtered_state_label"].isna().any():
                continue
            frames[(result["coin"], result["input"], result["model"], int(k))] = (
                group[["date", "filtered_state_label"]].reset_index(drop=True)
            )
    return frames


def plot_parameter_drift(rolling_results, coin, input_name, k_values):
    """State SD estimated at each refit, one panel per k (log scale); states ordered by SD."""
    import matplotlib.pyplot as plt

    refits = _combine_rolling(rolling_results, "refits")
    refits = refits.loc[(refits["coin"] == coin) & (refits["input"] == input_name)]
    k_values = list(k_values)
    fig, axes = plt.subplots(len(k_values), 1, figsize=(12, max(2.8 * len(k_values), 4)),
                             sharex=True, squeeze=False)
    for axis, k in zip(axes[:, 0], k_values):
        subset = refits.loc[refits["n_states"] == k]
        model_label = subset["model"].iloc[0] if not subset.empty else ""
        axis.set_title(f"{coin.upper()} {model_label} on {input_name}, k={k}: state SD at each refit")
        axis.set_ylabel(f"SD ({input_unit(input_name)})")
        axis.grid(alpha=0.25)
        if subset.empty:
            axis.text(0.5, 0.5, "No converged valid fit available",
                      transform=axis.transAxes, ha="center", va="center")
            continue
        for state in range(1, k + 1):
            series = subset.loc[subset["state"] == f"State {state}"].sort_values("refit_date")
            axis.step(series["refit_date"], series["standard_deviation"], where="post",
                      marker="o", markersize=3, color=STATE_COLORS.get(state, None),
                      label=f"State {state}")
        axis.set_yscale("log")
        axis.legend(loc="upper left", fontsize=8, ncol=min(k, 5))
    axes[-1, 0].set_xlabel("Refit Date")
    fig.tight_layout()
    return fig


def _create_numbered_run_dir(parent_dir):
    """Create the next free run_XXX folder in parent_dir without overwriting anything."""
    parent_dir = Path(parent_dir)
    parent_dir.mkdir(parents=True, exist_ok=True)
    numbers = [int(match.group(1)) for path in parent_dir.iterdir()
               if path.is_dir() and (match := re.fullmatch(r"run_(\d+)", path.name))]
    number = max(numbers, default=0) + 1
    for _ in range(1000):
        run_dir = parent_dir / f"run_{number:03d}"
        try:
            run_dir.mkdir(exist_ok=False)
            return run_dir.name, run_dir
        except FileExistsError:
            number += 1
    raise RuntimeError(f"Could not create a unique run folder in {parent_dir}.")


def _append_csv_log(log_path, rows):
    """Append rows to a CSV log; existing rows are never changed."""
    new_rows = pd.DataFrame(rows)
    if new_rows.empty:
        return 0
    if Path(log_path).is_file():
        existing = pd.read_csv(log_path, dtype=str, keep_default_na=False)
        combined = pd.concat([existing, new_rows.astype(object)], ignore_index=True, sort=False)
    else:
        combined = new_rows
    temporary_path = Path(log_path).with_suffix(".csv.tmp")
    combined.to_csv(temporary_path, index=False, date_format="%Y-%m-%d")
    os.replace(temporary_path, log_path)
    return len(new_rows)


def save_rolling_validation(model_name, rolling_results, settings, split_dates, input_dir,
                            close_by_coin, output_root):
    """Save one rolling-validation experiment to outputs/<model>_validation/run_XXX.

    Writes config.json, daily_results.csv, refit_parameters.csv, refit_overview.csv,
    regime_summary.csv, state_summary.csv, parameter_drift.csv, forecast_summary.csv and
    the regime and parameter-drift charts, then appends one row per input and k to
    outputs/validation_log.csv. Nothing existing is overwritten.
    """
    import matplotlib.pyplot as plt

    if model_name not in VALIDATION_DIR_NAMES:
        raise ValueError(f"Unsupported model name: {model_name}")
    if not rolling_results:
        raise ValueError("No rolling-validation results were supplied.")
    k_values = list(settings["k_values"])
    created_at = datetime.now().isoformat(timespec="seconds")
    output_root = Path(output_root)
    series_keys = list(rolling_results)
    coins = list(dict.fromkeys(coin for coin, _ in series_keys))
    fingerprints = {coin: data_fingerprint(Path(input_dir) / f"{coin}_model_input.csv") for coin in coins}

    # Build all tables and charts first, so a failure leaves no half-written run folder.
    tables = {
        "daily_results": _combine_rolling(rolling_results, "daily"),
        "refit_parameters": _combine_rolling(rolling_results, "refits"),
        "refit_overview": rolling_refit_overview(rolling_results),
        "regime_summary": rolling_regime_summary(rolling_results),
        "state_summary": rolling_state_summary(rolling_results),
        "parameter_drift": rolling_parameter_drift(rolling_results),
        "forecast_summary": rolling_forecast_summary(rolling_results),
    }
    label_frames = rolling_probability_frames(rolling_results)
    figures = {}
    for coin, input_name in series_keys:
        figures[f"validation_regime_plot_{coin}_{input_name}"] = plot_regime_bands(
            coin, input_name, model_name, label_frames, close_by_coin[coin], k_values,
            label_column="filtered_state_label",
        )
        figures[f"parameter_drift_{coin}_{input_name}"] = plot_parameter_drift(
            rolling_results, coin, input_name, k_values
        )

    run_id, run_dir = _create_numbered_run_dir(output_root / VALIDATION_DIR_NAMES[model_name])
    files = {}
    try:
        files["config"] = run_dir / "config.json"
        _write_json(files["config"], {
            "run_id": run_id,
            "run_name": settings.get("run_name", ""),
            "created_at": created_at,
            "model_type": model_name,
            "validation_method": "rolling window, re-estimated at the start of each refit block; "
                                 "filtered probabilities updated daily with fixed parameters inside a block",
            "forecast": "one-day-ahead: sum_s mu(s) * (filtered_(t-1) @ T)_s, converted to a Close forecast",
            "regime_rule": "filtered probability > 0.5, states ordered by ascending SD at each refit",
            "settings": settings,
            "split_dates": split_dates,
            "estimation_settings": estimation_settings(model_name, settings),
            "data_source": fingerprints,
            "environment": environment_info(),
        })
        for name, table in tables.items():
            files[name] = run_dir / f"{name}.csv"
            table.to_csv(files[name], index=False, date_format="%Y-%m-%d")
        for name, figure in figures.items():
            files[name] = run_dir / f"{name}.png"
            figure.savefig(files[name], dpi=150, bbox_inches="tight")
    finally:
        for figure in figures.values():
            plt.close(figure)

    regime = tables["regime_summary"].set_index(["Coin", "Input", "Number of States"])
    forecast = tables["forecast_summary"].loc[tables["forecast_summary"]["Model"] == model_name]
    forecast = forecast.set_index(["Coin", "Input", "Number of States"])
    overview = tables["refit_overview"].set_index(["Coin", "Input", "Number of States"])
    validation_end_dates = {
        (result["coin"], result["input"]): result["daily"]["date"].max()
        for result in rolling_results.values()
    }
    log_rows = []
    for key in regime.index:
        coin, input_name, k = key
        log_rows.append({
            "Run ID": run_id, "Run Name": settings.get("run_name", ""), "Created At": created_at,
            "Model Type": model_name, "Coin": coin, "Input Type": input_name, "K": int(k),
            "Validation Start": overview.loc[key, "First Refit"],
            "Validation End": validation_end_dates[(coin, input_name)],
            "Window Length": settings["window_length"], "Refit Frequency": settings["refit_frequency"],
            "Initializations per Refit": settings["n_initializations"],
            "Refits": overview.loc[key, "Refits"],
            "Refits Without Converged Fit": overview.loc[key, "Refits Without Converged Fit"],
            "Identified Days (%)": regime.loc[key, "Identified Days (%)"],
            "Switches per 30 Days": regime.loc[key, "Switches per 30 Days"],
            "Mean Identified Run Length (Days)": regime.loc[key, "Mean Identified Run Length (Days)"],
            "RMSE (USD)": forecast.loc[key, "RMSE (USD)"] if key in forecast.index else np.nan,
            "RMSE / Random-Walk RMSE": forecast.loc[key, "RMSE / Random-Walk RMSE"] if key in forecast.index else np.nan,
            "Directional Accuracy (%)": forecast.loc[key, "Directional Accuracy (%)"] if key in forecast.index else np.nan,
            "Data SHA-256": fingerprints[coin]["sha256"][:12],
            "Result Folder": f"outputs/{VALIDATION_DIR_NAMES[model_name]}/{run_id}",
        })
    log_path = output_root / VALIDATION_LOG_NAME
    added = _append_csv_log(log_path, log_rows)
    return {"run_id": run_id, "run_dir": run_dir, "files": files,
            "validation_log": log_path, "validation_log_rows_added": added}



# ---------------------------------------------------------------------------
# Model comparison, test and standard output (hmm_compare.ipynb)
# ---------------------------------------------------------------------------

ROLLING_FUNCTIONS = {"GWN-HMM": rolling_window_gwn, "AR(1)-HMM": rolling_window_ar1}
COMPARE_DIR_NAME = "hmm_compare"
STANDARD_OUTPUT_COLUMNS = ["date", "p_bull", "p_bear", "p_low_vol", "p_high_vol"]


def _read_json(path):
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def load_saved_runs(output_root, saved_runs):
    """Load saved training and validation results without re-estimating anything.

    saved_runs = {"GWN-HMM": {"training": "run_002", "validation": "run_001"}, ...}.
    Returns {model: {"training": {...}, "validation": {...}}} with the configurations and
    result tables of each run folder.
    """
    output_root = Path(output_root)
    saved = {}
    for model_name, runs in saved_runs.items():
        if model_name not in MODEL_DIR_NAMES:
            raise ValueError(f"Unsupported model name: {model_name}")
        training_dir = output_root / MODEL_DIR_NAMES[model_name] / runs["training"]
        validation_dir = output_root / VALIDATION_DIR_NAMES[model_name] / runs["validation"]
        for folder in (training_dir, validation_dir):
            if not folder.is_dir():
                raise FileNotFoundError(f"Saved run folder not found: {folder}")
        validation = {"dir": validation_dir, "config": _read_json(validation_dir / "config.json")}
        for name in ("regime_summary", "state_summary", "parameter_drift", "forecast_summary",
                     "refit_overview"):
            validation[name] = pd.read_csv(validation_dir / f"{name}.csv")
        # Older validation runs named the day count "Validation Days".
        validation["regime_summary"] = validation["regime_summary"].rename(
            columns={"Validation Days": "Evaluation Days"}
        )
        validation["refit_parameters"] = pd.read_csv(
            validation_dir / "refit_parameters.csv", parse_dates=["refit_date", "window_start", "window_end"]
        )
        validation["daily_results"] = pd.read_csv(
            validation_dir / "daily_results.csv",
            parse_dates=["date", "refit_date", "window_start", "window_end"],
        )
        saved[model_name] = {
            "training": {
                "dir": training_dir,
                "config": _read_json(training_dir / "config.json"),
                "model_comparison": pd.read_csv(training_dir / "model_comparison.csv"),
                "parameters": pd.read_csv(training_dir / "parameters.csv"),
            },
            "validation": validation,
        }
    return saved


def saved_runs_consistency(saved, coin):
    """Check that all saved runs used the same data, split, training sample and validation design."""
    columns, values = [], {}
    for model_name, runs in saved.items():
        for kind in ("training", "validation"):
            label = f"{model_name} {kind} ({runs[kind]['dir'].name})"
            columns.append(label)
            config = runs[kind]["config"]
            settings = config.get("settings", {})
            values[label] = {
                "Data File SHA-256": config["data_source"][coin]["sha256"][:12],
                "Split Dates": json.dumps(config.get("split_dates", {}), sort_keys=True),
                "Training Sample": (
                    "; ".join(f"{item['input']}: {item['start']} to {item['end']} ({item['observations']})"
                              for item in config["training_data"] if item["coin"] == coin)
                    if kind == "training" else None
                ),
                "Training k Values": str(config["k_values"]) if kind == "training" else None,
                "Inputs": str(sorted(config["input_types"])) if kind == "training" else str(sorted(settings["inputs"])),
                "Validation Window Length": settings.get("window_length") if kind == "validation" else None,
                "Validation Refit Frequency": settings.get("refit_frequency") if kind == "validation" else None,
                "Validation k Values": str(settings.get("k_values")) if kind == "validation" else None,
                "Initializations per Refit": settings.get("n_initializations") if kind == "validation" else None,
            }
    rows = []
    for check in next(iter(values.values())):
        row = {"Check": check, **{label: values[label][check] for label in columns}}
        present = [value for value in (values[label][check] for label in columns) if value is not None]
        row["Result"] = "PASS" if len(set(map(str, present))) == 1 else "FAIL"
        rows.append(row)
    return pd.DataFrame(rows)


def _comparable_parameter_count(model_name, k):
    """State-dependent coefficients plus transition probabilities (initial probabilities excluded)."""
    per_state = {"GWN-HMM": 2, "AR(1)-HMM": 3}[model_name]
    return per_state * k + k * (k - 1)


def in_sample_comparison(saved):
    """Log-likelihood, AIC and BIC of both models with one parameter-count definition."""
    frames = []
    for model_name, runs in saved.items():
        table = runs["training"]["model_comparison"].copy()
        k = table["Number of States"].astype(int)
        table["Number of Parameters"] = [_comparable_parameter_count(model_name, int(value)) for value in k]
        table["AIC"] = 2 * table["Number of Parameters"] - 2 * table["Log-Likelihood"]
        table["BIC"] = table["Number of Parameters"] * np.log(table["Number of Observations"]) - 2 * table["Log-Likelihood"]
        frames.append(table[["Coin", "Input", "Model", "Number of States", "Number of Observations",
                             "Log-Likelihood", "Number of Parameters", "AIC", "BIC", "Convergence Status"]])
    comparison = pd.concat(frames, ignore_index=True)
    if comparison.groupby(["Coin", "Input"])["Number of Observations"].nunique().gt(1).any():
        raise ValueError("The models were estimated on different numbers of observations.")
    for criterion in ("AIC", "BIC"):
        comparison[f"Lowest {criterion}"] = ""
        for _, group in comparison.groupby(["Coin", "Input"]):
            if group[criterion].notna().any():
                comparison.loc[group[criterion].idxmin(), f"Lowest {criterion}"] = "Selected"
    comparison["_input"] = comparison["Input"].map({name: i for i, name in enumerate(INPUT_UNITS)})
    comparison["_model"] = comparison["Model"].map(MODEL_ORDER)
    return (comparison.sort_values(["Coin", "_input", "Number of States", "_model"])
            .drop(columns=["_input", "_model"]).reset_index(drop=True))


def _sort_model_rows(table):
    table = table.copy()
    table["_input"] = table["Input"].map({name: i for i, name in enumerate(INPUT_UNITS)})
    table["_model"] = table["Model"].map(MODEL_ORDER)
    return (table.sort_values(["Coin", "_input", "Number of States", "_model"])
            .drop(columns=["_input", "_model"]).reset_index(drop=True))


def validation_comparison(saved):
    """Validation tables of both models side by side: regime stability, forecasts, parameter drift."""
    regime = _sort_model_rows(pd.concat(
        [runs["validation"]["regime_summary"].assign(Model=model_name) for model_name, runs in saved.items()],
        ignore_index=True,
    ))
    regime = regime[["Coin", "Input", "Model", *[c for c in regime.columns if c not in ("Coin", "Input", "Model")]]]

    forecasts = [runs["validation"]["forecast_summary"] for runs in saved.values()]
    benchmark = forecasts[0].loc[forecasts[0]["Model"] == "Random Walk (no change)"]
    models = pd.concat([table.loc[table["Model"] != "Random Walk (no change)"] for table in forecasts],
                       ignore_index=True).drop(columns=["Lowest RMSE Within Input"], errors="ignore")
    models = _sort_model_rows(models)
    # Only configurations with a forecast on every validation day are ranked, so all RMSEs
    # are computed on the same days.
    models["Lowest RMSE Within Input"] = ""
    for _, group in models.groupby(["Coin", "Input"]):
        complete = group.loc[group["Forecasts"] == group["Forecasts"].max()]
        models.loc[complete["RMSE (USD)"].idxmin(), "Lowest RMSE Within Input"] = "Selected"
    forecast = pd.concat([models, benchmark.drop(columns=["Lowest RMSE Within Input"], errors="ignore")],
                         ignore_index=True)
    forecast["Number of States"] = forecast["Number of States"].astype("Int64")

    drift_rows = []
    for model_name, runs in saved.items():
        drift = runs["validation"]["parameter_drift"]
        for (coin, input_name, k), group in drift.groupby(["Coin", "Input", "Number of States"], sort=False):
            row = {"Coin": coin, "Input": input_name, "Model": model_name, "Number of States": int(k),
                   "Mean SD Coefficient of Variation (%)": group["SD Coefficient of Variation (%)"].mean(),
                   "Max SD Coefficient of Variation (%)": group["SD Coefficient of Variation (%)"].max(),
                   "Mean Self-Transition": group["Mean Self-Transition"].mean()}
            if "Min AR(1) Coefficient" in group.columns:
                row["Max |AR(1) Coefficient|"] = float(np.nanmax(np.abs(
                    group[["Min AR(1) Coefficient", "Max AR(1) Coefficient"]].to_numpy(dtype=float))))
            drift_rows.append(row)
    return {"regime": regime, "forecast": forecast, "drift": _sort_model_rows(pd.DataFrame(drift_rows))}


def validation_label_agreement(saved, model_a="GWN-HMM", model_b="AR(1)-HMM"):
    """Share of validation days on which two models assign the same filtered regime label."""
    keys = ["coin", "input", "n_states", "date"]
    left = saved[model_a]["validation"]["daily_results"][[*keys, "filtered_state_label"]]
    right = saved[model_b]["validation"]["daily_results"][[*keys, "filtered_state_label"]]
    merged = left.merge(right, on=keys, suffixes=("_a", "_b"), validate="one_to_one")
    merged = merged.loc[merged["filtered_state_label_a"].notna() & merged["filtered_state_label_b"].notna()]
    rows = []
    for (coin, input_name, k), group in merged.groupby(["coin", "input", "n_states"], sort=False):
        rows.append({"Coin": coin, "Input": input_name, "Number of States": int(k),
                     "Days Compared": len(group),
                     "Same Label (%)": 100.0 * float(
                         (group["filtered_state_label_a"] == group["filtered_state_label_b"]).mean())})
    return pd.DataFrame(rows)


def plot_validation_comparison(regime_table):
    """Label switches and mean identified run length against k for every model and input."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    panels = [("Switches per 30 Days", "Label switches per 30 days"),
              ("Mean Identified Run Length (Days)", "Mean identified run length (days)")]
    styles = {"GWN-HMM": "-", "AR(1)-HMM": "--"}
    colors = {"price_diff": "#4C78A8", "log_return": "#E45756"}
    for axis, (column, title) in zip(axes, panels):
        for (input_name, model_name), group in regime_table.loc[regime_table["Number of States"] > 1].groupby(
                ["Input", "Model"], sort=False):
            group = group.sort_values("Number of States")
            axis.plot(group["Number of States"], group[column], styles.get(model_name, "-"), marker="o",
                      color=colors.get(input_name), label=f"{model_name}, {input_name}")
        axis.set_title(title)
        axis.set_xlabel("Number of states k")
        axis.grid(alpha=0.25)
    axes[0].legend(fontsize=8)
    fig.suptitle("Out-of-sample regime stability on the validation set")
    fig.tight_layout()
    return fig


def check_selection(selection, regime_table):
    """Stop unless the final model, input and k are set and were validated."""
    if any(selection.get(key) is None for key in ("model", "input", "k")):
        raise ValueError("Set SELECTION (model, input, k) in Section 1 before running the test.")
    if selection["model"] not in MODEL_DIR_NAMES:
        raise ValueError(f"SELECTION['model'] must be one of {list(MODEL_DIR_NAMES)}.")
    input_unit(selection["input"])
    match = regime_table.loc[(regime_table["Model"] == selection["model"])
                             & (regime_table["Input"] == selection["input"])
                             & (regime_table["Number of States"] == int(selection["k"]))]
    if match.empty:
        raise ValueError("The selected configuration has no validation results.")
    return match


def selection_summary(selection, tables):
    """Validation metrics of the selected configuration."""
    mask = lambda table: ((table["Model"] == selection["model"]) & (table["Input"] == selection["input"])
                          & (table["Number of States"] == int(selection["k"])))
    regime = tables["regime"].loc[mask(tables["regime"])]
    forecast = tables["forecast"].loc[mask(tables["forecast"]),
                                      ["Coin", "Input", "Model", "Number of States", "RMSE (USD)",
                                       "RMSE / Random-Walk RMSE", "Directional Accuracy (%)"]]
    return regime.merge(forecast, on=["Coin", "Input", "Model", "Number of States"], how="left")


def check_data_against_validation(full_sample, validation_daily, saved_sha256, input_path):
    """Confirm that the reloaded data match the data used for validation.

    New observations appended after the validation period only extend the test set, so the
    file fingerprint may change; the Close prices of every validation day must not.
    """
    current_sha = data_fingerprint(input_path)["sha256"]
    saved_close = (validation_daily[["date", "close"]].drop_duplicates("date").set_index("date")["close"])
    current_close = full_sample.set_index("date")["close"].reindex(saved_close.index)
    missing = int(current_close.isna().sum())
    max_difference = float(np.nanmax(np.abs(current_close.to_numpy() - saved_close.to_numpy()))) if missing < len(saved_close) else np.nan
    rows = [
        {"Check": "Data file fingerprint", "Value": f"current {current_sha[:12]}, saved {saved_sha256[:12]}",
         "Result": "PASS" if current_sha == saved_sha256 else "CHANGED (allowed if data were only appended)"},
        {"Check": "Validation days present in current data", "Value": f"{len(saved_close) - missing}/{len(saved_close)}",
         "Result": "PASS" if missing == 0 else "FAIL"},
        {"Check": "Validation Close prices unchanged", "Value": f"max absolute difference {max_difference:.6g}",
         "Result": "PASS" if missing == 0 and max_difference < 1e-8 else "FAIL"},
    ]
    return pd.DataFrame(rows)


def test_settings(saved, selection):
    """Rolling settings for the test: the saved validation design, restricted to the selection."""
    settings = dict(saved[selection["model"]]["validation"]["config"]["settings"])
    settings.update({"inputs": [selection["input"]], "k_values": [int(selection["k"])]})
    return settings


def run_rolling_test(full_sample, selection, settings, verbose=True):
    """Rolling-window evaluation of the selected configuration on the test period."""
    function = ROLLING_FUNCTIONS[selection["model"]]
    return function(full_sample, selection["input"], settings, verbose=verbose, evaluation_split="test")


def period_comparison(validation_tables, test_results, selection):
    """Selected configuration: validation metrics next to test metrics."""
    validation = selection_summary(selection, validation_tables).assign(Period="Validation")
    test_regime = rolling_regime_summary(test_results)
    test_forecast = rolling_forecast_summary(test_results)
    test_forecast = test_forecast.loc[test_forecast["Model"] == selection["model"],
                                      ["Coin", "Input", "Model", "Number of States", "RMSE (USD)",
                                       "RMSE / Random-Walk RMSE", "Directional Accuracy (%)"]]
    test = test_regime.assign(Model=selection["model"]).merge(
        test_forecast, on=["Coin", "Input", "Model", "Number of States"], how="left").assign(Period="Test")
    columns = ["Period", "Evaluation Days", "Identified Days (%)", "Uncertain Days (%)",
               "Switches per 30 Days", "Mean Identified Run Length (Days)", "Mean Max Filtered Probability",
               "RMSE (USD)", "RMSE / Random-Walk RMSE", "Directional Accuracy (%)"]
    return pd.concat([validation, test], ignore_index=True)[columns]


def standard_output(daily, refits, model_name, k):
    """Daily regime probabilities in the standard output format, from filtered probabilities.

    Defined for k = 2 (State 1 = lower volatility, State 2 = higher volatility):
      p_low_vol  = P(State 1 | data up to the date)
      p_high_vol = P(State 2 | data up to the date)
      p_bull     = sum_s P(State s | data up to the date) * P(daily change > 0 | State s)
      p_bear     = 1 - p_bull
    P(daily change > 0 | State s) = Phi(m_s / v_s) with the state's mean m_s and standard
    deviation v_s; for the AR(1)-HMM these are the state's stationary mean mu/(1-a) and
    standard deviation sigma/sqrt(1-a^2). Parameters are those of the refit used on each day.
    """
    import math

    ndtr = np.vectorize(lambda x: 0.5 * (1.0 + math.erf(x / math.sqrt(2.0))) if np.isfinite(x) else np.nan)
    if int(k) != 2:
        raise ValueError("The standard-output mapping is defined for k = 2 (low and high volatility).")
    days = daily.loc[daily["n_states"] == k].copy()
    params = refits.loc[refits["n_states"] == k].copy()
    if model_name == "AR(1)-HMM":
        a = params["ar_coefficient"].to_numpy(dtype=float)
        stable = np.abs(a) < 1
        mean = np.where(stable, params["mean"] / (1 - a), np.nan)
        sd = np.where(stable, params["standard_deviation"] / np.sqrt(np.clip(1 - a ** 2, 1e-12, None)), np.nan)
    else:
        mean, sd = params["mean"].to_numpy(dtype=float), params["standard_deviation"].to_numpy(dtype=float)
    params["p_up"] = ndtr(mean / sd)
    p_up = params.pivot_table(index="refit_date", columns="state", values="p_up", aggfunc="first")
    days = days.merge(p_up, left_on="refit_date", right_index=True, how="left", validate="many_to_one")
    p1, p2 = days["filtered_p_state_1"].to_numpy(dtype=float), days["filtered_p_state_2"].to_numpy(dtype=float)
    output = pd.DataFrame({"date": pd.to_datetime(days["date"]).to_numpy()})
    output["p_bull"] = p1 * days["State 1"].to_numpy(dtype=float) + p2 * days["State 2"].to_numpy(dtype=float)
    output["p_bear"] = 1.0 - output["p_bull"]
    output["p_low_vol"] = p1
    output["p_high_vol"] = p2
    output = output.sort_values("date").reset_index(drop=True)
    available = output[STANDARD_OUTPUT_COLUMNS[1:]].notna().all(axis=1)
    values = output.loc[available, STANDARD_OUTPUT_COLUMNS[1:]].to_numpy(dtype=float)
    if ((values < -1e-9) | (values > 1 + 1e-9)).any():
        raise ValueError("Standard-output probabilities fall outside [0, 1].")
    if not (np.allclose(values[:, 0] + values[:, 1], 1.0) and np.allclose(values[:, 2] + values[:, 3], 1.0)):
        raise ValueError("Standard-output probabilities do not sum to one on each axis.")
    if output["date"].duplicated().any():
        raise ValueError("Standard output contains duplicate dates.")
    return output[STANDARD_OUTPUT_COLUMNS]


def build_standard_output(saved, test_results, selection, coin):
    """Standard output over the validation and test periods for the selected configuration."""
    model_name, input_name, k = selection["model"], selection["input"], int(selection["k"])
    validation = saved[model_name]["validation"]
    pick = lambda frame: frame.loc[(frame["coin"] == coin) & (frame["input"] == input_name)]
    test = test_results[(coin, input_name)]
    parts = [
        standard_output(pick(validation["daily_results"]), pick(validation["refit_parameters"]), model_name, k),
        standard_output(test["daily"], test["refits"], model_name, k),
    ]
    output = pd.concat(parts, ignore_index=True).sort_values("date").reset_index(drop=True)
    dates = pd.DatetimeIndex(output["date"])
    if dates.has_duplicates or not dates.equals(pd.date_range(dates.min(), dates.max(), freq="D")):
        raise ValueError("Standard-output dates are not unique consecutive days.")
    return output


def standard_output_overview(output, test_start):
    """Coverage and average probabilities of the standard output per period."""
    rows = []
    test_start = pd.Timestamp(test_start)
    for period, frame in (("Validation", output.loc[output["date"] < test_start]),
                          ("Test", output.loc[output["date"] >= test_start]),
                          ("All", output)):
        rows.append({
            "Period": period, "Start": frame["date"].min(), "End": frame["date"].max(), "Days": len(frame),
            "Days Without Probabilities": int(frame[STANDARD_OUTPUT_COLUMNS[1:]].isna().any(axis=1).sum()),
            "Mean p_bull": frame["p_bull"].mean(), "Min p_bull": frame["p_bull"].min(),
            "Max p_bull": frame["p_bull"].max(), "Mean p_high_vol": frame["p_high_vol"].mean(),
            "Days with p_high_vol > 0.5 (%)": 100.0 * float((frame["p_high_vol"] > 0.5).mean()),
        })
    return pd.DataFrame(rows)


def plot_standard_output(output, close, test_start, title):
    """Close price with p_high_vol and p_bull over time; the dashed line marks the test start."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 1, figsize=(14, 8), sharex=True)
    dates = pd.DatetimeIndex(output["date"])
    axes[0].plot(dates, close.reindex(dates).to_numpy(dtype=float), color="#202020", linewidth=1.1)
    axes[0].set_ylabel("Close Price (USD)")
    axes[1].plot(dates, output["p_high_vol"], color="#E45756", linewidth=0.9)
    axes[1].set_ylabel("p_high_vol")
    axes[2].plot(dates, output["p_bull"], color="#4C78A8", linewidth=0.9)
    axes[2].set_ylabel("p_bull")
    for axis in axes:
        axis.axvline(pd.Timestamp(test_start), color="grey", linestyle="--", linewidth=1)
        axis.grid(alpha=0.25)
    axes[1].set_ylim(-0.02, 1.02)
    axes[2].axhline(0.5, color="grey", linewidth=0.8)
    axes[0].set_title(title)
    axes[-1].set_xlabel("Date")
    fig.tight_layout()
    return fig


def save_comparison_run(output_root, config, tables, figures, standard_outputs, input_path, coin):
    """Save the comparison, test and standard output to outputs/hmm_compare/run_XXX.

    tables {name: DataFrame}, figures {name: matplotlib figure}, standard_outputs
    {coin: DataFrame}. Nothing existing is overwritten.
    """
    import matplotlib.pyplot as plt

    run_id, run_dir = _create_numbered_run_dir(Path(output_root) / COMPARE_DIR_NAME)
    files = {}
    try:
        files["config"] = run_dir / "config.json"
        _write_json(files["config"], {
            "run_id": run_id,
            "created_at": datetime.now().isoformat(timespec="seconds"),
            **config,
            "data_source": {coin: data_fingerprint(input_path)},
            "environment": environment_info(),
        })
        for name, table in tables.items():
            files[name] = run_dir / f"{name}.csv"
            table.to_csv(files[name], index=False, date_format="%Y-%m-%d")
        for output_coin, table in standard_outputs.items():
            files[f"standard_output_{output_coin}"] = run_dir / f"standard_output_{output_coin}.csv"
            table.to_csv(files[f"standard_output_{output_coin}"], index=False, date_format="%Y-%m-%d")
        for name, figure in figures.items():
            files[name] = run_dir / f"{name}.png"
            figure.savefig(files[name], dpi=150, bbox_inches="tight")
    finally:
        for figure in figures.values():
            plt.close(figure)
    return {"run_id": run_id, "run_dir": run_dir, "files": files}
