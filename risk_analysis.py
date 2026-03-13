"""Risk and uncertainty analysis for project schedule paths."""

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats


def detect_outliers_zscore(
    series: pd.Series, threshold: float = 3.0
) -> pd.Series:
    """Detect outliers using Z-score method.

    Returns a boolean Series where True indicates an outlier.
    """
    z_scores = np.abs(stats.zscore(series.dropna()))
    result = pd.Series(False, index=series.index)
    valid_idx = series.dropna().index
    result.loc[valid_idx] = z_scores > threshold
    return result


def detect_outliers_iqr(
    series: pd.Series, multiplier: float = 1.5
) -> tuple[pd.Series, dict[str, float]]:
    """Detect outliers using IQR method.

    Returns:
        - Boolean Series where True indicates an outlier.
        - Dict with Q1, Q3, IQR, lower_bound, upper_bound.
    """
    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)
    iqr = q3 - q1
    lower_bound = q1 - multiplier * iqr
    upper_bound = q3 + multiplier * iqr

    is_outlier = (series < lower_bound) | (series > upper_bound)

    stats_info = {
        "Q1": q1,
        "Q3": q3,
        "IQR": iqr,
        "lower_bound": lower_bound,
        "upper_bound": upper_bound,
    }

    return is_outlier, stats_info


def extract_outlier_dataframe(
    df: pd.DataFrame, column: str, multiplier: float = 1.5
) -> pd.DataFrame:
    """Extract rows that are outliers for the given column.

    Args:
        df: Project DataFrame.
        column: Column name to check for outliers.
        multiplier: IQR multiplier for outlier detection.

    Returns:
        DataFrame containing only outlier rows with 'Number' and the target column.
    """
    is_outlier, _ = detect_outliers_iqr(df[column], multiplier)
    outlier_df = df[is_outlier][["Number", column]].copy()
    return outlier_df.reset_index(drop=True)


def compute_path_outliers(
    paths_df: pd.DataFrame, threshold: float = 3.0
) -> pd.DataFrame:
    """Flag paths as outliers based on Z-score of real_length.

    Adds 'Path_Outliers' column ('YES' or 'NO') to the DataFrame.
    """
    if "real_length" not in paths_df.columns:
        paths_df["Path_Outliers"] = "NO"
        return paths_df

    z_scores = np.abs(stats.zscore(paths_df["real_length"]))
    paths_df["Path_Outliers"] = np.where(z_scores > threshold, "YES", "NO")
    return paths_df


def generate_uncertainty_distribution(
    base_duration: float,
    num_samples: int = 1000,
    uncertainty_factor: float = 0.1,
) -> np.ndarray:
    """Generate a probabilistic duration distribution for uncertainty modeling.

    Uses a normal distribution centered on the base duration with
    standard deviation proportional to the uncertainty factor.

    Args:
        base_duration: The deterministic base duration.
        num_samples: Number of Monte Carlo samples.
        uncertainty_factor: Fraction of base_duration used as std deviation.

    Returns:
        Array of sampled durations.
    """
    if base_duration <= 0:
        return np.zeros(num_samples)

    std_dev = base_duration * uncertainty_factor
    samples = np.random.normal(loc=base_duration, scale=std_dev, size=num_samples)
    return np.maximum(samples, 0)  # Durations can't be negative


def monte_carlo_path_analysis(
    paths_with_weights: list[dict[str, Any]],
    node_durations: dict[int, int],
    num_simulations: int = 1000,
    uncertainty_factor: float = 0.1,
) -> pd.DataFrame:
    """Run Monte Carlo simulation on path durations.

    Replaces each edge weight with a sampled duration from a normal distribution
    and computes path duration statistics.

    Returns DataFrame with path_no, mean_duration, std_duration, p90_duration.
    """
    results = []

    for i, pw in enumerate(paths_with_weights, 1):
        path_nodes = pw["path"]
        simulated_durations = np.zeros(num_simulations)

        for j in range(len(path_nodes) - 1):
            node = path_nodes[j]
            base_dur = node_durations.get(node, 0)
            if base_dur > 0:
                samples = generate_uncertainty_distribution(
                    base_dur, num_simulations, uncertainty_factor
                )
                simulated_durations += samples

        results.append(
            {
                "path_no": i,
                "deterministic_duration": pw["weight"],
                "mean_duration": np.mean(simulated_durations),
                "std_duration": np.std(simulated_durations),
                "p10_duration": np.percentile(simulated_durations, 10),
                "p50_duration": np.percentile(simulated_durations, 50),
                "p90_duration": np.percentile(simulated_durations, 90),
            }
        )

    return pd.DataFrame(results)
