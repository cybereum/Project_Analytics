"""Distribution fitting for project overrun data.

Fits parametric distributions to empirical overrun data and tests
goodness-of-fit, following the methodology in Natarajan (2023):
- Normal, Exponential, Birnbaum-Saunders, Pareto distributions
- Kolmogorov-Smirnov goodness-of-fit testing
- Synthetic overrun distribution generation from fitted parameters
- K-Means clustering for joint cost-schedule overrun analysis
"""

import logging
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
import pandas as pd
from scipy import stats as sp_stats
from sklearn.cluster import KMeans

logger = logging.getLogger(__name__)


@dataclass
class FitResult:
    """Result of fitting a distribution to overrun data."""

    distribution_name: str
    parameters: dict[str, float]
    ks_statistic: float
    ks_pvalue: float
    is_good_fit: bool  # p > 0.05

    def summary(self) -> dict[str, Any]:
        return {
            "distribution": self.distribution_name,
            "ks_statistic": round(self.ks_statistic, 4),
            "ks_pvalue": round(self.ks_pvalue, 4),
            "is_good_fit": self.is_good_fit,
            **{k: round(v, 4) for k, v in self.parameters.items()},
        }


class DistributionFitter:
    """Fit and compare distributions to project overrun data.

    Tests Normal, Exponential, Birnbaum-Saunders (fatigue life),
    and Pareto distributions using the Kolmogorov-Smirnov test.

    Example:
        fitter = DistributionFitter()
        results = fitter.fit(cost_overruns)
        best = fitter.get_best_fit()
        synthetic = fitter.generate_synthetic(best, n=10000)
    """

    def __init__(self):
        self._fit_results: list[FitResult] = []
        self._data: Optional[np.ndarray] = None

    def fit(self, data: np.ndarray) -> list[FitResult]:
        """Fit multiple distributions to the overrun data.

        Args:
            data: Array of overrun values (as fractions, e.g., 0.33 = 33%).

        Returns:
            List of FitResult objects sorted by KS p-value (best first).
        """
        self._data = data
        self._fit_results = []

        # Shift data to positive domain for distributions requiring it
        data_positive = data[data > 0] if np.any(data > 0) else np.abs(data) + 0.01

        # 1. Normal distribution
        self._fit_results.append(self._fit_normal(data))

        # 2. Exponential distribution (positive data only)
        if len(data_positive) > 5:
            self._fit_results.append(self._fit_exponential(data_positive))

        # 3. Birnbaum-Saunders / Fatigue Life distribution
        if len(data_positive) > 5:
            self._fit_results.append(self._fit_fatiguelife(data_positive))

        # 4. Lognormal distribution (positive data only)
        if len(data_positive) > 5:
            self._fit_results.append(self._fit_lognormal(data_positive))

        # Sort by p-value descending (best fit first)
        self._fit_results.sort(key=lambda r: r.ks_pvalue, reverse=True)

        for result in self._fit_results:
            logger.info(
                "  %s: KS=%.4f, p=%.4f %s",
                result.distribution_name,
                result.ks_statistic,
                result.ks_pvalue,
                "(GOOD FIT)" if result.is_good_fit else "",
            )

        return self._fit_results

    def _fit_normal(self, data: np.ndarray) -> FitResult:
        """Fit normal distribution."""
        mu, sigma = sp_stats.norm.fit(data)
        ks_stat, ks_p = sp_stats.kstest(data, "norm", args=(mu, sigma))
        return FitResult(
            distribution_name="Normal",
            parameters={"mu": mu, "sigma": sigma},
            ks_statistic=ks_stat,
            ks_pvalue=ks_p,
            is_good_fit=ks_p > 0.05,
        )

    def _fit_exponential(self, data: np.ndarray) -> FitResult:
        """Fit exponential distribution."""
        loc, scale = sp_stats.expon.fit(data)
        ks_stat, ks_p = sp_stats.kstest(data, "expon", args=(loc, scale))
        return FitResult(
            distribution_name="Exponential",
            parameters={"loc": loc, "scale": scale},
            ks_statistic=ks_stat,
            ks_pvalue=ks_p,
            is_good_fit=ks_p > 0.05,
        )

    def _fit_fatiguelife(self, data: np.ndarray) -> FitResult:
        """Fit Birnbaum-Saunders (fatigue life) distribution.

        This distribution provided the best fit to both cost (p=.14)
        and schedule (p=.89) overruns in Natarajan (2023).
        """
        c, loc, scale = sp_stats.fatiguelife.fit(data)
        ks_stat, ks_p = sp_stats.kstest(
            data, "fatiguelife", args=(c, loc, scale)
        )
        return FitResult(
            distribution_name="Birnbaum-Saunders",
            parameters={"c": c, "loc": loc, "scale": scale},
            ks_statistic=ks_stat,
            ks_pvalue=ks_p,
            is_good_fit=ks_p > 0.05,
        )

    def _fit_lognormal(self, data: np.ndarray) -> FitResult:
        """Fit lognormal distribution."""
        s, loc, scale = sp_stats.lognorm.fit(data)
        ks_stat, ks_p = sp_stats.kstest(data, "lognorm", args=(s, loc, scale))
        return FitResult(
            distribution_name="Lognormal",
            parameters={"s": s, "loc": loc, "scale": scale},
            ks_statistic=ks_stat,
            ks_pvalue=ks_p,
            is_good_fit=ks_p > 0.05,
        )

    def get_best_fit(self) -> FitResult:
        """Return the best-fitting distribution (highest KS p-value)."""
        if not self._fit_results:
            raise RuntimeError("No fits computed. Call fit() first.")
        return self._fit_results[0]

    def generate_synthetic(
        self,
        fit_result: Optional[FitResult] = None,
        n: int = 10000,
        random_seed: int = 42,
    ) -> np.ndarray:
        """Generate synthetic overrun samples from a fitted distribution.

        Used for RCF when actual distribution sample is small,
        as demonstrated in the paper with BS-generated distributions.

        Args:
            fit_result: FitResult to sample from. Defaults to best fit.
            n: Number of samples to generate.
            random_seed: Random seed for reproducibility.

        Returns:
            Array of synthetic overrun samples.
        """
        if fit_result is None:
            fit_result = self.get_best_fit()

        rng = np.random.default_rng(random_seed)
        params = fit_result.parameters

        dist_name = fit_result.distribution_name
        if dist_name == "Normal":
            return rng.normal(params["mu"], params["sigma"], n)
        elif dist_name == "Exponential":
            return sp_stats.expon.rvs(
                loc=params["loc"], scale=params["scale"],
                size=n, random_state=random_seed,
            )
        elif dist_name == "Birnbaum-Saunders":
            return sp_stats.fatiguelife.rvs(
                params["c"], loc=params["loc"], scale=params["scale"],
                size=n, random_state=random_seed,
            )
        elif dist_name == "Lognormal":
            return sp_stats.lognorm.rvs(
                params["s"], loc=params["loc"], scale=params["scale"],
                size=n, random_state=random_seed,
            )
        else:
            raise ValueError(f"Unknown distribution: {dist_name}")

    def get_comparison_table(self) -> pd.DataFrame:
        """Return a comparison table of all fitted distributions."""
        return pd.DataFrame([r.summary() for r in self._fit_results])


def cluster_cost_schedule_overruns(
    df: pd.DataFrame,
    cost_column: str = "cost_overrun_pct",
    schedule_column: str = "schedule_overrun_pct",
    max_clusters: int = 8,
) -> dict[str, Any]:
    """Cluster projects by joint cost and schedule overruns.

    Implements K-Means clustering as in Natarajan (2023) to identify:
    - Cluster 1: Moderate cost+schedule overruns (majority)
    - Cluster 2: High cost overrun projects
    - Cluster 3: High schedule overrun projects
    - Higher k: Separates black swans and dragon kings

    Args:
        df: DataFrame with cost and schedule overrun columns.
        cost_column: Cost overrun column name.
        schedule_column: Schedule overrun column name.
        max_clusters: Maximum number of clusters to evaluate.

    Returns:
        Dict with 'optimal_k', 'wcss_scores', 'labels', 'cluster_stats'.
    """
    X = df[[cost_column, schedule_column]].dropna().values

    # Compute WCSS for elbow method
    wcss_scores = []
    for k in range(1, min(max_clusters + 1, len(X))):
        kmeans = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=42)
        kmeans.fit(X)
        wcss_scores.append({"k": k, "wcss": kmeans.inertia_})

    # Use 3 clusters as per paper findings
    optimal_k = 3
    kmeans = KMeans(n_clusters=optimal_k, init="k-means++", n_init=10, random_state=42)
    labels = kmeans.fit_predict(X)

    # Compute per-cluster statistics
    cluster_stats = []
    for c in range(optimal_k):
        mask = labels == c
        cluster_stats.append({
            "cluster": c,
            "count": int(mask.sum()),
            "mean_cost_overrun": float(X[mask, 0].mean()),
            "mean_schedule_overrun": float(X[mask, 1].mean()),
            "std_cost_overrun": float(X[mask, 0].std()),
            "std_schedule_overrun": float(X[mask, 1].std()),
        })

    return {
        "optimal_k": optimal_k,
        "wcss_scores": pd.DataFrame(wcss_scores),
        "labels": labels,
        "cluster_stats": pd.DataFrame(cluster_stats),
        "centroids": kmeans.cluster_centers_,
    }
