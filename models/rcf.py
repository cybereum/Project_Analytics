"""Reference Class Forecasting (RCF) for project cost and schedule uplifts.

Implements the RCF methodology as described in:
- Flyvbjerg (2006) "From Nobel Prize to Project Management"
- Natarajan (2023) for offshore O&G application
- Batselier & Vanhoucke (2016) RCF vs EVM comparison

RCF corrects biased inside-view forecasts using empirical outcome
distributions from a reference class of comparable past projects.
"""

import logging
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
import pandas as pd
from scipy import stats as sp_stats

logger = logging.getLogger(__name__)


@dataclass
class RCFResult:
    """Results from Reference Class Forecasting analysis."""

    target: str
    sample_size: int
    mean_overrun: float
    median_overrun: float
    std_overrun: float
    skewness: float
    kurtosis: float
    pct_with_overrun: float
    # Uplifts at standard risk percentiles
    uplift_p10: float  # 10% acceptable risk
    uplift_p25: float  # 25% acceptable risk
    uplift_p50: float  # 50% acceptable risk (median)
    uplift_p75: float  # 75% acceptable risk
    uplift_p90: float  # 90% acceptable risk

    def summary(self) -> dict[str, Any]:
        return {
            "target": self.target,
            "sample_size": self.sample_size,
            "mean_overrun": f"{self.mean_overrun:.1%}",
            "median_overrun": f"{self.median_overrun:.1%}",
            "pct_with_overrun": f"{self.pct_with_overrun:.1%}",
            "uplift_p10": f"{self.uplift_p10:.1%}",
            "uplift_p25": f"{self.uplift_p25:.1%}",
            "uplift_p50": f"{self.uplift_p50:.1%}",
            "uplift_p75": f"{self.uplift_p75:.1%}",
            "uplift_p90": f"{self.uplift_p90:.1%}",
        }


class ReferenceClassForecaster:
    """Computes RCF uplifts from reference class distributions.

    The forecaster takes a distribution of past project overruns and
    computes the required uplift for a desired level of acceptable risk.

    A P10 uplift means there's a 10% chance the actual overrun will
    exceed this value — use for risk-averse planning.

    Example:
        rcf = ReferenceClassForecaster()
        rcf.fit(df, "cost_overrun_pct")
        uplift = rcf.get_uplift(acceptable_risk=0.25)  # P25 uplift
        adjusted_budget = fid_budget * (1 + uplift)
    """

    def __init__(self):
        self._cost_result: Optional[RCFResult] = None
        self._schedule_result: Optional[RCFResult] = None
        self._cost_distribution: Optional[np.ndarray] = None
        self._schedule_distribution: Optional[np.ndarray] = None

    def fit(
        self,
        df: pd.DataFrame,
        cost_column: str = "cost_overrun_pct",
        schedule_column: str = "schedule_overrun_pct",
    ) -> dict[str, RCFResult]:
        """Fit RCF from historical overrun distributions.

        Args:
            df: DataFrame with overrun data.
            cost_column: Column name for cost overruns (as fractions, e.g., 0.33 = 33%).
            schedule_column: Column name for schedule overruns.

        Returns:
            Dict with 'cost' and 'schedule' RCFResult objects.
        """
        results = {}

        if cost_column in df.columns:
            cost_data = df[cost_column].dropna().values
            self._cost_distribution = cost_data
            self._cost_result = self._compute_rcf(cost_data, "cost")
            results["cost"] = self._cost_result
            logger.info(
                "Cost RCF: mean=%.1f%%, P50 uplift=%.1f%%, P25 uplift=%.1f%%",
                self._cost_result.mean_overrun * 100,
                self._cost_result.uplift_p50 * 100,
                self._cost_result.uplift_p25 * 100,
            )

        if schedule_column in df.columns:
            sched_data = df[schedule_column].dropna().values
            self._schedule_distribution = sched_data
            self._schedule_result = self._compute_rcf(sched_data, "schedule")
            results["schedule"] = self._schedule_result
            logger.info(
                "Schedule RCF: mean=%.1f%%, P50 uplift=%.1f%%, P25 uplift=%.1f%%",
                self._schedule_result.mean_overrun * 100,
                self._schedule_result.uplift_p50 * 100,
                self._schedule_result.uplift_p25 * 100,
            )

        return results

    def _compute_rcf(self, data: np.ndarray, target: str) -> RCFResult:
        """Compute RCF statistics and uplift percentiles."""
        return RCFResult(
            target=target,
            sample_size=len(data),
            mean_overrun=float(np.mean(data)),
            median_overrun=float(np.median(data)),
            std_overrun=float(np.std(data)),
            skewness=float(sp_stats.skew(data)),
            kurtosis=float(sp_stats.kurtosis(data)),
            pct_with_overrun=float(np.mean(data > 0)),
            uplift_p10=float(np.percentile(data, 90)),  # P10 risk = 90th percentile overrun
            uplift_p25=float(np.percentile(data, 75)),
            uplift_p50=float(np.percentile(data, 50)),
            uplift_p75=float(np.percentile(data, 25)),
            uplift_p90=float(np.percentile(data, 10)),
        )

    def get_cost_uplift(self, acceptable_risk: float = 0.50) -> float:
        """Get cost uplift for a given acceptable risk level.

        Args:
            acceptable_risk: Probability that overrun exceeds the uplift.
                0.10 = conservative (90th percentile uplift)
                0.50 = median uplift

        Returns:
            Required uplift as a fraction (e.g., 0.21 = 21%).
        """
        if self._cost_distribution is None:
            raise RuntimeError("Not fitted. Call fit() first.")
        percentile = (1 - acceptable_risk) * 100
        return float(np.percentile(self._cost_distribution, percentile))

    def get_schedule_uplift(self, acceptable_risk: float = 0.50) -> float:
        """Get schedule uplift for a given acceptable risk level."""
        if self._schedule_distribution is None:
            raise RuntimeError("Not fitted. Call fit() first.")
        percentile = (1 - acceptable_risk) * 100
        return float(np.percentile(self._schedule_distribution, percentile))

    def compute_uplift_curve(
        self, target: str = "cost", num_points: int = 100
    ) -> pd.DataFrame:
        """Compute the full uplift-vs-risk curve for plotting.

        Returns DataFrame with 'acceptable_risk' and 'required_uplift' columns.
        As in Flyvbjerg (2006) Figure: x-axis = uplift, y-axis = risk percentile.
        """
        dist = (
            self._cost_distribution if target == "cost"
            else self._schedule_distribution
        )
        if dist is None:
            raise RuntimeError(f"No {target} distribution fitted.")

        risk_levels = np.linspace(0.01, 0.99, num_points)
        uplifts = [
            float(np.percentile(dist, (1 - r) * 100))
            for r in risk_levels
        ]

        return pd.DataFrame({
            "acceptable_risk": risk_levels,
            "required_uplift": uplifts,
        })

    def compute_cumulative_distribution(
        self, target: str = "cost", num_points: int = 200
    ) -> pd.DataFrame:
        """Compute the empirical CDF of overrun distribution.

        Returns DataFrame with 'overrun' and 'probability' columns.
        """
        dist = (
            self._cost_distribution if target == "cost"
            else self._schedule_distribution
        )
        if dist is None:
            raise RuntimeError(f"No {target} distribution fitted.")

        sorted_data = np.sort(dist)
        probabilities = np.arange(1, len(sorted_data) + 1) / len(sorted_data)

        return pd.DataFrame({
            "overrun": sorted_data,
            "probability": probabilities,
        })

    def compare_with_ml(
        self,
        ml_predictions: np.ndarray,
        actuals: np.ndarray,
        target: str = "cost",
    ) -> pd.DataFrame:
        """Compare RCF uplift accuracy against ML predictions.

        Replicates Table 15 from the paper: percentage of forecasts
        within 5%, 10%, and 15% accuracy.

        Returns DataFrame comparing RCF and ML at different accuracy thresholds.
        """
        rcf_result = self._cost_result if target == "cost" else self._schedule_result
        if rcf_result is None:
            raise RuntimeError(f"No {target} RCF fitted.")

        rcf_prediction = rcf_result.uplift_p50  # Use median as RCF point estimate
        rcf_errors = np.abs(actuals - rcf_prediction)
        ml_errors = np.abs(actuals - ml_predictions)

        thresholds = [0.05, 0.10, 0.15]
        rows = []
        for thresh in thresholds:
            rows.append({
                "accuracy_threshold": f"{thresh:.0%}",
                "ml_pct_accurate": float(np.mean(ml_errors <= thresh)),
                "rcf_pct_accurate": float(np.mean(rcf_errors <= thresh)),
            })

        return pd.DataFrame(rows)

    def get_results_summary(self) -> dict[str, Any]:
        """Return summary of all RCF results."""
        summary = {}
        if self._cost_result:
            summary["cost"] = self._cost_result.summary()
        if self._schedule_result:
            summary["schedule"] = self._schedule_result.summary()
        return summary
