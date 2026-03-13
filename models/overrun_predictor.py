"""Neural network models for cost and schedule overrun prediction.

Implements the ML approach from Natarajan (2023):
- Sequential neural networks trained on project features
- Separate models for cost and schedule overrun prediction
- Cross-validation for generalization assessment
- Comparison against Reference Class Forecasting baseline

Architecture options (from the paper):
- 4-layer model: 26-117-39-7 neurons (reLU/tanh/reLU/reLU + sigmoid output)
  Best training performance, prone to overfitting
- 2-layer model: 26-52 neurons (reLU/tanh + sigmoid output)
  Best generalization performance with regularization
"""

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score

logger = logging.getLogger(__name__)


@dataclass
class ModelConfig:
    """Configuration for overrun prediction model."""

    # Architecture
    hidden_layers: tuple = (52, 26)  # 2-layer model for generalization
    activation: str = "tanh"
    solver: str = "adam"
    max_iter: int = 2000
    learning_rate_init: float = 0.001
    early_stopping: bool = True
    validation_fraction: float = 0.15

    # Regularization
    alpha: float = 0.001  # L2 penalty

    # Training
    test_size: float = 0.15
    cv_folds: int = 10
    random_state: int = 42


@dataclass
class PredictionResult:
    """Results from model training and prediction."""

    target: str
    mse_train: float
    mse_test: float
    mse_cv: float
    r2_train: float
    r2_test: float
    pearson_train: float
    pearson_test: float
    predictions_train: np.ndarray = field(repr=False)
    predictions_test: np.ndarray = field(repr=False)
    actuals_train: np.ndarray = field(repr=False)
    actuals_test: np.ndarray = field(repr=False)
    cv_scores: list[float] = field(default_factory=list)

    def summary(self) -> dict[str, Any]:
        """Return a summary dict of key metrics."""
        return {
            "target": self.target,
            "mse_train": round(self.mse_train, 6),
            "mse_test": round(self.mse_test, 6),
            "mse_cv_mean": round(self.mse_cv, 6),
            "r2_train": round(self.r2_train, 4),
            "r2_test": round(self.r2_test, 4),
            "pearson_train": round(self.pearson_train, 4),
            "pearson_test": round(self.pearson_test, 4),
        }


class OverrunPredictor:
    """Neural network predictor for project cost and schedule overruns.

    Trains separate models for cost and schedule uplift prediction
    using project features, following the methodology in Natarajan (2023).

    Example:
        predictor = OverrunPredictor()
        predictor.fit(df, feature_cols, "cost_overrun_pct")
        predictions = predictor.predict(new_df[feature_cols])
    """

    def __init__(self, config: Optional[ModelConfig] = None):
        self.config = config or ModelConfig()
        self._cost_model: Optional[MLPRegressor] = None
        self._schedule_model: Optional[MLPRegressor] = None
        self._cost_scaler = StandardScaler()
        self._schedule_scaler = StandardScaler()
        self._feature_scaler = StandardScaler()
        self._feature_columns: list[str] = []
        self._cost_result: Optional[PredictionResult] = None
        self._schedule_result: Optional[PredictionResult] = None

    def _create_model(self) -> MLPRegressor:
        """Create a new MLP regressor with the configured architecture."""
        return MLPRegressor(
            hidden_layer_sizes=self.config.hidden_layers,
            activation=self.config.activation,
            solver=self.config.solver,
            max_iter=self.config.max_iter,
            learning_rate_init=self.config.learning_rate_init,
            early_stopping=self.config.early_stopping,
            validation_fraction=self.config.validation_fraction,
            alpha=self.config.alpha,
            random_state=self.config.random_state,
        )

    def fit(
        self,
        df: pd.DataFrame,
        feature_columns: list[str],
        cost_column: str = "cost_overrun_pct",
        schedule_column: str = "schedule_overrun_pct",
    ) -> dict[str, PredictionResult]:
        """Train cost and schedule overrun models.

        Args:
            df: DataFrame with project features and overrun outcomes.
            feature_columns: List of feature column names.
            cost_column: Column name for cost overrun target.
            schedule_column: Column name for schedule overrun target.

        Returns:
            Dict with 'cost' and 'schedule' PredictionResult objects.
        """
        self._feature_columns = feature_columns
        X = df[feature_columns].values.astype(float)
        X_scaled = self._feature_scaler.fit_transform(X)

        results = {}

        # Train cost model
        if cost_column in df.columns:
            y_cost = df[cost_column].values.astype(float)
            self._cost_model = self._create_model()
            self._cost_result = self._train_and_evaluate(
                self._cost_model, X_scaled, y_cost, "cost"
            )
            results["cost"] = self._cost_result
            logger.info("Cost model: MSE=%.4f (train), %.4f (test), R2=%.4f (test)",
                        self._cost_result.mse_train, self._cost_result.mse_test,
                        self._cost_result.r2_test)

        # Train schedule model
        if schedule_column in df.columns:
            y_sched = df[schedule_column].values.astype(float)
            self._schedule_model = self._create_model()
            self._schedule_result = self._train_and_evaluate(
                self._schedule_model, X_scaled, y_sched, "schedule"
            )
            results["schedule"] = self._schedule_result
            logger.info("Schedule model: MSE=%.4f (train), %.4f (test), R2=%.4f (test)",
                        self._schedule_result.mse_train, self._schedule_result.mse_test,
                        self._schedule_result.r2_test)

        return results

    def _train_and_evaluate(
        self,
        model: MLPRegressor,
        X: np.ndarray,
        y: np.ndarray,
        target_name: str,
    ) -> PredictionResult:
        """Train model and evaluate with train/test split and cross-validation."""
        cfg = self.config

        # Train/test split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=cfg.test_size, random_state=cfg.random_state
        )

        model.fit(X_train, y_train)

        pred_train = model.predict(X_train)
        pred_test = model.predict(X_test)

        # Cross-validation
        cv_scores = self._cross_validate(X, y)

        # Pearson correlations
        pearson_train = float(np.corrcoef(y_train, pred_train)[0, 1])
        pearson_test = float(np.corrcoef(y_test, pred_test)[0, 1]) if len(y_test) > 2 else 0.0

        return PredictionResult(
            target=target_name,
            mse_train=float(mean_squared_error(y_train, pred_train)),
            mse_test=float(mean_squared_error(y_test, pred_test)),
            mse_cv=float(np.mean(cv_scores)),
            r2_train=float(r2_score(y_train, pred_train)),
            r2_test=float(r2_score(y_test, pred_test)),
            pearson_train=pearson_train,
            pearson_test=pearson_test,
            predictions_train=pred_train,
            predictions_test=pred_test,
            actuals_train=y_train,
            actuals_test=y_test,
            cv_scores=cv_scores,
        )

    def _cross_validate(self, X: np.ndarray, y: np.ndarray) -> list[float]:
        """Run K-fold cross-validation, returning MSE per fold."""
        kf = KFold(
            n_splits=self.config.cv_folds,
            shuffle=True,
            random_state=self.config.random_state,
        )
        scores = []
        for train_idx, val_idx in kf.split(X):
            fold_model = self._create_model()
            fold_model.fit(X[train_idx], y[train_idx])
            pred = fold_model.predict(X[val_idx])
            scores.append(float(mean_squared_error(y[val_idx], pred)))
        return scores

    def predict_cost(self, df: pd.DataFrame) -> np.ndarray:
        """Predict cost overrun for new projects."""
        if self._cost_model is None:
            raise RuntimeError("Cost model not trained. Call fit() first.")
        X = self._feature_scaler.transform(df[self._feature_columns].values.astype(float))
        return self._cost_model.predict(X)

    def predict_schedule(self, df: pd.DataFrame) -> np.ndarray:
        """Predict schedule overrun for new projects."""
        if self._schedule_model is None:
            raise RuntimeError("Schedule model not trained. Call fit() first.")
        X = self._feature_scaler.transform(df[self._feature_columns].values.astype(float))
        return self._schedule_model.predict(X)

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """Predict both cost and schedule overruns.

        Returns DataFrame with predicted_cost_overrun and predicted_schedule_overrun.
        """
        result = df.copy()
        if self._cost_model is not None:
            result["predicted_cost_overrun"] = self.predict_cost(df)
        if self._schedule_model is not None:
            result["predicted_schedule_overrun"] = self.predict_schedule(df)
        return result

    def get_results_summary(self) -> dict[str, Any]:
        """Return summary of training results for both models."""
        summary = {}
        if self._cost_result:
            summary["cost"] = self._cost_result.summary()
        if self._schedule_result:
            summary["schedule"] = self._schedule_result.summary()
        return summary

    def save(self, output_dir: str) -> None:
        """Save model artifacts and results to directory."""
        import joblib

        path = Path(output_dir) / "models"
        path.mkdir(parents=True, exist_ok=True)

        if self._cost_model:
            joblib.dump(self._cost_model, path / "cost_model.joblib")
        if self._schedule_model:
            joblib.dump(self._schedule_model, path / "schedule_model.joblib")
        joblib.dump(self._feature_scaler, path / "feature_scaler.joblib")

        # Save results summary
        summary = self.get_results_summary()
        with open(path / "results_summary.json", "w") as f:
            json.dump(summary, f, indent=2)

        # Save config
        config_dict = {
            "hidden_layers": list(self.config.hidden_layers),
            "activation": self.config.activation,
            "solver": self.config.solver,
            "alpha": self.config.alpha,
            "max_iter": self.config.max_iter,
            "cv_folds": self.config.cv_folds,
            "feature_columns": self._feature_columns,
        }
        with open(path / "model_config.json", "w") as f:
            json.dump(config_dict, f, indent=2)

    @classmethod
    def load(cls, output_dir: str) -> "OverrunPredictor":
        """Load a saved predictor from directory."""
        import joblib

        path = Path(output_dir) / "models"

        with open(path / "model_config.json") as f:
            config_dict = json.load(f)

        config = ModelConfig(
            hidden_layers=tuple(config_dict["hidden_layers"]),
            activation=config_dict["activation"],
            solver=config_dict["solver"],
            alpha=config_dict["alpha"],
            max_iter=config_dict["max_iter"],
            cv_folds=config_dict["cv_folds"],
        )

        predictor = cls(config)
        predictor._feature_columns = config_dict["feature_columns"]
        predictor._feature_scaler = joblib.load(path / "feature_scaler.joblib")

        cost_path = path / "cost_model.joblib"
        if cost_path.exists():
            predictor._cost_model = joblib.load(cost_path)

        sched_path = path / "schedule_model.joblib"
        if sched_path.exists():
            predictor._schedule_model = joblib.load(sched_path)

        return predictor


def compare_model_architectures(
    df: pd.DataFrame,
    feature_columns: list[str],
    target_column: str,
    target_name: str = "overrun",
) -> pd.DataFrame:
    """Compare the 2-layer and 4-layer architectures from the paper.

    Returns a DataFrame comparing MSE and R2 across architectures.
    """
    architectures = {
        "2-layer (generalization)": ModelConfig(
            hidden_layers=(52, 26),
            activation="tanh",
            alpha=0.001,
        ),
        "4-layer (capacity)": ModelConfig(
            hidden_layers=(26, 117, 39, 7),
            activation="tanh",
            alpha=0.0001,
        ),
        "3-layer (balanced)": ModelConfig(
            hidden_layers=(64, 32, 16),
            activation="relu",
            alpha=0.001,
        ),
    }

    results = []
    for arch_name, config in architectures.items():
        predictor = OverrunPredictor(config)
        X = df[feature_columns].values.astype(float)
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        y = df[target_column].values.astype(float)

        model = predictor._create_model()
        result = predictor._train_and_evaluate(model, X_scaled, y, target_name)

        results.append({
            "architecture": arch_name,
            "layers": str(config.hidden_layers),
            "mse_train": result.mse_train,
            "mse_test": result.mse_test,
            "mse_cv": result.mse_cv,
            "r2_train": result.r2_train,
            "r2_test": result.r2_test,
            "pearson_test": result.pearson_test,
        })

    return pd.DataFrame(results)
