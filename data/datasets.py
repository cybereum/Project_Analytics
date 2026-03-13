"""Dataset generation and loading for major project sectors.

Generates realistic synthetic project performance datasets following
the statistical distributions documented in megaproject research:
- Natarajan (2023) - O&G offshore: +33% cost, +26% schedule overrun
- Flyvbjerg et al. (2003, 2018) - Infrastructure: +28% cost overrun
- Budzier & Flyvbjerg (2013) - IT: +107% cost, +37% schedule overrun
- Merrow (2011, 2012) - Mining/Industrial: +33% cost, +30% schedule
- EY (2014) - O&G upstream/downstream: +23% cost overrun

Overrun distributions are modeled as fat-tailed Birnbaum-Saunders
distributions, consistent with empirical findings.
"""

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from scipy import stats as sp_stats


@dataclass
class SectorConfig:
    """Statistical parameters for a project sector's overrun distribution."""

    name: str
    display_name: str
    # Cost overrun distribution parameters
    cost_overrun_mean: float
    cost_overrun_std: float
    cost_overrun_skew: float
    # Schedule overrun distribution parameters
    schedule_overrun_mean: float
    schedule_overrun_std: float
    schedule_overrun_skew: float
    # Project size parameters (USD billions)
    budget_mean: float
    budget_std: float
    budget_min: float
    # Duration parameters (years)
    duration_mean: float
    duration_std: float
    # Proportion of projects with overruns
    pct_cost_overrun: float
    pct_schedule_overrun: float
    # Number of features collected per project
    num_feature_columns: int = 18
    # Typical sample size in research
    typical_sample_size: int = 100


# Sector configurations derived from megaproject research literature
SECTOR_CONFIGS: dict[str, SectorConfig] = {
    "oil_and_gas": SectorConfig(
        name="oil_and_gas",
        display_name="Oil & Gas Offshore",
        cost_overrun_mean=0.328,
        cost_overrun_std=0.44,
        cost_overrun_skew=2.53,
        schedule_overrun_mean=0.256,
        schedule_overrun_std=0.32,
        schedule_overrun_skew=1.9,
        budget_mean=2.3,
        budget_std=2.0,
        budget_min=0.3,
        duration_mean=3.2,
        duration_std=1.1,
        pct_cost_overrun=0.80,
        pct_schedule_overrun=0.82,
        typical_sample_size=130,
    ),
    "infrastructure": SectorConfig(
        name="infrastructure",
        display_name="Infrastructure & Transportation",
        cost_overrun_mean=0.28,
        cost_overrun_std=0.40,
        cost_overrun_skew=2.1,
        schedule_overrun_mean=0.23,
        schedule_overrun_std=0.30,
        schedule_overrun_skew=1.7,
        budget_mean=1.8,
        budget_std=2.5,
        budget_min=0.2,
        duration_mean=5.0,
        duration_std=2.5,
        pct_cost_overrun=0.86,
        pct_schedule_overrun=0.84,
        typical_sample_size=150,
    ),
    "it_software": SectorConfig(
        name="it_software",
        display_name="IT & Software",
        cost_overrun_mean=1.072,
        cost_overrun_std=1.5,
        cost_overrun_skew=3.2,
        schedule_overrun_mean=0.373,
        schedule_overrun_std=0.50,
        schedule_overrun_skew=2.5,
        budget_mean=0.5,
        budget_std=0.8,
        budget_min=0.01,
        duration_mean=2.5,
        duration_std=1.5,
        pct_cost_overrun=0.85,
        pct_schedule_overrun=0.80,
        typical_sample_size=120,
    ),
    "mining": SectorConfig(
        name="mining",
        display_name="Mining & Resources",
        cost_overrun_mean=0.33,
        cost_overrun_std=0.45,
        cost_overrun_skew=2.3,
        schedule_overrun_mean=0.30,
        schedule_overrun_std=0.35,
        schedule_overrun_skew=2.0,
        budget_mean=3.0,
        budget_std=2.8,
        budget_min=0.5,
        duration_mean=4.0,
        duration_std=1.5,
        pct_cost_overrun=0.78,
        pct_schedule_overrun=0.75,
        typical_sample_size=100,
    ),
    "offshore_wind": SectorConfig(
        name="offshore_wind",
        display_name="Offshore Wind",
        cost_overrun_mean=0.20,
        cost_overrun_std=0.30,
        cost_overrun_skew=1.8,
        schedule_overrun_mean=0.18,
        schedule_overrun_std=0.25,
        schedule_overrun_skew=1.5,
        budget_mean=2.0,
        budget_std=1.5,
        budget_min=0.4,
        duration_mean=3.5,
        duration_std=1.0,
        pct_cost_overrun=0.70,
        pct_schedule_overrun=0.68,
        typical_sample_size=60,
    ),
    "nuclear": SectorConfig(
        name="nuclear",
        display_name="Nuclear Energy",
        cost_overrun_mean=1.17,
        cost_overrun_std=1.8,
        cost_overrun_skew=3.5,
        schedule_overrun_mean=0.64,
        schedule_overrun_std=0.80,
        schedule_overrun_skew=2.8,
        budget_mean=8.0,
        budget_std=5.0,
        budget_min=2.0,
        duration_mean=8.0,
        duration_std=3.0,
        pct_cost_overrun=0.97,
        pct_schedule_overrun=0.95,
        typical_sample_size=50,
    ),
}


def _generate_birnbaum_saunders_overruns(
    mean: float, std: float, size: int, rng: np.random.Generator
) -> np.ndarray:
    """Generate fat-tailed overrun samples using Birnbaum-Saunders distribution.

    The BS distribution models reliability/fatigue failures and provides
    the best fit to megaproject overrun data (Natarajan, 2023).
    """
    # Use scipy's fatiguelife (Birnbaum-Saunders) distribution for robust sampling.
    # BS(alpha, beta): mean = beta*(1 + alpha^2/2), var = (alpha*beta)^2*(1 + 5*alpha^2/4)
    if std <= 0 or mean <= 0:
        return rng.normal(loc=mean, scale=abs(std) + 0.01, size=size)

    beta = mean / (1 + (std / mean) ** 2 / 2)
    alpha = np.sqrt(max(2 * (mean / beta - 1), 0.01))
    alpha = max(alpha, 0.1)

    # Use scipy's fatiguelife for numerically stable sampling
    from scipy import stats as sp_stats

    samples = sp_stats.fatiguelife.rvs(
        alpha, loc=0, scale=beta, size=size, random_state=int(rng.integers(0, 2**31))
    )

    # Clamp to reasonable range
    samples = np.clip(samples, -0.5, mean + 5 * std)
    # Replace any remaining NaN/inf with mean
    samples = np.where(np.isfinite(samples), samples, mean)
    return samples


def _generate_project_features(
    size: int, sector: SectorConfig, rng: np.random.Generator
) -> pd.DataFrame:
    """Generate realistic project features matching the paper's 18-feature design matrix.

    Features identified from Natarajan (2023), Merrow (2011, 2012), EY (2014):
    1-5 ranked features, categorical features as dummy variables.
    """
    features = pd.DataFrame()

    # --- Continuous/ordinal features (1-5 scale) ---
    features["front_end_detail"] = rng.integers(1, 6, size=size)
    features["technology_novelty"] = rng.integers(1, 6, size=size)
    features["project_complexity"] = rng.integers(1, 6, size=size)
    features["lessons_learned"] = rng.integers(1, 6, size=size)
    features["team_experience"] = rng.integers(1, 6, size=size)

    # --- Size and duration ---
    features["fid_budget_bn"] = np.maximum(
        rng.normal(sector.budget_mean, sector.budget_std, size),
        sector.budget_min,
    )
    features["planned_duration_years"] = np.maximum(
        rng.normal(sector.duration_mean, sector.duration_std, size),
        0.5,
    )

    # --- Categorical features (dummy-encoded) ---
    # Company type
    features["company_type_ioc"] = rng.choice([0, 1], size=size, p=[0.4, 0.6])
    features["company_type_noc"] = 1 - features["company_type_ioc"]

    # Contract type
    contract_probs = [0.35, 0.30, 0.20, 0.15]
    contract = rng.choice(["epc_lumpsum", "epc_reimbursable", "epcm", "alliance"], size=size, p=contract_probs)
    features["contract_epc_lumpsum"] = (contract == "epc_lumpsum").astype(int)
    features["contract_epc_reimbursable"] = (contract == "epc_reimbursable").astype(int)
    features["contract_epcm"] = (contract == "epcm").astype(int)
    features["contract_alliance"] = (contract == "alliance").astype(int)

    # Region
    region_probs = [0.20, 0.20, 0.15, 0.15, 0.15, 0.10, 0.05]
    region = rng.choice(
        ["north_sea", "gulf_of_mexico", "west_africa", "se_asia", "australia", "brazil", "other"],
        size=size,
        p=region_probs,
    )
    features["region_north_sea"] = (region == "north_sea").astype(int)
    features["region_gulf_of_mexico"] = (region == "gulf_of_mexico").astype(int)
    features["region_west_africa"] = (region == "west_africa").astype(int)
    features["region_se_asia"] = (region == "se_asia").astype(int)
    features["region_australia"] = (region == "australia").astype(int)
    features["region_brazil"] = (region == "brazil").astype(int)

    # Water depth category (for offshore sectors)
    features["is_deepwater"] = rng.choice([0, 1], size=size, p=[0.45, 0.55])

    return features


def generate_sector_dataset(
    sector_name: str,
    num_projects: Optional[int] = None,
    random_seed: int = 42,
) -> pd.DataFrame:
    """Generate a synthetic project dataset for a given sector.

    Creates realistic project data with features and overrun outcomes
    following fat-tailed distributions from megaproject research.

    Args:
        sector_name: Key from SECTOR_CONFIGS (e.g., 'oil_and_gas').
        num_projects: Number of projects to generate. Defaults to sector typical.
        random_seed: Random seed for reproducibility.

    Returns:
        DataFrame with project features and cost/schedule overrun outcomes.
    """
    if sector_name not in SECTOR_CONFIGS:
        raise ValueError(
            f"Unknown sector '{sector_name}'. "
            f"Available: {list(SECTOR_CONFIGS.keys())}"
        )

    sector = SECTOR_CONFIGS[sector_name]
    size = num_projects or sector.typical_sample_size
    rng = np.random.default_rng(random_seed)

    # Generate features
    df = _generate_project_features(size, sector, rng)

    # Generate overrun outcomes using Birnbaum-Saunders distributions
    cost_overruns = _generate_birnbaum_saunders_overruns(
        sector.cost_overrun_mean, sector.cost_overrun_std, size, rng
    )
    schedule_overruns = _generate_birnbaum_saunders_overruns(
        sector.schedule_overrun_mean, sector.schedule_overrun_std, size, rng
    )

    # Apply overrun probability (some projects finish on/under budget)
    cost_mask = rng.random(size) < sector.pct_cost_overrun
    schedule_mask = rng.random(size) < sector.pct_schedule_overrun
    cost_overruns[~cost_mask] = rng.uniform(-0.10, 0.05, (~cost_mask).sum())
    schedule_overruns[~schedule_mask] = rng.uniform(-0.08, 0.03, (~schedule_mask).sum())

    # Add correlation between features and overruns
    # Higher complexity/novelty -> larger overruns (from paper findings)
    complexity_effect = (df["project_complexity"].values - 3) * 0.04
    novelty_effect = (df["technology_novelty"].values - 3) * 0.03
    # Better front-end/experience -> smaller overruns
    frontend_effect = (df["front_end_detail"].values - 3) * -0.03
    experience_effect = (df["team_experience"].values - 3) * -0.02
    lessons_effect = (df["lessons_learned"].values - 3) * -0.02

    feature_effect = (
        complexity_effect + novelty_effect + frontend_effect
        + experience_effect + lessons_effect
    )

    cost_overruns += feature_effect + rng.normal(0, 0.03, size)
    schedule_overruns += feature_effect * 0.7 + rng.normal(0, 0.02, size)

    # Compute actual outcomes
    df["cost_overrun_pct"] = np.round(cost_overruns, 4)
    df["schedule_overrun_pct"] = np.round(schedule_overruns, 4)
    df["actual_cost_bn"] = np.round(
        df["fid_budget_bn"] * (1 + df["cost_overrun_pct"]), 3
    )
    df["actual_duration_years"] = np.round(
        df["planned_duration_years"] * (1 + df["schedule_overrun_pct"]), 2
    )

    # Add metadata columns
    df.insert(0, "project_id", range(1, size + 1))
    df.insert(1, "sector", sector.display_name)

    return df


def load_sector_dataset(sector_name: str, data_dir: Optional[str] = None) -> pd.DataFrame:
    """Load a sector dataset from CSV, generating it if it doesn't exist.

    Args:
        sector_name: Sector key (e.g., 'oil_and_gas').
        data_dir: Directory containing CSV files. Defaults to data/ in project root.

    Returns:
        DataFrame with project features and overrun outcomes.
    """
    if data_dir is None:
        data_dir = str(Path(__file__).parent)

    csv_path = os.path.join(data_dir, f"{sector_name}.csv")

    if os.path.exists(csv_path):
        return pd.read_csv(csv_path)

    # Generate and save if not found
    df = generate_sector_dataset(sector_name)
    df.to_csv(csv_path, index=False)
    return df


def load_all_sectors(data_dir: Optional[str] = None) -> pd.DataFrame:
    """Load and combine datasets from all available sectors.

    Returns a single DataFrame with a 'sector' column identifying each project's sector.
    """
    frames = []
    for sector_name in SECTOR_CONFIGS:
        df = load_sector_dataset(sector_name, data_dir)
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def list_available_sectors() -> list[dict[str, str]]:
    """Return list of available sector names and display names."""
    return [
        {"name": cfg.name, "display_name": cfg.display_name}
        for cfg in SECTOR_CONFIGS.values()
    ]


def get_feature_columns() -> list[str]:
    """Return the list of feature column names used for ML prediction."""
    return [
        "front_end_detail",
        "technology_novelty",
        "project_complexity",
        "lessons_learned",
        "team_experience",
        "fid_budget_bn",
        "planned_duration_years",
        "company_type_ioc",
        "company_type_noc",
        "contract_epc_lumpsum",
        "contract_epc_reimbursable",
        "contract_epcm",
        "contract_alliance",
        "region_north_sea",
        "region_gulf_of_mexico",
        "region_west_africa",
        "region_se_asia",
        "region_australia",
        "region_brazil",
        "is_deepwater",
    ]


def get_target_columns() -> dict[str, str]:
    """Return mapping of target names to column names."""
    return {
        "cost": "cost_overrun_pct",
        "schedule": "schedule_overrun_pct",
    }
