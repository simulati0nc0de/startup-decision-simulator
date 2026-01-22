"""Configuration loading and validation."""
import yaml
from dataclasses import dataclass
from typing import Dict, Any, Optional


@dataclass
class SimulationConfig:
    """Configuration for a simulation run."""
    name: str
    time_horizon_months: int
    n_simulations: int
    random_seed: int
    initial_cash: float
    initial_users: int

    # Basic subscription fields
    arpu: Optional[Dict[str, Any]] = None
    churn_rate: Optional[Dict[str, Any]] = None
    new_users: Optional[Dict[str, Any]] = None
    burn_rate: Optional[Dict[str, Any]] = None

    # MoviePass-specific fields
    heavy_user_fraction: Optional[Dict[str, Any]] = None
    churn_rate_light: Optional[Dict[str, Any]] = None
    churn_rate_heavy: Optional[Dict[str, Any]] = None
    movies_per_light: Optional[Dict[str, Any]] = None
    movies_per_heavy: Optional[Dict[str, Any]] = None
    ticket_cost: Optional[Dict[str, Any]] = None
    subscription_price: Optional[Dict[str, Any]] = None
    fixed_costs: Optional[Dict[str, Any]] = None

    # B2B SaaS fields
    initial_mrr: Optional[float] = None
    initial_customers: Optional[int] = None
    deal_size: Optional[Dict[str, Any]] = None
    inbound_leads: Optional[Dict[str, Any]] = None
    base_burn: Optional[Dict[str, Any]] = None
    founder_capacity: Optional[Dict[str, Any]] = None
    sdr_capacity_full: Optional[float] = None
    sdr_salary_monthly: Optional[float] = None
    hire_month: Optional[int] = None
    num_sdrs_to_hire: Optional[int] = None

    # Pricing change fields
    current_price: Optional[float] = None
    new_price: Optional[float] = None
    price_change_month: Optional[int] = None
    churn_rate_new: Optional[Dict[str, Any]] = None
    new_customers: Optional[Dict[str, Any]] = None
    new_customers_new: Optional[Dict[str, Any]] = None

    # Burn rate change fields
    burn_rate_new: Optional[Dict[str, Any]] = None
    burn_increase_month: Optional[int] = None
    growth_rate: Optional[Dict[str, Any]] = None
    growth_rate_new: Optional[Dict[str, Any]] = None


def load_config(yaml_path: str) -> SimulationConfig:
    """
    Load simulation config from YAML file.

    Args:
        yaml_path: Path to YAML configuration file

    Returns:
        SimulationConfig object with all parameters

    Raises:
        FileNotFoundError: If YAML file doesn't exist
        KeyError: If required keys are missing from YAML
    """
    with open(yaml_path, 'r') as f:
        data = yaml.safe_load(f)

    return SimulationConfig(
        name=data['name'],
        time_horizon_months=data['time_horizon_months'],
        n_simulations=data['n_simulations'],
        random_seed=data['random_seed'],
        initial_cash=data['initial_state']['cash'],
        initial_users=data['initial_state']['users'],
        arpu=data['monthly']['arpu'],
        churn_rate=data['monthly']['churn_rate'],
        new_users=data['monthly']['new_users'],
        burn_rate=data['monthly']['burn_rate']
    )


def load_moviepass_config(yaml_path: str) -> SimulationConfig:
    """
    Load MoviePass simulation config from YAML file.

    MoviePass scenarios have different structure than basic subscription
    due to user segmentation and usage-based costs.

    Args:
        yaml_path: Path to YAML configuration file

    Returns:
        SimulationConfig object with MoviePass parameters

    Raises:
        FileNotFoundError: If YAML file doesn't exist
        KeyError: If required keys are missing from YAML
    """
    with open(yaml_path, 'r') as f:
        data = yaml.safe_load(f)

    return SimulationConfig(
        name=data['name'],
        time_horizon_months=data['time_horizon_months'],
        n_simulations=data['n_simulations'],
        random_seed=data['random_seed'],
        initial_cash=data['initial_cash'],
        initial_users=data['initial_users'],
        heavy_user_fraction=data['heavy_user_fraction'],
        churn_rate_light=data['churn_rate_light'],
        churn_rate_heavy=data['churn_rate_heavy'],
        new_users=data['new_users'],
        movies_per_light=data['movies_per_light'],
        movies_per_heavy=data['movies_per_heavy'],
        ticket_cost=data['ticket_cost'],
        subscription_price=data['subscription_price'],
        fixed_costs=data['fixed_costs']
    )


def load_b2b_saas_config(yaml_path: str) -> SimulationConfig:
    """
    Load B2B SaaS simulation config from YAML file.

    B2B SaaS scenarios model sales capacity and hiring decisions.

    Args:
        yaml_path: Path to YAML configuration file

    Returns:
        SimulationConfig object with B2B SaaS parameters

    Raises:
        FileNotFoundError: If YAML file doesn't exist
        KeyError: If required keys are missing from YAML
    """
    with open(yaml_path, 'r') as f:
        data = yaml.safe_load(f)

    return SimulationConfig(
        name=data['name'],
        time_horizon_months=data['time_horizon_months'],
        n_simulations=data['n_simulations'],
        random_seed=data['random_seed'],
        initial_cash=data['initial_cash'],
        initial_users=0,  # Not used in B2B SaaS model
        initial_mrr=data['initial_mrr'],
        initial_customers=data['initial_customers'],
        churn_rate=data['churn_rate'],
        deal_size=data['deal_size'],
        inbound_leads=data['inbound_leads'],
        base_burn=data['base_burn'],
        founder_capacity=data['founder_capacity'],
        sdr_capacity_full=data['sdr_capacity_full'],
        sdr_salary_monthly=data['sdr_salary_monthly'],
        hire_month=data['hire_month'],
        num_sdrs_to_hire=data['num_sdrs_to_hire']
    )


def load_pricing_config(yaml_path: str) -> SimulationConfig:
    """Load pricing change simulation config."""
    with open(yaml_path, 'r') as f:
        data = yaml.safe_load(f)

    return SimulationConfig(
        name=data['name'],
        time_horizon_months=data['time_horizon_months'],
        n_simulations=data['n_simulations'],
        random_seed=data['random_seed'],
        initial_cash=data['initial_cash'],
        initial_users=0,
        initial_mrr=data['initial_mrr'],
        initial_customers=data['initial_customers'],
        current_price=data['current_price'],
        new_price=data['new_price'],
        price_change_month=data['price_change_month'],
        churn_rate=data['churn_rate'],
        churn_rate_new=data['churn_rate_new'],
        new_customers=data['new_customers'],
        new_customers_new=data['new_customers_new'],
        burn_rate=data['burn_rate']
    )


def load_burn_config(yaml_path: str) -> SimulationConfig:
    """Load burn rate change simulation config."""
    with open(yaml_path, 'r') as f:
        data = yaml.safe_load(f)

    return SimulationConfig(
        name=data['name'],
        time_horizon_months=data['time_horizon_months'],
        n_simulations=data['n_simulations'],
        random_seed=data['random_seed'],
        initial_cash=data['initial_cash'],
        initial_users=0,
        initial_mrr=data['initial_mrr'],
        initial_customers=data['initial_customers'],
        churn_rate=data['churn_rate'],
        burn_rate=data['burn_rate'],
        burn_rate_new=data['burn_rate_new'],
        burn_increase_month=data['burn_increase_month'],
        growth_rate=data['growth_rate'],
        growth_rate_new=data['growth_rate_new']
    )
