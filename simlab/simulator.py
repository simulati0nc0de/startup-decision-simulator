"""Core simulation engine."""
import numpy as np
from typing import Dict, List
from .config import SimulationConfig
from .distributions import sample_distribution


def run_single_simulation(config: SimulationConfig, rng: np.random.Generator) -> List[Dict]:
    """
    Run a single simulation trajectory.

    Simulates a subscription business month-by-month, tracking cash, users,
    and survival status. The business dies if cash drops to zero or below.

    Args:
        config: Simulation configuration with all parameters
        rng: NumPy random number generator (for deterministic results)

    Returns:
        List of state dictionaries, one per month (including month 0)
        Each state contains: cash, users, month, alive, and (if dead) month_of_death

    Example:
        >>> from simlab.config import SimulationConfig
        >>> config = SimulationConfig(
        ...     name="test",
        ...     time_horizon_months=12,
        ...     n_simulations=1,
        ...     random_seed=42,
        ...     initial_cash=100000,
        ...     initial_users=100,
        ...     arpu={'type': 'constant', 'value': 50},
        ...     churn_rate={'type': 'constant', 'value': 0.05},
        ...     new_users={'type': 'constant', 'value': 10},
        ...     burn_rate={'type': 'constant', 'value': 5000}
        ... )
        >>> rng = np.random.Generator(np.random.PCG64(42))
        >>> trajectory = run_single_simulation(config, rng)
        >>> len(trajectory) > 0
        True
        >>> trajectory[0]['month'] == 0
        True
    """
    state = {
        'cash': config.initial_cash,
        'users': config.initial_users,
        'month': 0,
        'alive': True
    }

    history = [state.copy()]

    for month in range(1, config.time_horizon_months + 1):
        # Sample parameters for this month
        churn_rate = sample_distribution(config.churn_rate, rng)
        new_users = sample_distribution(config.new_users, rng)
        burn = sample_distribution(config.burn_rate, rng)
        arpu = sample_distribution(config.arpu, rng)

        # Apply dynamics
        # Users: apply churn, then add new users
        state['users'] = state['users'] * (1 - churn_rate) + new_users

        # Revenue from current users
        revenue = state['users'] * arpu

        # Profit/loss for the month
        profit = revenue - burn

        # Update cash
        state['cash'] += profit

        # Update month
        state['month'] = month

        # Check survival
        if state['cash'] <= 0:
            state['alive'] = False
            state['month_of_death'] = month
            history.append(state.copy())
            break

        history.append(state.copy())

    return history


def run_monte_carlo(config: SimulationConfig) -> List[List[Dict]]:
    """
    Run Monte Carlo simulation (N independent trajectories).

    Each simulation uses a unique random seed (base seed + simulation index)
    to ensure reproducibility while exploring different scenarios.

    Args:
        config: Simulation configuration with all parameters

    Returns:
        List of trajectories (each trajectory is a list of states)
        Length equals config.n_simulations

    Example:
        >>> from simlab.config import SimulationConfig
        >>> config = SimulationConfig(
        ...     name="test",
        ...     time_horizon_months=12,
        ...     n_simulations=10,
        ...     random_seed=42,
        ...     initial_cash=100000,
        ...     initial_users=100,
        ...     arpu={'type': 'constant', 'value': 50},
        ...     churn_rate={'type': 'uniform', 'low': 0.03, 'high': 0.07},
        ...     new_users={'type': 'uniform', 'low': 5, 'high': 15},
        ...     burn_rate={'type': 'constant', 'value': 5000}
        ... )
        >>> trajectories = run_monte_carlo(config)
        >>> len(trajectories) == 10
        True
    """
    all_trajectories = []

    for sim_idx in range(config.n_simulations):
        # Create RNG with unique seed for this simulation
        seed = config.random_seed + sim_idx
        rng = np.random.Generator(np.random.PCG64(seed))

        trajectory = run_single_simulation(config, rng)
        all_trajectories.append(trajectory)

        # Print progress for long runs
        if config.n_simulations >= 10000 and (sim_idx + 1) % 10000 == 0:
            print(f"  Progress: {sim_idx + 1:,} / {config.n_simulations:,} simulations")

    return all_trajectories
