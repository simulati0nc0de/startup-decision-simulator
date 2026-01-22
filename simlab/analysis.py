"""Result analysis and metrics."""
import numpy as np
from typing import List, Dict


def analyze_results(trajectories: List[List[Dict]]) -> Dict:
    """
    Analyze simulation results and compute key metrics.

    Args:
        trajectories: List of simulation trajectories from run_monte_carlo

    Returns:
        Dictionary of metrics including:
        - n_simulations: Total number of simulations run
        - survival_probability: Fraction that survived the full horizon
        - n_survived, n_failed: Counts
        - final_cash_*: Distribution statistics (median, mean, percentiles)
        - avg/median_month_of_death: Timing of failures (if any died)

    Example:
        >>> trajectories = [
        ...     [{'cash': 100000, 'alive': True, 'month': 12}],
        ...     [{'cash': -5000, 'alive': False, 'month': 10, 'month_of_death': 10}]
        ... ]
        >>> metrics = analyze_results(trajectories)
        >>> 'survival_probability' in metrics
        True
        >>> 0 <= metrics['survival_probability'] <= 1
        True
    """
    n_sims = len(trajectories)

    # Extract final states
    final_states = [traj[-1] for traj in trajectories]

    # Survival analysis
    n_survived = sum(1 for state in final_states if state['alive'])
    survival_prob = n_survived / n_sims if n_sims > 0 else 0

    # Cash distribution
    final_cash = [state['cash'] for state in final_states]

    # Failure timing
    deaths = [state.get('month_of_death') for state in final_states if not state['alive']]

    metrics = {
        'n_simulations': n_sims,
        'survival_probability': survival_prob,
        'n_survived': n_survived,
        'n_failed': n_sims - n_survived,
        'final_cash_median': np.median(final_cash),
        'final_cash_mean': np.mean(final_cash),
        'final_cash_std': np.std(final_cash),
        'final_cash_p10': np.percentile(final_cash, 10),
        'final_cash_p25': np.percentile(final_cash, 25),
        'final_cash_p75': np.percentile(final_cash, 75),
        'final_cash_p90': np.percentile(final_cash, 90),
    }

    if deaths:
        metrics['avg_month_of_death'] = np.mean(deaths)
        metrics['median_month_of_death'] = np.median(deaths)

    return metrics


def print_summary(metrics: Dict):
    """
    Print a human-readable summary of results.

    Args:
        metrics: Dictionary of metrics from analyze_results

    Example:
        >>> metrics = {
        ...     'n_simulations': 100,
        ...     'survival_probability': 0.75,
        ...     'n_survived': 75,
        ...     'n_failed': 25,
        ...     'final_cash_median': 450000,
        ...     'final_cash_p10': -50000,
        ...     'final_cash_p25': 200000,
        ...     'final_cash_p75': 650000,
        ...     'final_cash_p90': 850000
        ... }
        >>> print_summary(metrics)  # doctest: +ELLIPSIS
        ============================================================
        SIMULATION RESULTS
        ============================================================
        ...
    """
    print("\n" + "="*60)
    print("SIMULATION RESULTS")
    print("="*60)

    print(f"\nSimulations run: {metrics['n_simulations']:,}")
    print(f"Survived: {metrics['n_survived']:,} ({metrics['survival_probability']:.1%})")
    print(f"Failed: {metrics['n_failed']:,} ({1-metrics['survival_probability']:.1%})")

    print(f"\nFinal Cash Distribution:")
    print(f"  P10:    ${metrics['final_cash_p10']:,.0f}")
    print(f"  P25:    ${metrics['final_cash_p25']:,.0f}")
    print(f"  Median: ${metrics['final_cash_median']:,.0f}")
    print(f"  P75:    ${metrics['final_cash_p75']:,.0f}")
    print(f"  P90:    ${metrics['final_cash_p90']:,.0f}")

    if 'avg_month_of_death' in metrics:
        print(f"\nFor failed simulations:")
        print(f"  Average month of death: {metrics['avg_month_of_death']:.1f}")
        print(f"  Median month of death: {metrics['median_month_of_death']:.1f}")

    print("\n" + "="*60 + "\n")
