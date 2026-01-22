"""
Burn rate increase simulation - Can you afford to increase spending?

Models the trade-off:
- Higher burn (hiring engineers, marketing) costs money
- But: May increase growth rate (better product, more leads)
- Risk: Run out of cash before the investment pays off

Key insight: Founders underestimate time to payoff and overestimate impact.
"""
import numpy as np
from typing import Dict, List
from .config import SimulationConfig
from .distributions import sample_distribution


def run_single_burn_simulation(config: SimulationConfig, rng: np.random.Generator) -> List[Dict]:
    """
    Run a single burn rate increase simulation.

    Key mechanics:
    - Start with baseline burn
    - At config.burn_increase_month, increase burn
    - Increased burn may improve growth rate (if hiring engineers/marketing)
    - Track if cash runs out before investment pays off

    Args:
        config: Simulation configuration
        rng: Random number generator

    Returns:
        List of state dictionaries tracking business over time
    """
    state = {
        'cash': config.initial_cash,
        'mrr': config.initial_mrr,
        'customers': config.initial_customers,
        'month': 0,
        'alive': True,
        'current_burn': 0,
        'burn_increased': False,
        'total_revenue': 0,
        'total_costs': 0,
        'months_until_profitable': None,
    }

    history = [state.copy()]

    for month in range(1, config.time_horizon_months + 1):
        # Check if we increase burn this month
        if month == config.burn_increase_month and not state['burn_increased']:
            state['burn_increased'] = True

        # Sample parameters (affected by whether burn increased)
        if state['burn_increased']:
            # After burn increase: higher costs, potentially better growth
            burn_rate = sample_distribution(config.burn_rate_new, rng)
            growth_rate = sample_distribution(config.growth_rate_new, rng)
        else:
            # Before burn increase: baseline
            burn_rate = sample_distribution(config.burn_rate, rng)
            growth_rate = sample_distribution(config.growth_rate, rng)

        churn_rate = sample_distribution(config.churn_rate, rng)

        # Apply growth and churn
        new_mrr = state['mrr'] * growth_rate
        churned_mrr = state['mrr'] * churn_rate

        state['mrr'] = state['mrr'] + new_mrr - churned_mrr
        state['customers'] = state['mrr'] / (state['mrr'] / state['customers']) if state['customers'] > 0 else 0

        # Revenue and costs
        revenue = state['mrr']
        costs = burn_rate

        state['total_revenue'] += revenue
        state['total_costs'] += costs
        state['current_burn'] = burn_rate

        # Cash flow
        net_cash_flow = revenue - costs
        state['cash'] += net_cash_flow

        # Track when we hit profitability (if ever)
        if state['months_until_profitable'] is None and revenue >= costs:
            state['months_until_profitable'] = month

        # Monthly metrics
        state['month'] = month
        state['revenue_this_month'] = revenue
        state['costs_this_month'] = costs
        state['net_cash_flow'] = net_cash_flow
        state['growth_rate_this_month'] = growth_rate

        # Check survival
        if state['cash'] <= 0:
            state['alive'] = False
            state['month_of_death'] = month
            history.append(state.copy())
            break

        history.append(state.copy())

    return history


def run_burn_monte_carlo(config: SimulationConfig) -> List[List[Dict]]:
    """Run Monte Carlo simulation for burn rate decision."""
    all_trajectories = []

    for sim_idx in range(config.n_simulations):
        seed = config.random_seed + sim_idx
        rng = np.random.Generator(np.random.PCG64(seed))

        trajectory = run_single_burn_simulation(config, rng)
        all_trajectories.append(trajectory)

        if config.n_simulations >= 10000 and (sim_idx + 1) % 10000 == 0:
            print(f"  Progress: {sim_idx + 1:,} / {config.n_simulations:,} simulations")

    return all_trajectories


def analyze_burn_results(trajectories: List[List[Dict]]) -> Dict:
    """Analyze burn rate simulation results."""
    n_sims = len(trajectories)
    final_states = [traj[-1] for traj in trajectories]

    # Basic survival
    n_survived = sum(1 for state in final_states if state['alive'])
    survival_prob = n_survived / n_sims if n_sims > 0 else 0

    # MRR and cash
    final_mrr = [state['mrr'] for state in final_states]
    final_cash = [state['cash'] for state in final_states]

    # Time to profitability
    months_to_profit = [state.get('months_until_profitable')
                       for state in final_states
                       if state.get('months_until_profitable') is not None]

    # Failure analysis
    deaths = [state.get('month_of_death') for state in final_states if not state['alive']]

    # MRR growth trajectory
    mrr_month_6 = []
    mrr_month_12 = []

    for traj in trajectories:
        if len(traj) > 6:
            mrr_month_6.append(traj[6]['mrr'])
        if len(traj) > 12:
            mrr_month_12.append(traj[12]['mrr'])

    metrics = {
        'n_simulations': n_sims,
        'survival_probability': survival_prob,
        'n_survived': n_survived,
        'n_failed': n_sims - n_survived,

        # MRR distribution
        'final_mrr_median': np.median(final_mrr),
        'final_mrr_p10': np.percentile(final_mrr, 10),
        'final_mrr_p90': np.percentile(final_mrr, 90),

        # Cash distribution
        'final_cash_median': np.median(final_cash),
        'final_cash_p10': np.percentile(final_cash, 10),
        'final_cash_p90': np.percentile(final_cash, 90),

        # Growth trajectory
        'mrr_month_6_median': np.median(mrr_month_6) if mrr_month_6 else 0,
        'mrr_month_12_median': np.median(mrr_month_12) if mrr_month_12 else 0,

        # Profitability
        'pct_reached_profitability': len(months_to_profit) / n_sims if n_sims > 0 else 0,
    }

    if months_to_profit:
        metrics['median_months_to_profitability'] = np.median(months_to_profit)

    if deaths:
        metrics['avg_month_of_death'] = np.mean(deaths)
        metrics['median_month_of_death'] = np.median(deaths)

    return metrics


def print_burn_summary(metrics: Dict, scenario_name: str = ""):
    """Print burn rate summary."""
    print("\n" + "="*70)
    if scenario_name:
        print(f"BURN RATE SIMULATION: {scenario_name}")
    else:
        print("BURN RATE SIMULATION RESULTS")
    print("="*70)

    print(f"\nSimulations run: {metrics['n_simulations']:,}")
    print(f"Survived: {metrics['n_survived']:,} ({metrics['survival_probability']:.1%})")
    print(f"Failed: {metrics['n_failed']:,} ({1-metrics['survival_probability']:.1%})")

    if metrics['survival_probability'] < 0.7:
        print(f"\n  ⚠️  HIGH RISK: {(1-metrics['survival_probability'])*100:.1f}% chance of running out of cash!")
    elif metrics['survival_probability'] < 0.9:
        print(f"\n  ⚠️  MODERATE RISK: {(1-metrics['survival_probability'])*100:.1f}% chance of failure")
    else:
        print(f"\n  ✅ LOW RISK: {metrics['survival_probability']:.1%} survival rate")

    print(f"\nFinal MRR Distribution:")
    print(f"  P10:    ${metrics['final_mrr_p10']:,.0f}/month")
    print(f"  Median: ${metrics['final_mrr_median']:,.0f}/month")
    print(f"  P90:    ${metrics['final_mrr_p90']:,.0f}/month")

    print(f"\nFinal Cash Distribution:")
    print(f"  P10:    ${metrics['final_cash_p10']:,.0f}")
    print(f"  Median: ${metrics['final_cash_median']:,.0f}")
    print(f"  P90:    ${metrics['final_cash_p90']:,.0f}")

    print(f"\nMRR Growth Trajectory:")
    print(f"  Month 6:  ${metrics['mrr_month_6_median']:,.0f}/month (median)")
    print(f"  Month 12: ${metrics['mrr_month_12_median']:,.0f}/month (median)")

    if 'median_months_to_profitability' in metrics:
        print(f"\nPath to Profitability:")
        print(f"  {metrics['pct_reached_profitability']:.1%} of scenarios reached profitability")
        print(f"  Median time to profitability: {metrics['median_months_to_profitability']:.0f} months")

    if 'avg_month_of_death' in metrics:
        print(f"\nFor failed simulations:")
        print(f"  Average month of death: {metrics['avg_month_of_death']:.1f}")
        print(f"  Median month of death: {metrics['median_month_of_death']:.1f}")

    print("\n" + "="*70 + "\n")


def compare_burn_scenarios(metrics_a: Dict, metrics_b: Dict, name_a: str, name_b: str):
    """Compare two burn rate scenarios."""
    print("\n" + "="*70)
    print(f"BURN RATE COMPARISON: {name_a} vs {name_b}")
    print("="*70)

    print(f"\n{'Metric':<40} {name_a:>15} {name_b:>15}")
    print("-" * 70)

    print(f"{'Survival Probability':<40} {metrics_a['survival_probability']:>14.1%} {metrics_b['survival_probability']:>14.1%}")
    print(f"{'Final MRR (median)':<40} ${metrics_a['final_mrr_median']:>13,.0f} ${metrics_b['final_mrr_median']:>13,.0f}")
    print(f"{'Final Cash (median)':<40} ${metrics_a['final_cash_median']:>13,.0f} ${metrics_b['final_cash_median']:>13,.0f}")

    if 'median_months_to_profitability' in metrics_a:
        print(f"{'Time to Profitability':<40} {metrics_a['median_months_to_profitability']:>14.0f}mo {metrics_b.get('median_months_to_profitability', 0):>14.0f}mo")

    print("\n" + "="*70)
    print("RECOMMENDATION")
    print("="*70)

    # Survival is paramount
    survival_diff = metrics_a['survival_probability'] - metrics_b['survival_probability']

    if abs(survival_diff) > 0.15:  # >15% difference in survival
        if survival_diff > 0:
            print(f"\n✅ RECOMMENDATION: {name_a}")
            print(f"\n   {abs(survival_diff)*100:.1f}pp higher survival rate")
            print(f"   ({metrics_a['survival_probability']:.1%} vs {metrics_b['survival_probability']:.1%})")
        else:
            print(f"\n✅ RECOMMENDATION: {name_b}")
            print(f"\n   {abs(survival_diff)*100:.1f}pp higher survival rate")
            print(f"   ({metrics_b['survival_probability']:.1%} vs {metrics_a['survival_probability']:.1%})")
    else:
        # Similar survival, compare MRR
        mrr_diff = metrics_a['final_mrr_median'] - metrics_b['final_mrr_median']
        mrr_diff_pct = (mrr_diff / metrics_b['final_mrr_median']) * 100 if metrics_b['final_mrr_median'] > 0 else 0

        if abs(mrr_diff_pct) < 10:
            print(f"\n⚖️  RESULT: Both scenarios are similar")
            print(f"\n   MRR difference is only {abs(mrr_diff_pct):.1f}%")
        elif mrr_diff > 0:
            print(f"\n✅ RECOMMENDATION: {name_a}")
            print(f"\n   {abs(mrr_diff_pct):.1f}% higher MRR")
            print(f"   Similar survival risk ({metrics_a['survival_probability']:.1%} vs {metrics_b['survival_probability']:.1%})")
        else:
            print(f"\n✅ RECOMMENDATION: {name_b}")
            print(f"\n   {abs(mrr_diff_pct):.1f}% higher MRR")
            print(f"   Similar survival risk ({metrics_b['survival_probability']:.1%} vs {metrics_a['survival_probability']:.1%})")

    print("\n" + "="*70 + "\n")
