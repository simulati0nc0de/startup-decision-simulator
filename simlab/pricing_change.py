"""
Pricing change simulation - Should you raise (or lower) prices?

Models the trade-off:
- Higher prices = more revenue per customer
- But: Higher churn + lower conversion on new signups

Key insight: The break-even churn increase is not intuitive.
Founders guess wrong about when a price increase stops being worth it.
"""
import numpy as np
from typing import Dict, List
from .config import SimulationConfig
from .distributions import sample_distribution


def run_single_pricing_simulation(config: SimulationConfig, rng: np.random.Generator) -> List[Dict]:
    """
    Run a single pricing change simulation.

    Key mechanics:
    - Start with current price
    - At config.price_change_month, change to new price
    - New price affects churn rate (increases) and conversion (decreases)
    - But revenue per customer increases
    - Net effect determines if it's worth it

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
        'current_price': config.current_price,
        'price_changed': False,
        'total_revenue': 0,
        'total_costs': 0,
    }

    history = [state.copy()]

    for month in range(1, config.time_horizon_months + 1):
        # Check if we change price this month
        if month == config.price_change_month and not state['price_changed']:
            state['current_price'] = config.new_price
            state['price_changed'] = True

        # Sample parameters (affected by whether price changed)
        if state['price_changed']:
            # After price change: higher churn, fewer conversions
            churn_rate = sample_distribution(config.churn_rate_new, rng)
            new_customers = sample_distribution(config.new_customers_new, rng)
        else:
            # Before price change: baseline metrics
            churn_rate = sample_distribution(config.churn_rate, rng)
            new_customers = sample_distribution(config.new_customers, rng)

        burn_rate = sample_distribution(config.burn_rate, rng)

        # Apply churn
        customers_lost = state['customers'] * churn_rate
        state['customers'] = state['customers'] - customers_lost + new_customers

        # Calculate MRR (all customers pay current price)
        state['mrr'] = state['customers'] * state['current_price']

        # Revenue and costs
        revenue = state['mrr']
        costs = burn_rate

        state['total_revenue'] += revenue
        state['total_costs'] += costs

        # Cash flow
        net_cash_flow = revenue - costs
        state['cash'] += net_cash_flow

        # Monthly metrics
        state['month'] = month
        state['revenue_this_month'] = revenue
        state['costs_this_month'] = costs
        state['net_cash_flow'] = net_cash_flow
        state['churn_rate_this_month'] = churn_rate
        state['new_customers_this_month'] = new_customers

        # Check survival
        if state['cash'] <= 0:
            state['alive'] = False
            state['month_of_death'] = month
            history.append(state.copy())
            break

        history.append(state.copy())

    return history


def run_pricing_monte_carlo(config: SimulationConfig) -> List[List[Dict]]:
    """Run Monte Carlo simulation for pricing change decision."""
    all_trajectories = []

    for sim_idx in range(config.n_simulations):
        seed = config.random_seed + sim_idx
        rng = np.random.Generator(np.random.PCG64(seed))

        trajectory = run_single_pricing_simulation(config, rng)
        all_trajectories.append(trajectory)

        if config.n_simulations >= 10000 and (sim_idx + 1) % 10000 == 0:
            print(f"  Progress: {sim_idx + 1:,} / {config.n_simulations:,} simulations")

    return all_trajectories


def analyze_pricing_results(trajectories: List[List[Dict]]) -> Dict:
    """Analyze pricing change simulation results."""
    n_sims = len(trajectories)
    final_states = [traj[-1] for traj in trajectories]

    # Basic survival
    n_survived = sum(1 for state in final_states if state['alive'])
    survival_prob = n_survived / n_sims if n_sims > 0 else 0

    # MRR and cash
    final_mrr = [state['mrr'] for state in final_states]
    final_cash = [state['cash'] for state in final_states]
    final_customers = [state['customers'] for state in final_states]

    # Revenue impact
    total_revenue = [state['total_revenue'] for state in final_states]

    # Price change tracking
    price_before = [traj[0]['current_price'] for traj in trajectories]
    price_after = [traj[-1]['current_price'] for traj in trajectories]

    # Customer impact (did we lose customers after price change?)
    customers_at_price_change = []
    customers_after_price_change = []

    for traj in trajectories:
        for state in traj:
            if state.get('price_changed') and len(customers_at_price_change) < n_sims:
                # Found the moment of price change
                customers_at_price_change.append(state['customers'])
                # Look 3 months later
                later_month = min(state['month'] + 3, len(traj) - 1)
                if later_month < len(traj):
                    customers_after_price_change.append(traj[later_month]['customers'])
                break

    metrics = {
        'n_simulations': n_sims,
        'survival_probability': survival_prob,
        'n_survived': n_survived,
        'n_failed': n_sims - n_survived,

        # MRR distribution
        'final_mrr_median': np.median(final_mrr),
        'final_mrr_mean': np.mean(final_mrr),
        'final_mrr_p10': np.percentile(final_mrr, 10),
        'final_mrr_p90': np.percentile(final_mrr, 90),

        # Cash distribution
        'final_cash_median': np.median(final_cash),
        'final_cash_p10': np.percentile(final_cash, 10),
        'final_cash_p90': np.percentile(final_cash, 90),

        # Customer impact
        'final_customers_median': np.median(final_customers),
        'total_revenue_median': np.median(total_revenue),

        # Price change impact
        'avg_price_before': np.mean(price_before),
        'avg_price_after': np.mean(price_after),
    }

    # Customer retention after price change
    if customers_at_price_change and customers_after_price_change:
        retention_rates = [after / before if before > 0 else 1.0
                          for before, after in zip(customers_at_price_change, customers_after_price_change)]
        metrics['customer_retention_3mo_after_change'] = np.median(retention_rates)

    return metrics


def print_pricing_summary(metrics: Dict, scenario_name: str = ""):
    """Print pricing change summary."""
    print("\n" + "="*70)
    if scenario_name:
        print(f"PRICING CHANGE SIMULATION: {scenario_name}")
    else:
        print("PRICING CHANGE SIMULATION RESULTS")
    print("="*70)

    print(f"\nSimulations run: {metrics['n_simulations']:,}")
    print(f"Survived: {metrics['n_survived']:,} ({metrics['survival_probability']:.1%})")
    print(f"Failed: {metrics['n_failed']:,} ({1-metrics['survival_probability']:.1%})")

    print(f"\nFinal MRR Distribution:")
    print(f"  P10:    ${metrics['final_mrr_p10']:,.0f}/month")
    print(f"  Median: ${metrics['final_mrr_median']:,.0f}/month")
    print(f"  P90:    ${metrics['final_mrr_p90']:,.0f}/month")

    print(f"\nFinal Cash Distribution:")
    print(f"  P10:    ${metrics['final_cash_p10']:,.0f}")
    print(f"  Median: ${metrics['final_cash_median']:,.0f}")
    print(f"  P90:    ${metrics['final_cash_p90']:,.0f}")

    print(f"\nFinal Customer Count:")
    print(f"  Median: {metrics['final_customers_median']:.0f} customers")

    print(f"\nTotal Revenue Over Simulation:")
    print(f"  Median: ${metrics['total_revenue_median']:,.0f}")

    # Price change impact
    if 'customer_retention_3mo_after_change' in metrics:
        retention = metrics['customer_retention_3mo_after_change']
        print(f"\nPrice Change Impact:")
        print(f"  Price before: ${metrics['avg_price_before']:.2f}/month")
        print(f"  Price after: ${metrics['avg_price_after']:.2f}/month")
        print(f"  Customer retention (3 months after): {retention:.1%}")

        if retention < 0.85:
            print(f"\n  ⚠️  SIGNIFICANT CHURN: Lost {(1-retention)*100:.1f}% of customers after price change")
        elif retention < 0.95:
            print(f"\n  ⚠️  Moderate churn: Lost {(1-retention)*100:.1f}% of customers")
        else:
            print(f"\n  ✅ Minimal churn: Only lost {(1-retention)*100:.1f}% of customers")

    print("\n" + "="*70 + "\n")


def compare_pricing_scenarios(metrics_a: Dict, metrics_b: Dict, name_a: str, name_b: str):
    """Compare two pricing scenarios."""
    print("\n" + "="*70)
    print(f"PRICING SCENARIO COMPARISON: {name_a} vs {name_b}")
    print("="*70)

    print(f"\n{'Metric':<40} {name_a:>15} {name_b:>15}")
    print("-" * 70)

    print(f"{'Survival Probability':<40} {metrics_a['survival_probability']:>14.1%} {metrics_b['survival_probability']:>14.1%}")
    print(f"{'Final MRR (median)':<40} ${metrics_a['final_mrr_median']:>13,.0f} ${metrics_b['final_mrr_median']:>13,.0f}")
    print(f"{'Final Cash (median)':<40} ${metrics_a['final_cash_median']:>13,.0f} ${metrics_b['final_cash_median']:>13,.0f}")
    print(f"{'Final Customers (median)':<40} {metrics_a['final_customers_median']:>14.0f} {metrics_b['final_customers_median']:>14.0f}")
    print(f"{'Total Revenue (median)':<40} ${metrics_a['total_revenue_median']:>13,.0f} ${metrics_b['total_revenue_median']:>13,.0f}")

    # Calculate revenue difference
    rev_diff = metrics_a['total_revenue_median'] - metrics_b['total_revenue_median']
    rev_diff_pct = (rev_diff / metrics_b['total_revenue_median']) * 100 if metrics_b['total_revenue_median'] > 0 else 0

    print("\n" + "="*70)
    print("RECOMMENDATION")
    print("="*70)

    if metrics_a['survival_probability'] < 0.9 and metrics_b['survival_probability'] >= 0.9:
        print(f"\n✅ RECOMMENDATION: {name_b}")
        print(f"\n   {name_a} has unacceptable survival risk ({metrics_a['survival_probability']:.1%})")
    elif metrics_b['survival_probability'] < 0.9 and metrics_a['survival_probability'] >= 0.9:
        print(f"\n✅ RECOMMENDATION: {name_a}")
        print(f"\n   {name_b} has unacceptable survival risk ({metrics_b['survival_probability']:.1%})")
    else:
        # Both survive, compare revenue
        if abs(rev_diff_pct) < 5:
            print(f"\n⚖️  RESULT: Both scenarios are roughly equivalent")
            print(f"\n   Revenue difference is only {abs(rev_diff_pct):.1f}%")
        elif rev_diff > 0:
            print(f"\n✅ RECOMMENDATION: {name_a}")
            print(f"\n   {abs(rev_diff_pct):.1f}% more total revenue (${abs(rev_diff):,.0f})")
            print(f"   MRR: ${metrics_a['final_mrr_median']:,.0f} vs ${metrics_b['final_mrr_median']:,.0f}")
        else:
            print(f"\n✅ RECOMMENDATION: {name_b}")
            print(f"\n   {abs(rev_diff_pct):.1f}% more total revenue (${abs(rev_diff):,.0f})")
            print(f"   MRR: ${metrics_b['final_mrr_median']:,.0f} vs ${metrics_a['final_mrr_median']:,.0f}")

    print("\n" + "="*70 + "\n")
