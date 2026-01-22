"""
B2B SaaS simulation with sales capacity and hiring decisions.

This models the critical hiring timing decision:
- "Should we hire 2 SDRs now or wait 6 months?"
- SDRs have hiring lag (3 months to full productivity)
- Sales capacity limits (each SDR can handle N deals/month)
- Variable deal sizes, sales cycles, churn

Key insight: Hiring has lag. By the time you need capacity, it's too late.
But hiring too early burns cash and might kill you before SDRs pay off.
"""
import numpy as np
from typing import Dict, List, Tuple
from .config import SimulationConfig
from .distributions import sample_distribution


def run_single_b2b_saas_simulation(config: SimulationConfig, rng: np.random.Generator) -> List[Dict]:
    """
    Run a single B2B SaaS simulation with sales capacity model.

    Key mechanics:
    - Founder starts selling alone with limited capacity
    - Can hire SDRs at specific month
    - SDRs ramp over 3 months (30% → 60% → 100% productivity)
    - Each seller has max deals/month capacity
    - Inbound leads vs. outbound capacity
    - Churn reduces MRR
    - Cash tracking with burn rate

    Args:
        config: Simulation configuration
        rng: Random number generator

    Returns:
        List of state dictionaries tracking the business over time
    """
    state = {
        'cash': config.initial_cash,
        'mrr': config.initial_mrr,
        'customers': config.initial_customers,
        'month': 0,
        'alive': True,

        # Sales team
        'num_sdrs': 0,
        'sdr_ramp_months': [],  # Track how many months each SDR has been ramped

        # Cumulative metrics
        'total_revenue': 0,
        'total_sales_spend': 0,
        'total_burn': 0,
        'deals_closed': 0,
        'deals_lost_to_capacity': 0,  # Leads we couldn't handle
    }

    history = [state.copy()]

    for month in range(1, config.time_horizon_months + 1):
        # Sample uncertain parameters for this month
        churn_rate = sample_distribution(config.churn_rate, rng)
        deal_size = sample_distribution(config.deal_size, rng)  # Monthly MRR per deal
        inbound_leads = sample_distribution(config.inbound_leads, rng)
        base_burn = sample_distribution(config.base_burn, rng)

        # Check if we hire SDRs this month
        if month == config.hire_month and config.num_sdrs_to_hire > 0:
            state['num_sdrs'] = config.num_sdrs_to_hire
            # Initialize ramp tracking for each SDR (they all start at month 0 of ramp)
            state['sdr_ramp_months'] = [0] * config.num_sdrs_to_hire

        # Increment ramp months for existing SDRs
        if state['num_sdrs'] > 0:
            state['sdr_ramp_months'] = [min(m + 1, 3) for m in state['sdr_ramp_months']]

        # Calculate sales capacity
        # Founder capacity (always present)
        founder_capacity = sample_distribution(config.founder_capacity, rng)

        # SDR capacity (based on ramp)
        sdr_capacity = 0
        for ramp_month in state['sdr_ramp_months']:
            if ramp_month == 1:
                sdr_capacity += config.sdr_capacity_full * 0.30  # Month 1: 30%
            elif ramp_month == 2:
                sdr_capacity += config.sdr_capacity_full * 0.60  # Month 2: 60%
            elif ramp_month >= 3:
                sdr_capacity += config.sdr_capacity_full  # Month 3+: 100%

        total_capacity = founder_capacity + sdr_capacity

        # Determine deals closed (limited by capacity)
        deals_available = int(inbound_leads)
        deals_closed = min(deals_available, int(total_capacity))
        deals_lost = max(0, deals_available - int(total_capacity))

        state['deals_closed'] += deals_closed
        state['deals_lost_to_capacity'] += deals_lost

        # New MRR from closed deals
        new_mrr = 0
        for _ in range(deals_closed):
            new_mrr += sample_distribution(config.deal_size, rng)

        # Apply churn
        churned_mrr = state['mrr'] * churn_rate

        # Update MRR
        state['mrr'] = state['mrr'] + new_mrr - churned_mrr
        state['customers'] = state['customers'] + deals_closed - int(state['customers'] * churn_rate)

        # Calculate revenue (MRR collected this month)
        revenue = state['mrr']
        state['total_revenue'] += revenue

        # Calculate costs
        # SDR salaries (assume $6k/month per SDR fully loaded)
        sdr_cost = state['num_sdrs'] * config.sdr_salary_monthly

        # Total burn
        total_burn = base_burn + sdr_cost
        state['total_burn'] += total_burn
        state['total_sales_spend'] += sdr_cost

        # Net cash flow
        net_cash_flow = revenue - total_burn
        state['cash'] += net_cash_flow

        # Store monthly metrics
        state['month'] = month
        state['revenue_this_month'] = revenue
        state['burn_this_month'] = total_burn
        state['new_mrr_this_month'] = new_mrr
        state['churned_mrr_this_month'] = churned_mrr
        state['net_new_mrr'] = new_mrr - churned_mrr
        state['deals_closed_this_month'] = deals_closed
        state['deals_lost_this_month'] = deals_lost
        state['sales_capacity'] = total_capacity

        # Check survival
        if state['cash'] <= 0:
            state['alive'] = False
            state['month_of_death'] = month
            history.append(state.copy())
            break

        history.append(state.copy())

    return history


def run_b2b_saas_monte_carlo(config: SimulationConfig) -> List[List[Dict]]:
    """
    Run Monte Carlo simulation for B2B SaaS hiring decision.

    Args:
        config: Simulation configuration

    Returns:
        List of trajectories (each is a list of states)
    """
    all_trajectories = []

    for sim_idx in range(config.n_simulations):
        seed = config.random_seed + sim_idx
        rng = np.random.Generator(np.random.PCG64(seed))

        trajectory = run_single_b2b_saas_simulation(config, rng)
        all_trajectories.append(trajectory)

        # Progress reporting for long runs
        if config.n_simulations >= 10000 and (sim_idx + 1) % 10000 == 0:
            print(f"  Progress: {sim_idx + 1:,} / {config.n_simulations:,} simulations")

    return all_trajectories


def analyze_b2b_saas_results(trajectories: List[List[Dict]]) -> Dict:
    """
    Analyze B2B SaaS simulation results with focus on hiring decisions.

    Args:
        trajectories: List of simulation trajectories

    Returns:
        Dictionary of metrics including capacity constraints and growth
    """
    n_sims = len(trajectories)
    final_states = [traj[-1] for traj in trajectories]

    # Basic survival analysis
    n_survived = sum(1 for state in final_states if state['alive'])
    survival_prob = n_survived / n_sims if n_sims > 0 else 0

    # Cash distribution
    final_cash = [state['cash'] for state in final_states]
    final_mrr = [state['mrr'] for state in final_states]

    # Failure timing
    deaths = [state.get('month_of_death') for state in final_states if not state['alive']]

    # Capacity constraint analysis
    total_deals_closed = [state['deals_closed'] for state in final_states]
    total_deals_lost = [state['deals_lost_to_capacity'] for state in final_states]

    # What % of potential deals were we capacity-constrained on?
    capacity_constraint_rates = []
    for state in final_states:
        total_opportunities = state['deals_closed'] + state['deals_lost_to_capacity']
        if total_opportunities > 0:
            constraint_rate = state['deals_lost_to_capacity'] / total_opportunities
            capacity_constraint_rates.append(constraint_rate)

    # Growth trajectory (MRR at different months)
    mrr_month_6 = []
    mrr_month_12 = []
    mrr_month_18 = []

    for traj in trajectories:
        if len(traj) > 6:
            mrr_month_6.append(traj[6]['mrr'])
        if len(traj) > 12:
            mrr_month_12.append(traj[12]['mrr'])
        if len(traj) > 18:
            mrr_month_18.append(traj[18]['mrr'])

    metrics = {
        'n_simulations': n_sims,
        'survival_probability': survival_prob,
        'n_survived': n_survived,
        'n_failed': n_sims - n_survived,

        # Cash distribution
        'final_cash_median': np.median(final_cash),
        'final_cash_mean': np.mean(final_cash),
        'final_cash_p10': np.percentile(final_cash, 10),
        'final_cash_p90': np.percentile(final_cash, 90),

        # MRR growth
        'final_mrr_median': np.median(final_mrr),
        'final_mrr_p10': np.percentile(final_mrr, 10),
        'final_mrr_p90': np.percentile(final_mrr, 90),

        # Capacity constraints (THE KEY METRIC)
        'avg_deals_closed': np.mean(total_deals_closed),
        'avg_deals_lost_to_capacity': np.mean(total_deals_lost),
        'median_capacity_constraint_rate': np.median(capacity_constraint_rates) if capacity_constraint_rates else 0,

        # Growth trajectory
        'mrr_month_6_median': np.median(mrr_month_6) if mrr_month_6 else 0,
        'mrr_month_12_median': np.median(mrr_month_12) if mrr_month_12 else 0,
        'mrr_month_18_median': np.median(mrr_month_18) if mrr_month_18 else 0,
    }

    if deaths:
        metrics['avg_month_of_death'] = np.mean(deaths)
        metrics['median_month_of_death'] = np.median(deaths)

    return metrics


def print_b2b_saas_summary(metrics: Dict, scenario_name: str = ""):
    """
    Print B2B SaaS-specific summary highlighting hiring impact.

    Args:
        metrics: Dictionary of metrics from analyze_b2b_saas_results
        scenario_name: Name of the scenario (e.g., "Hire Now" vs "Wait 6 Months")
    """
    print("\n" + "="*70)
    if scenario_name:
        print(f"B2B SAAS SIMULATION: {scenario_name}")
    else:
        print("B2B SAAS SIMULATION RESULTS")
    print("="*70)

    print(f"\nSimulations run: {metrics['n_simulations']:,}")
    print(f"Survived: {metrics['n_survived']:,} ({metrics['survival_probability']:.1%})")
    print(f"Failed: {metrics['n_failed']:,} ({1-metrics['survival_probability']:.1%})")

    print(f"\nFinal Cash Distribution:")
    print(f"  P10:    ${metrics['final_cash_p10']:,.0f}")
    print(f"  Median: ${metrics['final_cash_median']:,.0f}")
    print(f"  P90:    ${metrics['final_cash_p90']:,.0f}")

    print(f"\nFinal MRR Distribution:")
    print(f"  P10:    ${metrics['final_mrr_p10']:,.0f}/month")
    print(f"  Median: ${metrics['final_mrr_median']:,.0f}/month")
    print(f"  P90:    ${metrics['final_mrr_p90']:,.0f}/month")

    print(f"\nMRR Growth Trajectory:")
    print(f"  Month 6:  ${metrics['mrr_month_6_median']:,.0f}/month (median)")
    print(f"  Month 12: ${metrics['mrr_month_12_median']:,.0f}/month (median)")
    print(f"  Month 18: ${metrics['mrr_month_18_median']:,.0f}/month (median)")

    if 'avg_month_of_death' in metrics:
        print(f"\nFor failed simulations:")
        print(f"  Average month of death: {metrics['avg_month_of_death']:.1f}")
        print(f"  Median month of death: {metrics['median_month_of_death']:.1f}")

    # CAPACITY ANALYSIS - This is the hiring decision insight!
    print(f"\n" + "="*70)
    print("SALES CAPACITY ANALYSIS (Why Hiring Timing Matters)")
    print("="*70)

    print(f"\nDeals Over Simulation:")
    print(f"  Average deals closed: {metrics['avg_deals_closed']:.0f}")
    print(f"  Average deals lost to capacity: {metrics['avg_deals_lost_to_capacity']:.0f}")
    print(f"  Capacity constraint rate: {metrics['median_capacity_constraint_rate']:.1%}")

    if metrics['median_capacity_constraint_rate'] > 0.20:
        print(f"\n  ⚠️  CAPACITY BOTTLENECK: Losing {metrics['median_capacity_constraint_rate']:.1%} of deals!")
        print(f"     You're leaving revenue on the table due to lack of sales capacity.")
    elif metrics['median_capacity_constraint_rate'] > 0.10:
        print(f"\n  ⚠️  Moderate capacity constraints ({metrics['median_capacity_constraint_rate']:.1%})")
        print(f"     Consider hiring soon if lead flow continues.")
    else:
        print(f"\n  ✅ Capacity is adequate ({metrics['median_capacity_constraint_rate']:.1%} constrained)")

    print("\n" + "="*70 + "\n")


def compare_scenarios(metrics_a: Dict, metrics_b: Dict, name_a: str, name_b: str):
    """
    Compare two hiring scenarios side-by-side.

    Args:
        metrics_a: Metrics from first scenario
        metrics_b: Metrics from second scenario
        name_a: Name of first scenario (e.g., "Hire Now")
        name_b: Name of second scenario (e.g., "Wait 6 Months")
    """
    print("\n" + "="*70)
    print(f"SCENARIO COMPARISON: {name_a} vs {name_b}")
    print("="*70)

    print(f"\n{'Metric':<40} {name_a:>12} {name_b:>12}")
    print("-" * 70)

    print(f"{'Survival Probability':<40} {metrics_a['survival_probability']:>11.1%} {metrics_b['survival_probability']:>11.1%}")
    print(f"{'Final MRR (median)':<40} ${metrics_a['final_mrr_median']:>10,.0f} ${metrics_b['final_mrr_median']:>10,.0f}")
    print(f"{'Final Cash (median)':<40} ${metrics_a['final_cash_median']:>10,.0f} ${metrics_b['final_cash_median']:>10,.0f}")
    print(f"{'Deals Closed':<40} {metrics_a['avg_deals_closed']:>11.0f} {metrics_b['avg_deals_closed']:>11.0f}")
    print(f"{'Deals Lost to Capacity':<40} {metrics_a['avg_deals_lost_to_capacity']:>11.0f} {metrics_b['avg_deals_lost_to_capacity']:>11.0f}")
    print(f"{'Capacity Constraint Rate':<40} {metrics_a['median_capacity_constraint_rate']:>11.1%} {metrics_b['median_capacity_constraint_rate']:>11.1%}")

    print("\n" + "="*70)
    print("RECOMMENDATION")
    print("="*70)

    # Calculate which scenario is better
    a_score = 0
    b_score = 0

    if metrics_a['survival_probability'] > metrics_b['survival_probability']:
        a_score += 3  # Survival is most important
    elif metrics_b['survival_probability'] > metrics_a['survival_probability']:
        b_score += 3

    if metrics_a['final_mrr_median'] > metrics_b['final_mrr_median']:
        a_score += 2  # Growth matters
    elif metrics_b['final_mrr_median'] > metrics_a['final_mrr_median']:
        b_score += 2

    if metrics_a['median_capacity_constraint_rate'] < metrics_b['median_capacity_constraint_rate']:
        a_score += 1  # Less constrained is better
    elif metrics_b['median_capacity_constraint_rate'] > metrics_a['median_capacity_constraint_rate']:
        b_score += 1

    if a_score > b_score:
        print(f"\n✅ RECOMMENDATION: {name_a}")
        print(f"\n   Higher survival ({metrics_a['survival_probability']:.1%} vs {metrics_b['survival_probability']:.1%})")
        print(f"   Better MRR growth (${metrics_a['final_mrr_median']:,.0f} vs ${metrics_b['final_mrr_median']:,.0f})")
        if metrics_a['median_capacity_constraint_rate'] < metrics_b['median_capacity_constraint_rate']:
            print(f"   Less capacity constrained ({metrics_a['median_capacity_constraint_rate']:.1%} vs {metrics_b['median_capacity_constraint_rate']:.1%})")
    elif b_score > a_score:
        print(f"\n✅ RECOMMENDATION: {name_b}")
        print(f"\n   Higher survival ({metrics_b['survival_probability']:.1%} vs {metrics_a['survival_probability']:.1%})")
        print(f"   Better MRR growth (${metrics_b['final_mrr_median']:,.0f} vs ${metrics_a['final_mrr_median']:,.0f})")
        if metrics_b['median_capacity_constraint_rate'] < metrics_a['median_capacity_constraint_rate']:
            print(f"   Less capacity constrained ({metrics_b['median_capacity_constraint_rate']:.1%} vs {metrics_a['median_capacity_constraint_rate']:.1%})")
    else:
        print(f"\n⚖️  RESULT: Both scenarios are roughly equivalent")
        print(f"\n   Similar survival rates and outcomes")
        print(f"   Consider other factors (team readiness, market timing)")

    print("\n" + "="*70 + "\n")
