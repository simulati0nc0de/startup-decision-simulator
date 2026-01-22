"""
MoviePass simulation - Subscription with user segmentation and usage-based costs.

This models the structural failure of MoviePass:
- Light users (watch few movies) churn faster
- Heavy users (watch many movies) stick around
- Result: Average cost per user increases over time (adverse selection)
- At $9.95/month with ~$10/ticket, this creates a death spiral
"""
import numpy as np
from typing import Dict, List, Tuple
from .config import SimulationConfig
from .distributions import sample_distribution


def run_single_moviepass_simulation(config: SimulationConfig, rng: np.random.Generator) -> List[Dict]:
    """
    Run a single MoviePass simulation with user segmentation.

    Key differences from basic subscription:
    - Users are segmented into light/heavy watchers
    - Cost is usage-based (movies_watched × ticket_price)
    - Churn rates differ by segment (light users churn more)

    Args:
        config: Simulation configuration
        rng: Random number generator

    Returns:
        List of state dictionaries tracking the business over time
    """
    # Sample the initial split between light and heavy users
    heavy_user_fraction = sample_distribution(config.heavy_user_fraction, rng)

    state = {
        'cash': config.initial_cash,
        'users_light': int(config.initial_users * (1 - heavy_user_fraction)),
        'users_heavy': int(config.initial_users * heavy_user_fraction),
        'total_users': config.initial_users,
        'month': 0,
        'alive': True,
        'total_movies_watched': 0,
        'total_revenue': 0,
        'total_costs': 0,
    }

    history = [state.copy()]

    for month in range(1, config.time_horizon_months + 1):
        # Sample parameters for this month
        churn_rate_light = sample_distribution(config.churn_rate_light, rng)
        churn_rate_heavy = sample_distribution(config.churn_rate_heavy, rng)

        new_users = sample_distribution(config.new_users, rng)
        new_heavy_fraction = sample_distribution(config.heavy_user_fraction, rng)

        movies_per_light = sample_distribution(config.movies_per_light, rng)
        movies_per_heavy = sample_distribution(config.movies_per_heavy, rng)

        ticket_cost = sample_distribution(config.ticket_cost, rng)
        subscription_price = sample_distribution(config.subscription_price, rng)
        fixed_costs = sample_distribution(config.fixed_costs, rng)

        # Apply churn (more light users leave, heavy users stick around)
        state['users_light'] = state['users_light'] * (1 - churn_rate_light)
        state['users_heavy'] = state['users_heavy'] * (1 - churn_rate_heavy)

        # Add new users (split between light and heavy)
        new_users_light = new_users * (1 - new_heavy_fraction)
        new_users_heavy = new_users * new_heavy_fraction

        state['users_light'] += new_users_light
        state['users_heavy'] += new_users_heavy
        state['total_users'] = state['users_light'] + state['users_heavy']

        # Calculate usage (movies watched)
        movies_watched_light = state['users_light'] * movies_per_light
        movies_watched_heavy = state['users_heavy'] * movies_per_heavy
        total_movies = movies_watched_light + movies_watched_heavy

        state['total_movies_watched'] += total_movies

        # Calculate revenue (subscription fees)
        revenue = state['total_users'] * subscription_price
        state['total_revenue'] += revenue

        # Calculate variable costs (tickets MoviePass has to buy)
        variable_costs = total_movies * ticket_cost

        # Total costs
        total_costs = variable_costs + fixed_costs
        state['total_costs'] += total_costs

        # Profit/loss for the month
        profit = revenue - total_costs

        # Update cash
        state['cash'] += profit
        state['month'] = month

        # Store key metrics for this month
        state['revenue_this_month'] = revenue
        state['costs_this_month'] = total_costs
        state['movies_this_month'] = total_movies
        state['avg_movies_per_user'] = total_movies / state['total_users'] if state['total_users'] > 0 else 0
        state['cost_per_user'] = total_costs / state['total_users'] if state['total_users'] > 0 else 0

        # Check survival
        if state['cash'] <= 0:
            state['alive'] = False
            state['month_of_death'] = month
            history.append(state.copy())
            break

        history.append(state.copy())

    return history


def run_moviepass_monte_carlo(config: SimulationConfig) -> List[List[Dict]]:
    """
    Run Monte Carlo simulation for MoviePass.

    Args:
        config: Simulation configuration

    Returns:
        List of trajectories (each is a list of states)
    """
    all_trajectories = []

    for sim_idx in range(config.n_simulations):
        seed = config.random_seed + sim_idx
        rng = np.random.Generator(np.random.PCG64(seed))

        trajectory = run_single_moviepass_simulation(config, rng)
        all_trajectories.append(trajectory)

        # Progress reporting for long runs
        if config.n_simulations >= 10000 and (sim_idx + 1) % 10000 == 0:
            print(f"  Progress: {sim_idx + 1:,} / {config.n_simulations:,} simulations")

    return all_trajectories


def analyze_moviepass_results(trajectories: List[List[Dict]]) -> Dict:
    """
    Analyze MoviePass simulation results with focus on adverse selection.

    Args:
        trajectories: List of simulation trajectories

    Returns:
        Dictionary of metrics including adverse selection indicators
    """
    n_sims = len(trajectories)
    final_states = [traj[-1] for traj in trajectories]

    # Basic survival analysis
    n_survived = sum(1 for state in final_states if state['alive'])
    survival_prob = n_survived / n_sims if n_sims > 0 else 0

    # Cash distribution
    final_cash = [state['cash'] for state in final_states]

    # Failure timing
    deaths = [state.get('month_of_death') for state in final_states if not state['alive']]

    # Adverse selection metrics
    # Track how average movies per user changes over time
    avg_movies_month_1 = []
    avg_movies_month_6 = []
    avg_movies_month_12 = []

    for traj in trajectories:
        if len(traj) > 1:
            avg_movies_month_1.append(traj[1].get('avg_movies_per_user', 0))
        if len(traj) > 6:
            avg_movies_month_6.append(traj[6].get('avg_movies_per_user', 0))
        if len(traj) > 12:
            avg_movies_month_12.append(traj[12].get('avg_movies_per_user', 0))

    # User composition changes
    initial_heavy_fraction = []
    final_heavy_fraction = []

    for traj in trajectories:
        if len(traj) > 0:
            init_state = traj[0]
            if init_state['total_users'] > 0:
                initial_heavy_fraction.append(init_state['users_heavy'] / init_state['total_users'])

        final_state = traj[-1]
        if final_state['total_users'] > 0:
            final_heavy_fraction.append(final_state['users_heavy'] / final_state['total_users'])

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

        # Adverse selection evidence
        'avg_movies_month_1': np.mean(avg_movies_month_1) if avg_movies_month_1 else 0,
        'avg_movies_month_6': np.mean(avg_movies_month_6) if avg_movies_month_6 else 0,
        'avg_movies_month_12': np.mean(avg_movies_month_12) if avg_movies_month_12 else 0,

        'initial_heavy_user_pct': np.mean(initial_heavy_fraction) * 100 if initial_heavy_fraction else 0,
        'final_heavy_user_pct': np.mean(final_heavy_fraction) * 100 if final_heavy_fraction else 0,
    }

    if deaths:
        metrics['avg_month_of_death'] = np.mean(deaths)
        metrics['median_month_of_death'] = np.median(deaths)

    return metrics


def print_moviepass_summary(metrics: Dict):
    """
    Print MoviePass-specific summary highlighting adverse selection.

    Args:
        metrics: Dictionary of metrics from analyze_moviepass_results
    """
    print("\n" + "="*70)
    print("MOVIEPASS SIMULATION RESULTS")
    print("="*70)

    print(f"\nSimulations run: {metrics['n_simulations']:,}")
    print(f"Survived: {metrics['n_survived']:,} ({metrics['survival_probability']:.1%})")
    print(f"Failed: {metrics['n_failed']:,} ({1-metrics['survival_probability']:.1%})")

    print(f"\nFinal Cash Distribution:")
    print(f"  P10:    ${metrics['final_cash_p10']:,.0f}")
    print(f"  Median: ${metrics['final_cash_median']:,.0f}")
    print(f"  P90:    ${metrics['final_cash_p90']:,.0f}")

    if 'avg_month_of_death' in metrics:
        print(f"\nFor failed simulations:")
        print(f"  Average month of death: {metrics['avg_month_of_death']:.1f}")
        print(f"  Median month of death: {metrics['median_month_of_death']:.1f}")

    # ADVERSE SELECTION ANALYSIS - This is the key insight!
    print(f"\n" + "="*70)
    print("ADVERSE SELECTION ANALYSIS (Why MoviePass Failed)")
    print("="*70)

    print(f"\nAverage Movies Per User Over Time:")
    print(f"  Month 1:  {metrics['avg_movies_month_1']:.2f} movies/user")
    print(f"  Month 6:  {metrics['avg_movies_month_6']:.2f} movies/user")
    print(f"  Month 12: {metrics['avg_movies_month_12']:.2f} movies/user")

    if metrics['avg_movies_month_12'] > metrics['avg_movies_month_1']:
        increase_pct = ((metrics['avg_movies_month_12'] / metrics['avg_movies_month_1']) - 1) * 100
        print(f"\n  ⚠️  DEATH SPIRAL: Usage increased {increase_pct:.1f}% as light users left!")

    print(f"\nUser Composition Shift:")
    print(f"  Heavy users at start: {metrics['initial_heavy_user_pct']:.1f}%")
    print(f"  Heavy users at end:   {metrics['final_heavy_user_pct']:.1f}%")

    if metrics['final_heavy_user_pct'] > metrics['initial_heavy_user_pct']:
        print(f"\n  ⚠️  ADVERSE SELECTION: Heavy users became larger share of base!")
        print(f"     (Light users churned faster, leaving expensive customers)")

    print("\n" + "="*70)
    print("KEY INSIGHT: At $9.95/month, this model CANNOT work with unlimited usage.")
    print("Light users subsidize heavy users, but light users leave faster.")
    print("This creates a death spiral where average cost per user rises over time.")
    print("="*70 + "\n")
