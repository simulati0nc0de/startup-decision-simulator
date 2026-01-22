#!/usr/bin/env python3
"""
Simple CLI to run v0.1 simulations.

Usage:
    python run_simulation.py scenarios/basic_subscription.yaml
    python run_simulation.py scenarios/moviepass.yaml
    python run_simulation.py scenarios/hire_sdrs_now.yaml

This script loads a YAML configuration file, runs the Monte Carlo simulation,
analyzes the results, and prints a summary to the console.

The script auto-detects the simulation type based on the config name.
"""
import sys
from simlab.config import load_config, load_moviepass_config, load_b2b_saas_config
from simlab.simulator import run_monte_carlo
from simlab.analysis import analyze_results, print_summary
from simlab.moviepass import run_moviepass_monte_carlo, analyze_moviepass_results, print_moviepass_summary
from simlab.b2b_saas import run_b2b_saas_monte_carlo, analyze_b2b_saas_results, print_b2b_saas_summary


def main():
    """Main entry point for the simulation CLI."""
    if len(sys.argv) != 2:
        print("Usage: python run_simulation.py <scenario.yaml>")
        print("\nExamples:")
        print("  python run_simulation.py scenarios/basic_subscription.yaml")
        print("  python run_simulation.py scenarios/moviepass.yaml")
        sys.exit(1)

    yaml_path = sys.argv[1]

    print(f"Loading configuration from: {yaml_path}")

    # Detect simulation type from filename
    is_moviepass = 'moviepass' in yaml_path.lower()
    is_b2b_saas = 'sdr' in yaml_path.lower() or 'hire' in yaml_path.lower() or 'b2b' in yaml_path.lower()

    try:
        if is_moviepass:
            config = load_moviepass_config(yaml_path)
        elif is_b2b_saas:
            config = load_b2b_saas_config(yaml_path)
        else:
            config = load_config(yaml_path)
    except FileNotFoundError:
        print(f"Error: File not found: {yaml_path}")
        sys.exit(1)
    except KeyError as e:
        print(f"Error: Missing required configuration key: {e}")
        sys.exit(1)

    print(f"Scenario: {config.name}")
    print(f"Running {config.n_simulations:,} simulations over {config.time_horizon_months} months...")
    print()

    # Run appropriate simulation type
    if is_moviepass:
        trajectories = run_moviepass_monte_carlo(config)
        print("Analyzing MoviePass results...")
        metrics = analyze_moviepass_results(trajectories)
        print_moviepass_summary(metrics)
    elif is_b2b_saas:
        trajectories = run_b2b_saas_monte_carlo(config)
        print("Analyzing B2B SaaS results...")
        metrics = analyze_b2b_saas_results(trajectories)
        print_b2b_saas_summary(metrics)
    else:
        trajectories = run_monte_carlo(config)
        print("Analyzing results...")
        metrics = analyze_results(trajectories)
        print_summary(metrics)


if __name__ == '__main__':
    main()
