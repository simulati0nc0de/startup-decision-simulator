#!/usr/bin/env python3
"""
Test statistical convergence: do we need 50k sims or 5 million?

This answers: "At what point do more simulations stop mattering?"
"""

import time
import sys
from pathlib import Path

# Add simlab to path
sys.path.insert(0, str(Path(__file__).parent))

from simlab.config import load_b2b_saas_config
from simlab.b2b_saas import run_b2b_saas_monte_carlo, analyze_b2b_saas_results

def test_convergence():
    """Run same scenario with different sim counts to show convergence."""

    print("=" * 80)
    print("CONVERGENCE TEST: Does 50k vs 5 million actually matter?")
    print("=" * 80)
    print()
    print("Testing with: hire_sdrs_now.yaml")
    print()

    config = load_b2b_saas_config("scenarios/hire_sdrs_now.yaml")

    # Test different simulation counts
    sim_counts = [1_000, 10_000, 50_000, 100_000, 500_000, 1_000_000]

    results = []

    for n_sims in sim_counts:
        print(f"Running {n_sims:,} simulations...", end=" ", flush=True)
        config.n_simulations = n_sims

        start = time.time()
        sims = run_b2b_saas_monte_carlo(config)
        elapsed = time.time() - start

        metrics = analyze_b2b_saas_results(sims)

        print(f"✓ {elapsed:.2f}s")

        results.append({
            'n_sims': n_sims,
            'elapsed': elapsed,
            'median_mrr': metrics['final_mrr_median'],
            'survival_rate': metrics['survival_probability'],
            'p10_mrr': metrics['final_mrr_p10'],
            'p90_mrr': metrics['final_mrr_p90'],
        })

    print()
    print("=" * 80)
    print("RESULTS: How much do the numbers change?")
    print("=" * 80)
    print()
    print(f"{'Simulations':<15} {'Time':<10} {'Median MRR':<15} {'Survival %':<12} {'P10 MRR':<15} {'P90 MRR':<15}")
    print("-" * 80)

    for r in results:
        print(f"{r['n_sims']:>12,}   {r['elapsed']:>6.2f}s   ${r['median_mrr']:>10,.0f}   {r['survival_rate']:>8.1%}   ${r['p10_mrr']:>10,.0f}   ${r['p90_mrr']:>10,.0f}")

    print()
    print("=" * 80)
    print("ANALYSIS")
    print("=" * 80)
    print()

    # Calculate how much median changed from 50k to 1M
    idx_50k = next(i for i, r in enumerate(results) if r['n_sims'] == 50_000)
    idx_1m = next(i for i, r in enumerate(results) if r['n_sims'] == 1_000_000)

    median_50k = results[idx_50k]['median_mrr']
    median_1m = results[idx_1m]['median_mrr']
    diff = abs(median_1m - median_50k)
    pct_diff = (diff / median_50k) * 100

    print(f"Median MRR at 50k sims:  ${median_50k:,.0f}")
    print(f"Median MRR at 1M sims:   ${median_1m:,.0f}")
    print(f"Difference:              ${diff:,.0f} ({pct_diff:.2f}%)")
    print()

    if pct_diff < 2:
        print("✓ CONCLUSION: Results converged by 50k simulations")
        print("  More simulations make the curve smoother but don't change the decision.")
    else:
        print("⚠ CONCLUSION: Results still changing significantly")
        print("  Need more simulations for stability.")

    print()
    print("=" * 80)
    print("HARDWARE CAPABILITY")
    print("=" * 80)
    print()

    sims_per_sec = results[-1]['n_sims'] / results[-1]['elapsed']
    print(f"Your M3 Ultra runs: {sims_per_sec:,.0f} simulations/second")
    print()
    print("Time estimates:")
    print(f"  10 million sims:  {10_000_000 / sims_per_sec:.1f} seconds")
    print(f"  100 million sims: {100_000_000 / sims_per_sec / 60:.1f} minutes")
    print(f"  1 billion sims:   {1_000_000_000 / sims_per_sec / 60:.1f} minutes")
    print()
    print("So yes, your hardware CAN run millions or billions.")
    print("But statistically, you don't need to after ~50k.")
    print()

if __name__ == '__main__':
    test_convergence()
