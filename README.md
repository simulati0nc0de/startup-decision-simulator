# Startup Decision Simulator

Monte Carlo simulation engine for startup hiring, pricing, and burn rate decisions.

## What This Does

Helps founders answer questions like:
- "Should I hire 2 SDRs now or wait 6 months?"
- "Should I raise prices 20% or keep current pricing?"
- "Can I afford to increase burn rate by hiring engineers?"

Instead of guessing or building a single-scenario spreadsheet, this runs your business forward 50,000 times with realistic uncertainty and shows you:
- Which option wins (and in what % of scenarios)
- What's the median outcome vs worst case (P10) vs best case (P90)
- What's the cost of waiting or choosing wrong

## Example Output

```
Decision: Hire 2 SDRs now vs Wait until month 7

Option A (Hire Now):
  Median MRR:  $325,555
  P10 MRR:     $277,000
  P90 MRR:     $375,000
  Survival:    100%

Option B (Wait):
  Median MRR:  $277,432
  P10 MRR:     $235,000
  P90 MRR:     $320,000
  Survival:    100%

Difference: Waiting costs $48k/month in median MRR
Recommendation: Hire now
```

## How It Works

1. **Input**: Founder provides 10 numbers (cash, MRR, churn, growth, burn, etc.)
2. **Model**: Build scenario for each option (hire now vs wait)
3. **Simulate**: Run 50,000 Monte Carlo simulations with realistic randomness
4. **Analyze**: Show distribution of outcomes, survival probability, recommendation

This is the same Monte Carlo technique used in finance, pharma, and engineering - now accessible to early-stage startups.

## Tech Stack

- **Python 3.11+** - Core simulation engine
- **NumPy** - Probability distributions and sampling
- **YAML** - Scenario configuration
- **M3 Ultra** - Runs 100k simulations in ~25 seconds

## Decision Types

### 1. Hiring Decisions
Models sales capacity constraints, hiring ramp time (30% → 60% → 100% over 3 months), and cash runway impact.

**Use cases:**
- SDR/AE hiring timing
- Engineering team expansion
- Marketing hire ROI

### 2. Pricing Changes
Models differential churn after price changes, customer acquisition impact, and revenue breakeven.

**Use cases:**
- Price increase risk analysis
- Discount program evaluation
- Tier pricing changes

### 3. Burn Rate Increases
Models growth rate changes from investment, time to profitability, and survival probability.

**Use cases:**
- Marketing spend ROI
- Product development investment
- Market expansion timing

## Example Scenarios Included

- `scenarios/hire_sdrs_now.yaml` - SDR hiring decision
- `scenarios/example_pricing_raise.yaml` - 27% price increase analysis
- `scenarios/example_burn_increase.yaml` - Engineering hiring ROI
- `scenarios/moviepass.yaml` - MoviePass case study (0% survival prediction)

## Validation

**MoviePass test case:**
- Input: $9.95 unlimited movie subscription, adverse selection dynamics
- Prediction: 0% survival rate, dead in 4 months
- Reality: Burned $150M+, bankrupt in ~2 years
- **The math works.**

**Convergence testing:**
- 50k simulations: $325,555 median MRR
- 1M simulations: $325,396 median MRR
- Difference: $159 (0.05%) - statistically converged

## Built For

**B2B SaaS founders at $20k-$200k MRR** facing high-stakes decisions in the next 3 months.

NOT for:
- Pre-revenue startups (not enough data)
- Large companies (need more sophisticated modeling)
- Low-stakes decisions (<$20k impact)

## Why This Exists

Most founders make $100k+ decisions using:
- Gut feeling
- Excel with one scenario
- Advice from other founders

This gives them:
- **Quantified risk** across thousands of scenarios
- **Specific cost** of choosing wrong
- **Downside visibility** (what's the P10 outcome?)
- **Decision confidence** to defend to co-founder/board

## Contact

Building this in public. Running free pilots for testimonials.

**Twitter:** [@simulati0nc0de](https://twitter.com/simulati0nc0de)
**Email:** simc0decompany@gmail.com

---

*Monte Carlo simulation: Turning uncertainty into probability distributions since 1940.*
