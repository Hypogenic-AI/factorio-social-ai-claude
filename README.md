# Factorio for Social Ecosystem

Research investigating the feasibility of a game that combines Factorio-style factory building, Lemmings-like autonomous agents, and social operator roles—where players configure LLM persona pipelines, watch them work/fail, and use LLM diagnostics to optimize at scale.

## Key Findings

- **LLMs can diagnose failure categories in multi-agent traces with 79% accuracy** (chain-of-thought prompting on GPT-4.1), validating the core diagnostic gameplay loop
- **Pipeline topology creates real strategic tradeoffs**: Chain (3 agents) produces 5 failures, Hub (4 agents) produces 13, Debate (5 agents) produces 20—while all achieve equivalent output quality. Players must optimize for process efficiency vs. robustness
- **Diagnostic accuracy does not degrade with trace complexity** (Spearman rho=0.073, p=0.63), supporting the claim that LLM diagnostics can handle scale beyond human inspection
- **Step repetition (MAST code 2.2) is the dominant coordination failure** in complex topologies, providing a clear optimization target for players
- **The game concept is technically feasible**, with the MAST failure taxonomy providing a ready-made diagnostic overlay

## How to Reproduce

```bash
# Setup
uv venv && source .venv/bin/activate
uv add openai numpy scipy matplotlib seaborn scikit-learn

# Set API key
export OPENAI_API_KEY="your-key"

# Run experiments (in order)
python src/experiment1_diagnosis.py   # ~15 min, ~120 API calls
python src/experiment2_topologies.py  # ~20 min, ~150 API calls
python src/experiment3_scaling.py     # ~1 min, no API calls (uses Exp 1-2 results)
python src/visualize.py              # ~10 sec, generates plots
```

## File Structure

```
├── REPORT.md                    # Full research report with results
├── README.md                    # This file
├── planning.md                  # Research plan and methodology
├── src/
│   ├── experiment1_diagnosis.py # Exp 1: LLM failure diagnosis accuracy
│   ├── experiment2_topologies.py# Exp 2: Pipeline topology comparison
│   ├── experiment3_scaling.py   # Exp 3: Diagnostic scaling analysis
│   └── visualize.py             # Plot generation
├── results/
│   ├── experiment1_results.json # Raw results from Exp 1
│   ├── experiment2_results.json # Raw results from Exp 2
│   ├── experiment3_results.json # Raw results from Exp 3
│   └── plots/                   # All visualizations
├── datasets/
│   └── mast_data/               # MAST failure taxonomy dataset
├── papers/                      # 18 downloaded research papers
├── code/                        # 6 cloned reference repositories
└── literature_review.md         # Comprehensive literature review
```

See [REPORT.md](REPORT.md) for full details.
