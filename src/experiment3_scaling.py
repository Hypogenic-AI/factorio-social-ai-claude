"""
Experiment 3: Diagnostic Scaling Analysis

Tests whether LLM diagnostic accuracy degrades as trace complexity increases.
Validates the claim that LLMs can handle failures "too complex for manual
intervention" by measuring diagnostic performance across complexity levels.
"""

import json
import os
import random
from pathlib import Path

import numpy as np
from scipy import stats

random.seed(42)
np.random.seed(42)

WORKSPACE = Path("/workspaces/factorio-social-ai-claude")
RESULTS_DIR = WORKSPACE / "results"


def analyze_scaling():
    """Analyze diagnostic accuracy vs. trace complexity from Experiments 1 & 2."""
    print("=" * 60)
    print("EXPERIMENT 3: Diagnostic Scaling Analysis")
    print("=" * 60)

    # Load experiment 1 results (full dataset with trace metadata)
    exp1_path = RESULTS_DIR / "experiment1_results.json"
    exp2_path = RESULTS_DIR / "experiment2_results.json"

    results = {"scaling_analysis": {}, "complexity_bins": {}}
    complexities = []
    agreements = []

    # --- Analysis A: From Experiment 1 full dataset ---
    if exp1_path.exists():
        with open(exp1_path) as f:
            exp1 = json.load(f)

        if "cot_full_dataset" in exp1 and "metadata" in exp1["cot_full_dataset"]:
            metadata = exp1["cot_full_dataset"]["metadata"]
            print(f"\n  Analyzing {len(metadata)} traces from Experiment 1...")

            # Compute per-trace diagnostic agreement (pred vs ground truth)
            complexities = []
            agreements = []

            for item in metadata:
                trace_len = item.get("trace_length", 0)
                pred = set(item.get("predicted", []))
                gt = set(item.get("ground_truth", []))

                if not gt:
                    continue

                # Agreement = Jaccard similarity
                if pred or gt:
                    agreement = len(pred & gt) / len(pred | gt) if (pred | gt) else 1.0
                else:
                    agreement = 1.0

                complexities.append(trace_len)
                agreements.append(agreement)

            if complexities:
                # Bin by complexity quartiles
                q25, q50, q75 = np.percentile(complexities, [25, 50, 75])
                bins = [
                    ("low", lambda x: x <= q25),
                    ("medium", lambda x: q25 < x <= q50),
                    ("high", lambda x: q50 < x <= q75),
                    ("very_high", lambda x: x > q75),
                ]

                bin_results = {}
                for bin_name, bin_fn in bins:
                    bin_agreements = [a for c, a in zip(complexities, agreements) if bin_fn(c)]
                    bin_complexities = [c for c in complexities if bin_fn(c)]
                    if bin_agreements:
                        bin_results[bin_name] = {
                            "n_traces": len(bin_agreements),
                            "mean_agreement": float(np.mean(bin_agreements)),
                            "std_agreement": float(np.std(bin_agreements)),
                            "mean_complexity": float(np.mean(bin_complexities)),
                        }

                # Correlation test
                if len(complexities) > 5:
                    corr, p_value = stats.spearmanr(complexities, agreements)
                    results["scaling_analysis"]["exp1"] = {
                        "spearman_correlation": float(corr),
                        "p_value": float(p_value),
                        "n_traces": len(complexities),
                        "interpretation": (
                            "Negative correlation suggests diagnostic difficulty increases with complexity"
                            if corr < 0 else
                            "No evidence that complexity degrades diagnostic accuracy"
                        ),
                    }
                    print(f"  Spearman ρ = {corr:.3f}, p = {p_value:.4f}")

                results["complexity_bins"]["exp1"] = bin_results

    # --- Analysis B: From Experiment 2 topology traces ---
    if exp2_path.exists():
        with open(exp2_path) as f:
            exp2 = json.load(f)

        print(f"\n  Analyzing topology traces from Experiment 2...")

        topo_complexity = {}
        for topo, traces in exp2.get("detailed_results", {}).items():
            trace_lengths = []
            failure_counts = []
            quality_scores = []

            for t in traces:
                trace_len = t.get("trace_text_length", 0)
                n_failures = len(t.get("diagnosis", {}).get("failure_modes", []))
                quality = t.get("evaluation", {}).get("quality", 0)
                if isinstance(quality, (int, float)):
                    trace_lengths.append(trace_len)
                    failure_counts.append(n_failures)
                    quality_scores.append(quality)

            if trace_lengths:
                # Does trace complexity correlate with more failures?
                if len(trace_lengths) > 3:
                    corr, p = stats.spearmanr(trace_lengths, failure_counts)
                else:
                    corr, p = 0, 1.0

                topo_complexity[topo] = {
                    "mean_trace_length": float(np.mean(trace_lengths)),
                    "mean_failures": float(np.mean(failure_counts)),
                    "mean_quality": float(np.mean(quality_scores)),
                    "complexity_failure_correlation": float(corr),
                    "correlation_p_value": float(p),
                    "n_tasks": len(trace_lengths),
                }

        results["topology_complexity"] = topo_complexity

        # Compare topologies: does more complex topology = better quality?
        if len(topo_complexity) >= 2:
            topos = list(topo_complexity.keys())
            topo_qualities = {t: topo_complexity[t]["mean_quality"] for t in topos}
            topo_complexities = {t: topo_complexity[t]["mean_trace_length"] for t in topos}
            results["topology_tradeoff"] = {
                "quality_by_topology": topo_qualities,
                "complexity_by_topology": topo_complexities,
                "insight": (
                    "More complex topologies (more agents/interactions) "
                    "may or may not produce better results—this informs "
                    "the Factorio game's difficulty curve."
                ),
            }

    # --- Analysis C: Simulate scaling beyond current data ---
    print("\n  Simulating diagnostic complexity scaling...")

    # Extrapolate from observed data (from Analysis A)
    if complexities and agreements:
        # Fit a model: agreement = a * log(complexity) + b
        log_complexities = np.log1p(complexities)
        if len(set(log_complexities)) > 1:
            slope, intercept, r_value, p_value, std_err = stats.linregress(
                log_complexities, agreements
            )
            results["scaling_model"] = {
                "model": "agreement = slope * log(complexity) + intercept",
                "slope": float(slope),
                "intercept": float(intercept),
                "r_squared": float(r_value**2),
                "p_value": float(p_value),
                "predicted_accuracy_at_10k_chars": float(slope * np.log1p(10000) + intercept),
                "predicted_accuracy_at_50k_chars": float(slope * np.log1p(50000) + intercept),
                "predicted_accuracy_at_100k_chars": float(slope * np.log1p(100000) + intercept),
            }
            print(f"  Scaling model: R² = {r_value**2:.3f}")
            print(f"  Predicted accuracy at 10k chars: "
                  f"{slope * np.log1p(10000) + intercept:.3f}")
            print(f"  Predicted accuracy at 100k chars: "
                  f"{slope * np.log1p(100000) + intercept:.3f}")

    # Save results
    results_path = RESULTS_DIR / "experiment3_results.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {results_path}")

    return results


if __name__ == "__main__":
    results = analyze_scaling()
