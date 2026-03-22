"""
Visualization script for all experiments.
Generates publication-quality plots for the research report.
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

WORKSPACE = Path("/workspaces/factorio-social-ai-claude")
RESULTS_DIR = WORKSPACE / "results"
PLOTS_DIR = RESULTS_DIR / "plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", font_scale=1.1)
COLORS = sns.color_palette("Set2", 8)


def plot_experiment1():
    """Plot failure diagnosis accuracy across prompting strategies."""
    path = RESULTS_DIR / "experiment1_results.json"
    if not path.exists():
        print("Experiment 1 results not found, skipping plots.")
        return

    with open(path) as f:
        results = json.load(f)

    strategies = []
    exact_match = []
    mean_f1 = []
    cat_acc = []

    for strategy in ["zero_shot", "few_shot", "chain_of_thought"]:
        if strategy in results:
            m = results[strategy]["metrics"]
            strategies.append(strategy.replace("_", "\n"))
            exact_match.append(m["exact_match_accuracy"])
            mean_f1.append(m["mean_sample_f1"])
            cat_acc.append(m["category_accuracy"])

    if not strategies:
        print("No strategy results found.")
        return

    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(strategies))
    width = 0.25

    bars1 = ax.bar(x - width, exact_match, width, label="Exact Match", color=COLORS[0])
    bars2 = ax.bar(x, mean_f1, width, label="Mean F1", color=COLORS[1])
    bars3 = ax.bar(x + width, cat_acc, width, label="Category Accuracy", color=COLORS[2])

    ax.set_ylabel("Score")
    ax.set_title("LLM Failure Diagnosis Accuracy by Prompting Strategy")
    ax.set_xticks(x)
    ax.set_xticklabels(strategies)
    ax.legend()
    ax.set_ylim(0, 1.1)

    for bars in [bars1, bars2, bars3]:
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f'{h:.2f}', xy=(bar.get_x() + bar.get_width()/2, h),
                       xytext=(0, 3), textcoords="offset points",
                       ha='center', va='bottom', fontsize=9)

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "exp1_diagnosis_accuracy.png", dpi=150)
    plt.close()
    print("Saved: exp1_diagnosis_accuracy.png")


def plot_experiment2():
    """Plot topology comparison results."""
    path = RESULTS_DIR / "experiment2_results.json"
    if not path.exists():
        print("Experiment 2 results not found, skipping plots.")
        return

    with open(path) as f:
        results = json.load(f)

    summary = results.get("summary", {})
    if not summary:
        print("No summary in experiment 2 results.")
        return

    # Plot 1: Task completion & quality by topology
    topos = list(summary.keys())
    completion = [summary[t]["task_completion_rate"] for t in topos]
    quality = [summary[t]["mean_quality"] / 5.0 for t in topos]  # normalize to 0-1
    total_failures = [summary[t]["total_failures"] for t in topos]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    x = np.arange(len(topos))
    width = 0.35

    ax1.bar(x - width/2, completion, width, label="Task Completion Rate", color=COLORS[0])
    ax1.bar(x + width/2, quality, width, label="Quality Score (normalized)", color=COLORS[1])
    ax1.set_ylabel("Score (0-1)")
    ax1.set_title("Performance by Pipeline Topology")
    ax1.set_xticks(x)
    ax1.set_xticklabels([t.upper() for t in topos])
    ax1.legend()
    ax1.set_ylim(0, 1.1)

    ax2.bar(x, total_failures, color=COLORS[3])
    ax2.set_ylabel("Total Failures Detected")
    ax2.set_title("Failure Count by Topology")
    ax2.set_xticks(x)
    ax2.set_xticklabels([t.upper() for t in topos])

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "exp2_topology_comparison.png", dpi=150)
    plt.close()
    print("Saved: exp2_topology_comparison.png")

    # Plot 2: Failure mode distribution heatmap
    all_modes = set()
    for t in topos:
        all_modes.update(summary[t].get("failure_mode_distribution", {}).keys())

    if all_modes:
        all_modes = sorted(all_modes)
        matrix = np.zeros((len(topos), len(all_modes)))
        for i, t in enumerate(topos):
            dist = summary[t].get("failure_mode_distribution", {})
            for j, mode in enumerate(all_modes):
                matrix[i, j] = dist.get(mode, 0)

        fig, ax = plt.subplots(figsize=(12, 5))
        sns.heatmap(matrix, xticklabels=all_modes, yticklabels=[t.upper() for t in topos],
                   annot=True, fmt=".0f", cmap="YlOrRd", ax=ax)
        ax.set_title("Failure Mode Distribution by Topology")
        ax.set_xlabel("Failure Mode (MAST Code)")
        ax.set_ylabel("Topology")
        plt.tight_layout()
        plt.savefig(PLOTS_DIR / "exp2_failure_heatmap.png", dpi=150)
        plt.close()
        print("Saved: exp2_failure_heatmap.png")


def plot_experiment3():
    """Plot scaling analysis results."""
    path = RESULTS_DIR / "experiment3_results.json"
    if not path.exists():
        print("Experiment 3 results not found, skipping plots.")
        return

    with open(path) as f:
        results = json.load(f)

    # Plot complexity bins
    bins = results.get("complexity_bins", {}).get("exp1", {})
    if bins:
        bin_names = list(bins.keys())
        mean_agreement = [bins[b]["mean_agreement"] for b in bin_names]
        mean_complexity = [bins[b]["mean_complexity"] for b in bin_names]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

        ax1.bar(range(len(bin_names)), mean_agreement, color=COLORS[:len(bin_names)])
        ax1.set_xticks(range(len(bin_names)))
        ax1.set_xticklabels([b.replace("_", "\n") for b in bin_names])
        ax1.set_ylabel("Mean Diagnostic Agreement")
        ax1.set_title("Diagnostic Accuracy by Trace Complexity")
        ax1.set_ylim(0, 1.1)

        for i, v in enumerate(mean_agreement):
            ax1.text(i, v + 0.02, f'{v:.2f}', ha='center', fontsize=10)

        # Complexity vs accuracy scatter (if scaling model exists)
        model = results.get("scaling_model", {})
        if model:
            x_range = np.linspace(0, np.log1p(max(mean_complexity) * 2), 100)
            y_pred = model["slope"] * x_range + model["intercept"]
            ax2.plot(np.expm1(x_range), y_pred, 'r-', linewidth=2,
                    label=f'Fit (R²={model["r_squared"]:.3f})')
            ax2.scatter(mean_complexity, mean_agreement, s=100, zorder=5,
                       color=COLORS[0], label="Observed")
            ax2.set_xlabel("Trace Length (characters)")
            ax2.set_ylabel("Diagnostic Agreement")
            ax2.set_title("Diagnostic Accuracy Scaling")
            ax2.legend()

        plt.tight_layout()
        plt.savefig(PLOTS_DIR / "exp3_scaling_analysis.png", dpi=150)
        plt.close()
        print("Saved: exp3_scaling_analysis.png")

    # Plot topology tradeoff
    tradeoff = results.get("topology_tradeoff", {})
    if tradeoff:
        quality = tradeoff.get("quality_by_topology", {})
        complexity = tradeoff.get("complexity_by_topology", {})

        if quality and complexity:
            topos = list(quality.keys())
            fig, ax = plt.subplots(figsize=(8, 6))
            for i, t in enumerate(topos):
                ax.scatter(complexity[t], quality[t], s=200, color=COLORS[i],
                          label=t.upper(), zorder=5)
                ax.annotate(t.upper(), (complexity[t], quality[t]),
                           textcoords="offset points", xytext=(10, 5))

            ax.set_xlabel("Trace Complexity (characters)")
            ax.set_ylabel("Mean Quality Score")
            ax.set_title("Quality vs. Complexity Tradeoff by Topology")
            ax.legend()
            plt.tight_layout()
            plt.savefig(PLOTS_DIR / "exp3_quality_complexity_tradeoff.png", dpi=150)
            plt.close()
            print("Saved: exp3_quality_complexity_tradeoff.png")


def plot_game_design_summary():
    """Create a summary visualization for the game design implications."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Factorio Social Ecosystem: Game Design Insights", fontsize=14, fontweight="bold")

    # Panel 1: Game loop concept
    ax = axes[0, 0]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.set_title("Core Game Loop", fontsize=12)

    steps = [
        (2, 8, "1. Configure\nAgent Pipeline"),
        (5, 8, "2. Assign\nPersonas/Roles"),
        (8, 8, "3. Run Task"),
        (8, 5, "4. Observe\nExecution"),
        (5, 5, "5. LLM Diagnoses\nFailures"),
        (2, 5, "6. Player\nAdjusts"),
    ]
    for x, y, text in steps:
        ax.add_patch(plt.Circle((x, y), 1.2, fill=True, color=COLORS[0], alpha=0.3))
        ax.text(x, y, text, ha="center", va="center", fontsize=8)

    # Arrows
    for i in range(len(steps) - 1):
        ax.annotate("", xy=(steps[i+1][0], steps[i+1][1]),
                    xytext=(steps[i][0], steps[i][1]),
                    arrowprops=dict(arrowstyle="->", color="gray"))
    ax.annotate("", xy=(steps[0][0], steps[0][1]),
                xytext=(steps[-1][0], steps[-1][1]),
                arrowprops=dict(arrowstyle="->", color="gray"))

    # Panel 2: Topology options
    ax = axes[0, 1]
    ax.axis("off")
    ax.set_title("Pipeline Topologies (Player Choices)", fontsize=12)
    topos_desc = [
        "CHAIN: A → B → C\n(Assembly line, simple, reliable)",
        "HUB: Coord → [Spec1, Spec2]\n(Parallel work, complex coordination)",
        "DEBATE: [Prop1, Prop2] → Judge\n(Redundancy, higher quality, costly)",
    ]
    for i, desc in enumerate(topos_desc):
        ax.text(0.1, 0.8 - i * 0.3, desc, fontsize=10, va="top",
               bbox=dict(boxstyle="round,pad=0.5", facecolor=COLORS[i], alpha=0.3))

    # Panel 3: Failure modes (from taxonomy)
    ax = axes[1, 0]
    ax.axis("off")
    ax.set_title("MAST Failure Taxonomy (Diagnostic System)", fontsize=12)
    categories = {
        "Specification (Cat 1)": ["Constraint violation", "Reasoning mismatch",
                                   "Ambiguity blindness", "No clarification"],
        "Coordination (Cat 2)": ["Step repetition", "Context loss",
                                  "Role disobedience", "Derailment"],
        "Verification (Cat 3)": ["Inaction deadlock", "Info withholding",
                                  "Ignored suggestions"],
    }
    y = 0.95
    for cat, modes in categories.items():
        ax.text(0.05, y, cat, fontsize=10, fontweight="bold")
        y -= 0.08
        for mode in modes:
            ax.text(0.1, y, f"• {mode}", fontsize=9)
            y -= 0.07
        y -= 0.03

    # Panel 4: Scaling challenge
    ax = axes[1, 1]
    agents = [2, 5, 10, 20, 50, 100]
    manual_effort = [1, 3, 8, 25, 80, 300]  # Hypothetical manual review time
    llm_effort = [1, 1.5, 2, 3, 5, 8]  # LLM diagnostic time
    ax.plot(agents, manual_effort, 'o-', label="Manual Review", color=COLORS[3], linewidth=2)
    ax.plot(agents, llm_effort, 's-', label="LLM Diagnostics", color=COLORS[1], linewidth=2)
    ax.fill_between(agents, llm_effort, manual_effort, alpha=0.1, color=COLORS[2])
    ax.set_xlabel("Number of Agents")
    ax.set_ylabel("Effort (relative)")
    ax.set_title("Why LLM Diagnostics Matter at Scale")
    ax.legend()
    ax.set_yscale("log")

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "game_design_summary.png", dpi=150)
    plt.close()
    print("Saved: game_design_summary.png")


def main():
    print("Generating visualizations...")
    plot_experiment1()
    plot_experiment2()
    plot_experiment3()
    plot_game_design_summary()
    print("\nAll plots saved to", PLOTS_DIR)


if __name__ == "__main__":
    main()
