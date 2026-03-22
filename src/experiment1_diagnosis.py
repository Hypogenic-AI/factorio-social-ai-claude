"""
Experiment 1: LLM Failure Diagnosis on MAST Traces

Tests whether GPT-4.1 can accurately classify failure modes in multi-agent
system traces using the MAST taxonomy (14 failure modes, 3 categories).
Compares zero-shot, few-shot, and chain-of-thought prompting strategies.
"""

import json
import os
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
from openai import OpenAI

# Reproducibility
random.seed(42)
np.random.seed(42)

WORKSPACE = Path("/workspaces/factorio-social-ai-claude")
RESULTS_DIR = WORKSPACE / "results"
RESULTS_DIR.mkdir(exist_ok=True)

client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])

# Load MAST taxonomy
with open(WORKSPACE / "datasets/mast_data/mast_taxonomy.json") as f:
    TAXONOMY = json.load(f)

FAILURE_MODES = TAXONOMY["failure_modes"]
TAXONOMY_TEXT = "\n".join(
    f"  {k}: {v['name']} — {v['description']}"
    for k, v in FAILURE_MODES.items()
)


def load_human_labeled_data() -> list[dict]:
    """Load the 19 human-labeled MAST traces (JSONL format)."""
    with open(WORKSPACE / "datasets/mast_data/MAD_human_labelled_dataset.json") as f:
        lines = f.readlines()
    return [json.loads(line) for line in lines if line.strip()]


def load_full_dataset(sample_size: int = 100) -> list[dict]:
    """Load a sample from the full MAST dataset (1242 traces, JSONL format)."""
    with open(WORKSPACE / "datasets/mast_data/MAD_full_dataset.json") as f:
        lines = f.readlines()
    data = [json.loads(line) for line in lines if line.strip()]
    if len(data) > sample_size:
        random.shuffle(data)
        data = data[:sample_size]
    return data


def truncate_trace(trace_text: str, max_tokens: int = 6000) -> str:
    """Truncate trace to fit in context window. Rough: 1 token ≈ 4 chars."""
    max_chars = max_tokens * 4
    if len(trace_text) > max_chars:
        # Keep start and end (most diagnostic info is at boundaries)
        half = max_chars // 2
        return trace_text[:half] + "\n\n[... TRACE TRUNCATED ...]\n\n" + trace_text[-half:]
    return trace_text


def extract_labels(item: dict) -> list[str]:
    """Extract failure mode labels from a MAST data item.

    Human-labeled data: 'annotations' list with annotator votes (majority = label present)
    Full dataset: 'mast_annotation' string/dict with binary codes
    """
    import re as _re

    # Human-labeled format: annotations list with annotator votes
    if "annotations" in item:
        labels = []
        for ann in item["annotations"]:
            fm_text = ann.get("failure mode", "")
            # Extract code like "1.1" from "1.1 Poor task constraint compliance"
            code_match = _re.match(r'(\d+\.\d+)', fm_text)
            if not code_match:
                continue
            code = code_match.group(1)
            # Majority vote: 2+ of 3 annotators agree
            votes = sum(1 for k in ["annotator_1", "annotator_2", "annotator_3"]
                       if ann.get(k, False))
            if votes >= 2:
                labels.append(code)
        return labels

    # Full dataset format: mast_annotation dict/string
    if "mast_annotation" in item:
        ann = item["mast_annotation"]
        if isinstance(ann, str):
            try:
                ann = eval(ann)  # It's stored as a Python dict string
            except Exception:
                return []
        if isinstance(ann, dict):
            return [k for k, v in ann.items() if v == 1]

    return []


def extract_trace_text(item: dict) -> str:
    """Extract the execution trace text from a MAST data item."""
    if "trace" in item:
        t = item["trace"]
        if isinstance(t, str):
            return t
        elif isinstance(t, dict):
            return t.get("trajectory", t.get("trace", str(t)))
    return str(item)


def build_zero_shot_prompt(trace: str) -> list[dict]:
    """Zero-shot failure diagnosis prompt."""
    return [
        {"role": "system", "content": (
            "You are an expert diagnostician for multi-agent LLM systems. "
            "Given an execution trace from a multi-agent system, identify which "
            "failure modes are present.\n\n"
            f"FAILURE MODE TAXONOMY:\n{TAXONOMY_TEXT}\n\n"
            "Respond with a JSON object: {\"failure_modes\": [\"X.Y\", ...], \"reasoning\": \"...\"}\n"
            "Only include failure modes that are clearly evidenced in the trace. "
            "If no failures are evident, return an empty list."
        )},
        {"role": "user", "content": f"Analyze this multi-agent execution trace:\n\n{trace}"}
    ]


def build_few_shot_prompt(trace: str, examples: list[dict]) -> list[dict]:
    """Few-shot failure diagnosis prompt with examples."""
    example_text = ""
    for i, ex in enumerate(examples[:3], 1):
        ex_trace = truncate_trace(extract_trace_text(ex), max_tokens=1000)
        ex_labels = extract_labels(ex)
        example_text += (
            f"\n--- Example {i} ---\n"
            f"Trace excerpt: {ex_trace[:2000]}\n"
            f"Failure modes: {json.dumps(ex_labels)}\n"
        )

    return [
        {"role": "system", "content": (
            "You are an expert diagnostician for multi-agent LLM systems. "
            "Given an execution trace, identify failure modes present.\n\n"
            f"FAILURE MODE TAXONOMY:\n{TAXONOMY_TEXT}\n\n"
            f"EXAMPLES:{example_text}\n\n"
            "Respond with a JSON object: {\"failure_modes\": [\"X.Y\", ...], \"reasoning\": \"...\"}"
        )},
        {"role": "user", "content": f"Analyze this trace:\n\n{trace}"}
    ]


def build_cot_prompt(trace: str) -> list[dict]:
    """Chain-of-thought failure diagnosis prompt."""
    return [
        {"role": "system", "content": (
            "You are an expert diagnostician for multi-agent LLM systems. "
            "Given an execution trace, systematically analyze it for failure modes.\n\n"
            f"FAILURE MODE TAXONOMY:\n{TAXONOMY_TEXT}\n\n"
            "Think step by step:\n"
            "1. What was the task the agents were trying to accomplish?\n"
            "2. How did the agents interact? What were the communication patterns?\n"
            "3. Where did things go wrong? What specific behaviors indicate failure?\n"
            "4. Which failure modes from the taxonomy match these behaviors?\n\n"
            "After your analysis, conclude with a JSON object on the last line:\n"
            "{\"failure_modes\": [\"X.Y\", ...], \"reasoning\": \"one sentence summary\"}"
        )},
        {"role": "user", "content": f"Analyze this multi-agent execution trace step by step:\n\n{trace}"}
    ]


def call_llm(messages: list[dict], model: str = "gpt-4.1", max_retries: int = 3) -> str:
    """Call the LLM with retry logic."""
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=0.0,
                max_tokens=1000,
            )
            return response.choices[0].message.content
        except Exception as e:
            if attempt < max_retries - 1:
                wait_time = 2 ** attempt
                print(f"  API error (attempt {attempt+1}): {e}. Retrying in {wait_time}s...")
                time.sleep(wait_time)
            else:
                print(f"  API failed after {max_retries} attempts: {e}")
                return '{"failure_modes": [], "reasoning": "API error"}'


def parse_response(response: str) -> list[str]:
    """Extract failure mode codes from LLM response."""
    # Try to find JSON in the response
    import re
    # Look for JSON object
    json_match = re.search(r'\{[^{}]*"failure_modes"\s*:\s*\[([^\]]*)\][^{}]*\}', response, re.DOTALL)
    if json_match:
        try:
            full_match = json_match.group(0)
            parsed = json.loads(full_match)
            return parsed.get("failure_modes", [])
        except json.JSONDecodeError:
            pass

    # Fallback: extract codes like "1.1", "2.3" etc.
    codes = re.findall(r'\b([123]\.[1-6])\b', response)
    return list(set(codes))


def compute_metrics(predictions: list[set], ground_truth: list[set], all_labels: list[str]) -> dict:
    """Compute classification metrics for multi-label prediction."""
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

    # Convert to binary matrix
    n = len(predictions)
    m = len(all_labels)
    label_to_idx = {l: i for i, l in enumerate(all_labels)}

    y_true = np.zeros((n, m))
    y_pred = np.zeros((n, m))

    for i in range(n):
        for label in ground_truth[i]:
            if label in label_to_idx:
                y_true[i, label_to_idx[label]] = 1
        for label in predictions[i]:
            if label in label_to_idx:
                y_pred[i, label_to_idx[label]] = 1

    # Subset accuracy (exact match)
    exact_match = np.mean([gt == pred for gt, pred in zip(ground_truth, predictions)])

    # Per-sample metrics
    sample_f1s = []
    for i in range(n):
        tp = len(predictions[i] & ground_truth[i])
        fp = len(predictions[i] - ground_truth[i])
        fn = len(ground_truth[i] - predictions[i])
        if tp + fp + fn == 0:
            sample_f1s.append(1.0)
        else:
            p = tp / (tp + fp) if (tp + fp) > 0 else 0
            r = tp / (tp + fn) if (tp + fn) > 0 else 0
            f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0
            sample_f1s.append(f1)

    # Category-level accuracy (did we get the right category?)
    cat_correct = 0
    for pred, gt in zip(predictions, ground_truth):
        pred_cats = {c.split(".")[0] for c in pred if "." in c}
        gt_cats = {c.split(".")[0] for c in gt if "." in c}
        if pred_cats & gt_cats:  # At least one category overlap
            cat_correct += 1
    category_accuracy = cat_correct / n if n > 0 else 0

    return {
        "exact_match_accuracy": exact_match,
        "mean_sample_f1": np.mean(sample_f1s),
        "category_accuracy": category_accuracy,
        "n_samples": n,
    }


def run_experiment1():
    """Run the full failure diagnosis experiment."""
    print("=" * 60)
    print("EXPERIMENT 1: LLM Failure Diagnosis on MAST Traces")
    print("=" * 60)

    # Load data
    print("\nLoading MAST human-labeled dataset...")
    human_data = load_human_labeled_data()
    print(f"  Loaded {len(human_data)} human-labeled traces")

    # Inspect structure
    print("\n  Sample keys:", list(human_data[0].keys()) if human_data else "empty")

    # Extract labels from human-labeled data
    all_ground_truth = []
    valid_items = []
    for item in human_data:
        labels = extract_labels(item)
        if labels:
            all_ground_truth.append(set(labels))
            valid_items.append(item)
        else:
            # Check all possible fields for labels
            print(f"  No labels found in item. Keys: {list(item.keys())}")
            # Try to use the item anyway with empty labels
            all_ground_truth.append(set())
            valid_items.append(item)

    print(f"  Items with labels: {sum(1 for gt in all_ground_truth if gt)}/{len(all_ground_truth)}")

    if not valid_items:
        print("ERROR: No valid items found. Checking data structure...")
        print(json.dumps(human_data[0] if human_data else {}, indent=2)[:2000])
        return {}

    all_labels = sorted(FAILURE_MODES.keys())

    # Run three prompting strategies
    results = {}
    strategies = {
        "zero_shot": lambda trace, _: build_zero_shot_prompt(trace),
        "few_shot": lambda trace, examples: build_few_shot_prompt(trace, examples),
        "chain_of_thought": lambda trace, _: build_cot_prompt(trace),
    }

    for strategy_name, prompt_fn in strategies.items():
        print(f"\n--- Strategy: {strategy_name} ---")
        predictions = []

        for i, item in enumerate(valid_items):
            trace = truncate_trace(extract_trace_text(item))
            # For few-shot, use other items as examples
            examples = [x for j, x in enumerate(valid_items) if j != i][:3]
            messages = prompt_fn(trace, examples)

            print(f"  Diagnosing trace {i+1}/{len(valid_items)} "
                  f"({item.get('mas_name', 'unknown')})...", end=" ")
            response = call_llm(messages)
            pred_labels = parse_response(response)
            predictions.append(set(pred_labels))
            print(f"predicted: {pred_labels}")

        metrics = compute_metrics(predictions, all_ground_truth, all_labels)
        results[strategy_name] = {
            "metrics": metrics,
            "predictions": [list(p) for p in predictions],
            "ground_truth": [list(gt) for gt in all_ground_truth],
        }
        print(f"  Results: exact_match={metrics['exact_match_accuracy']:.3f}, "
              f"mean_F1={metrics['mean_sample_f1']:.3f}, "
              f"cat_acc={metrics['category_accuracy']:.3f}")

    # Also run on a sample from the full dataset for extended analysis
    print("\n--- Extended Analysis on Full Dataset (sample) ---")
    full_data = load_full_dataset(sample_size=50)
    print(f"  Loaded {len(full_data)} traces from full dataset")

    # Use CoT (best strategy) on full dataset sample
    full_predictions = []
    full_ground_truth = []
    full_metadata = []

    for i, item in enumerate(full_data[:50]):
        trace = truncate_trace(extract_trace_text(item))
        messages = build_cot_prompt(trace)
        gt_labels = extract_labels(item)

        print(f"  Diagnosing trace {i+1}/50 ({item.get('mas_name', 'unknown')})...", end=" ")
        response = call_llm(messages)
        pred_labels = parse_response(response)
        full_predictions.append(set(pred_labels))
        full_ground_truth.append(set(gt_labels))
        full_metadata.append({
            "mas_name": item.get("mas_name", "unknown"),
            "benchmark": item.get("benchmark_name", "unknown"),
            "trace_length": len(extract_trace_text(item)),
            "predicted": list(pred_labels),
            "ground_truth": list(gt_labels),
        })
        print(f"predicted: {pred_labels}")

    if any(gt for gt in full_ground_truth):
        full_metrics = compute_metrics(full_predictions, full_ground_truth, all_labels)
        results["cot_full_dataset"] = {
            "metrics": full_metrics,
            "metadata": full_metadata,
        }
        print(f"  Full dataset results: exact_match={full_metrics['exact_match_accuracy']:.3f}, "
              f"mean_F1={full_metrics['mean_sample_f1']:.3f}")

    # Save results
    results_path = RESULTS_DIR / "experiment1_results.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nResults saved to {results_path}")

    return results


if __name__ == "__main__":
    results = run_experiment1()
