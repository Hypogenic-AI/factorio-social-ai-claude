"""
Experiment 2: Multi-Agent Pipeline Topologies

Tests whether different agent pipeline configurations (chain, hub, debate)
produce different failure profiles on the same tasks. This validates the
"Factorio" strategic element—that topology choice matters.
"""

import json
import os
import random
import time
from pathlib import Path

import numpy as np
from openai import OpenAI

random.seed(42)
np.random.seed(42)

WORKSPACE = Path("/workspaces/factorio-social-ai-claude")
RESULTS_DIR = WORKSPACE / "results"
RESULTS_DIR.mkdir(exist_ok=True)

client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])

# Load taxonomy for diagnosis
with open(WORKSPACE / "datasets/mast_data/mast_taxonomy.json") as f:
    TAXONOMY = json.load(f)

FAILURE_MODES = TAXONOMY["failure_modes"]
TAXONOMY_TEXT = "\n".join(
    f"  {k}: {v['name']} — {v['description']}"
    for k, v in FAILURE_MODES.items()
)

# Diverse tasks to test pipelines on
TASKS = [
    {
        "id": "math_1",
        "category": "math",
        "task": "A store sells apples for $2 each and oranges for $3 each. If Maria buys 5 fruits and spends $12, how many of each did she buy?",
        "expected": "3 apples and 2 oranges"
    },
    {
        "id": "code_1",
        "category": "coding",
        "task": "Write a Python function that checks if a string is a valid palindrome, ignoring spaces and punctuation.",
        "expected": "function that handles edge cases correctly"
    },
    {
        "id": "reason_1",
        "category": "reasoning",
        "task": "Three friends—Alice, Bob, and Carol—each have a different pet (cat, dog, fish). Alice doesn't have a cat. Bob doesn't have a dog. Carol has a fish. Who has what?",
        "expected": "Alice: dog, Bob: cat, Carol: fish"
    },
    {
        "id": "writing_1",
        "category": "writing",
        "task": "Write a professional email declining a meeting invitation while suggesting an alternative time next week.",
        "expected": "polite, professional email with alternative suggestion"
    },
    {
        "id": "analysis_1",
        "category": "analysis",
        "task": "Given that a company's revenue grew 20% last year but profit margins decreased from 15% to 12%, explain what might be happening and suggest 3 possible causes.",
        "expected": "costs rising faster than revenue, with plausible causes"
    },
    {
        "id": "math_2",
        "category": "math",
        "task": "What is the sum of all prime numbers less than 20?",
        "expected": "77"
    },
    {
        "id": "code_2",
        "category": "coding",
        "task": "Write a Python function that finds the longest common subsequence of two strings.",
        "expected": "correct dynamic programming solution"
    },
    {
        "id": "reason_2",
        "category": "reasoning",
        "task": "If all roses are flowers, and some flowers fade quickly, can we conclude that some roses fade quickly?",
        "expected": "No, this is an invalid syllogism"
    },
    {
        "id": "planning_1",
        "category": "planning",
        "task": "Plan a 3-day team offsite for 10 people with a $5000 budget. Include activities, meals, and logistics.",
        "expected": "structured plan with budget breakdown"
    },
    {
        "id": "debug_1",
        "category": "debugging",
        "task": "This Python code has a bug: `def fib(n): return fib(n-1) + fib(n-2)`. Identify and fix all issues.",
        "expected": "missing base cases for n=0 and n=1"
    },
]


def call_llm(messages: list[dict], model: str = "gpt-4.1-mini", max_retries: int = 3) -> str:
    """Call the LLM with retry logic. Uses mini model for cost efficiency."""
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=0.3,
                max_tokens=1500,
            )
            return response.choices[0].message.content
        except Exception as e:
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)
            else:
                return f"[API ERROR: {e}]"


def run_chain_topology(task: dict) -> dict:
    """
    Chain topology: Planner → Executor → Reviewer (assembly line).
    Each agent passes output to the next.
    """
    trace = []

    # Stage 1: Planner
    planner_msg = [
        {"role": "system", "content": (
            "You are a Planning Agent. Your role is to break down tasks into "
            "clear steps. Output a numbered plan, nothing else."
        )},
        {"role": "user", "content": f"Create a plan for this task: {task['task']}"}
    ]
    plan = call_llm(planner_msg)
    trace.append({"agent": "Planner", "input": task["task"], "output": plan})

    # Stage 2: Executor
    executor_msg = [
        {"role": "system", "content": (
            "You are an Execution Agent. Follow the plan provided and produce "
            "the final output. Be thorough and accurate."
        )},
        {"role": "user", "content": f"Task: {task['task']}\n\nPlan to follow:\n{plan}\n\nExecute this plan and provide the result."}
    ]
    execution = call_llm(executor_msg)
    trace.append({"agent": "Executor", "input": plan, "output": execution})

    # Stage 3: Reviewer
    reviewer_msg = [
        {"role": "system", "content": (
            "You are a Review Agent. Check the execution for correctness, "
            "completeness, and quality. Point out any issues."
        )},
        {"role": "user", "content": (
            f"Task: {task['task']}\n\nPlan:\n{plan}\n\n"
            f"Execution result:\n{execution}\n\n"
            "Review this result. Is it correct and complete? List any issues."
        )}
    ]
    review = call_llm(reviewer_msg)
    trace.append({"agent": "Reviewer", "input": execution, "output": review})

    return {
        "topology": "chain",
        "task_id": task["id"],
        "trace": trace,
        "final_output": execution,
        "review": review,
        "trace_text": format_trace(trace),
    }


def run_hub_topology(task: dict) -> dict:
    """
    Hub/Star topology: Coordinator dispatches to specialists, then synthesizes.
    """
    trace = []

    # Coordinator dispatches
    coord_msg = [
        {"role": "system", "content": (
            "You are a Coordinator Agent. You manage a team of specialists. "
            "Break the task into sub-tasks and assign them. "
            "Output: a JSON list of sub-tasks, each with a 'specialist' and 'subtask' field."
        )},
        {"role": "user", "content": f"Coordinate this task: {task['task']}"}
    ]
    dispatch = call_llm(coord_msg)
    trace.append({"agent": "Coordinator", "action": "dispatch", "output": dispatch})

    # Two specialists work in parallel (simulated sequentially)
    specialist_outputs = []
    for role, focus in [("Analyst", "analysis and reasoning"), ("Implementer", "implementation and details")]:
        spec_msg = [
            {"role": "system", "content": (
                f"You are a {role} Agent, specializing in {focus}. "
                "Complete your assigned portion of the task."
            )},
            {"role": "user", "content": (
                f"Overall task: {task['task']}\n\n"
                f"Coordinator's plan:\n{dispatch}\n\n"
                f"Focus on the {focus} aspects and provide your contribution."
            )}
        ]
        output = call_llm(spec_msg)
        specialist_outputs.append(output)
        trace.append({"agent": role, "output": output})

    # Coordinator synthesizes
    synth_msg = [
        {"role": "system", "content": (
            "You are the Coordinator Agent. Synthesize the specialist outputs "
            "into a final, coherent result."
        )},
        {"role": "user", "content": (
            f"Task: {task['task']}\n\n"
            f"Analyst's output:\n{specialist_outputs[0]}\n\n"
            f"Implementer's output:\n{specialist_outputs[1]}\n\n"
            "Synthesize these into a final result."
        )}
    ]
    synthesis = call_llm(synth_msg)
    trace.append({"agent": "Coordinator", "action": "synthesize", "output": synthesis})

    return {
        "topology": "hub",
        "task_id": task["id"],
        "trace": trace,
        "final_output": synthesis,
        "trace_text": format_trace(trace),
    }


def run_debate_topology(task: dict) -> dict:
    """
    Debate topology: Multiple agents propose solutions, then debate/critique,
    then a judge selects or synthesizes the best answer.
    """
    trace = []

    # Two proposers generate solutions independently
    proposals = []
    for i, persona in enumerate(["an optimistic problem-solver", "a cautious, detail-oriented thinker"]):
        prop_msg = [
            {"role": "system", "content": (
                f"You are {persona}. Solve the given task from your perspective. "
                "Be thorough but concise."
            )},
            {"role": "user", "content": f"Solve this task: {task['task']}"}
        ]
        proposal = call_llm(prop_msg)
        proposals.append(proposal)
        trace.append({"agent": f"Proposer_{i+1}", "output": proposal})

    # Debate round: each critiques the other
    critiques = []
    for i in range(2):
        other = 1 - i
        crit_msg = [
            {"role": "system", "content": (
                "You are a critical reviewer. Evaluate the proposed solution "
                "and identify strengths and weaknesses."
            )},
            {"role": "user", "content": (
                f"Task: {task['task']}\n\n"
                f"Proposed solution:\n{proposals[other]}\n\n"
                "Critique this solution. What's good? What's wrong or missing?"
            )}
        ]
        critique = call_llm(crit_msg)
        critiques.append(critique)
        trace.append({"agent": f"Critic_{i+1}", "output": critique})

    # Judge synthesizes
    judge_msg = [
        {"role": "system", "content": (
            "You are an impartial Judge. Given two proposals and their critiques, "
            "produce the best possible final answer."
        )},
        {"role": "user", "content": (
            f"Task: {task['task']}\n\n"
            f"Proposal 1:\n{proposals[0]}\n\n"
            f"Critique of Proposal 1:\n{critiques[1]}\n\n"
            f"Proposal 2:\n{proposals[1]}\n\n"
            f"Critique of Proposal 2:\n{critiques[0]}\n\n"
            "Synthesize the best final answer."
        )}
    ]
    judgment = call_llm(judge_msg)
    trace.append({"agent": "Judge", "output": judgment})

    return {
        "topology": "debate",
        "task_id": task["id"],
        "trace": trace,
        "final_output": judgment,
        "trace_text": format_trace(trace),
    }


def format_trace(trace: list[dict]) -> str:
    """Format a trace into readable text for diagnosis."""
    lines = []
    for step in trace:
        agent = step.get("agent", "Unknown")
        action = step.get("action", "respond")
        output = step.get("output", "")
        lines.append(f"[{agent}] ({action}):\n{output}\n")
    return "\n---\n".join(lines)


def diagnose_trace(trace_text: str, task_description: str) -> dict:
    """Use LLM to diagnose failure modes in a trace."""
    messages = [
        {"role": "system", "content": (
            "You are an expert diagnostician for multi-agent LLM systems. "
            "Analyze the execution trace and identify failure modes.\n\n"
            f"FAILURE MODE TAXONOMY:\n{TAXONOMY_TEXT}\n\n"
            "Think step by step:\n"
            "1. Was the task completed correctly?\n"
            "2. Did agents communicate effectively?\n"
            "3. Were there coordination problems?\n"
            "4. Did any agent deviate from its role?\n\n"
            "Respond with JSON: {\"failure_modes\": [\"X.Y\", ...], "
            "\"task_completed\": true/false, \"quality_score\": 1-5, "
            "\"reasoning\": \"...\"}"
        )},
        {"role": "user", "content": (
            f"Task: {task_description}\n\n"
            f"Execution trace:\n\n{trace_text}"
        )}
    ]
    response = call_llm(messages, model="gpt-4.1")

    # Parse response
    import re
    try:
        json_match = re.search(r'\{[^{}]*\}', response, re.DOTALL)
        if json_match:
            return json.loads(json_match.group(0))
    except (json.JSONDecodeError, AttributeError):
        pass

    return {"failure_modes": [], "task_completed": None, "quality_score": 0, "reasoning": response}


def evaluate_output(task: dict, output: str) -> dict:
    """Use LLM to evaluate the quality of the final output."""
    messages = [
        {"role": "system", "content": (
            "You are an evaluator. Rate the quality of the response to the task. "
            "Respond with JSON: {\"correct\": true/false, \"quality\": 1-5, "
            "\"completeness\": 1-5, \"issues\": [\"...\"]}"
        )},
        {"role": "user", "content": (
            f"Task: {task['task']}\n"
            f"Expected: {task['expected']}\n\n"
            f"Response:\n{output}"
        )}
    ]
    response = call_llm(messages, model="gpt-4.1")

    import re
    try:
        json_match = re.search(r'\{[^{}]*\}', response, re.DOTALL)
        if json_match:
            return json.loads(json_match.group(0))
    except (json.JSONDecodeError, AttributeError):
        pass
    return {"correct": None, "quality": 0, "completeness": 0, "issues": []}


def run_experiment2():
    """Run the full topology comparison experiment."""
    print("=" * 60)
    print("EXPERIMENT 2: Multi-Agent Pipeline Topologies")
    print("=" * 60)

    topology_runners = {
        "chain": run_chain_topology,
        "hub": run_hub_topology,
        "debate": run_debate_topology,
    }

    all_results = {}

    for topo_name, runner in topology_runners.items():
        print(f"\n{'='*40}")
        print(f"Running {topo_name} topology on {len(TASKS)} tasks...")
        print(f"{'='*40}")

        topo_results = []
        for i, task in enumerate(TASKS):
            print(f"\n  Task {i+1}/{len(TASKS)}: {task['id']} ({task['category']})")

            # Run the topology
            result = runner(task)

            # Diagnose the trace for failure modes
            print("    Diagnosing trace...", end=" ")
            diagnosis = diagnose_trace(result["trace_text"], task["task"])
            result["diagnosis"] = diagnosis
            print(f"failures: {diagnosis.get('failure_modes', [])}")

            # Evaluate output quality
            print("    Evaluating output...", end=" ")
            evaluation = evaluate_output(task, result["final_output"])
            result["evaluation"] = evaluation
            print(f"quality: {evaluation.get('quality', '?')}/5, "
                  f"correct: {evaluation.get('correct', '?')}")

            topo_results.append(result)

        all_results[topo_name] = topo_results

    # Aggregate metrics per topology
    summary = {}
    for topo_name, results_list in all_results.items():
        failure_counts = {}
        qualities = []
        correct_count = 0
        total = len(results_list)

        for r in results_list:
            # Count failure modes
            for fm in r.get("diagnosis", {}).get("failure_modes", []):
                failure_counts[fm] = failure_counts.get(fm, 0) + 1
            # Track quality
            q = r.get("evaluation", {}).get("quality", 0)
            if isinstance(q, (int, float)):
                qualities.append(q)
            if r.get("evaluation", {}).get("correct"):
                correct_count += 1

        summary[topo_name] = {
            "task_completion_rate": correct_count / total if total else 0,
            "mean_quality": np.mean(qualities) if qualities else 0,
            "failure_mode_distribution": failure_counts,
            "total_failures": sum(failure_counts.values()),
            "n_tasks": total,
        }

    # Save all results
    # Remove non-serializable items
    save_results = {}
    for topo, results_list in all_results.items():
        save_results[topo] = []
        for r in results_list:
            save_r = {k: v for k, v in r.items() if k != "trace_text"}
            save_r["trace_text_length"] = len(r.get("trace_text", ""))
            save_results[topo].append(save_r)

    output = {
        "summary": summary,
        "detailed_results": save_results,
    }

    results_path = RESULTS_DIR / "experiment2_results.json"
    with open(results_path, "w") as f:
        json.dump(output, f, indent=2, default=str)

    print(f"\n{'='*60}")
    print("TOPOLOGY COMPARISON SUMMARY")
    print(f"{'='*60}")
    for topo, s in summary.items():
        print(f"\n  {topo.upper()}:")
        print(f"    Task completion: {s['task_completion_rate']:.1%}")
        print(f"    Mean quality: {s['mean_quality']:.2f}/5")
        print(f"    Total failures detected: {s['total_failures']}")
        print(f"    Failure distribution: {s['failure_mode_distribution']}")

    print(f"\nResults saved to {results_path}")
    return output


if __name__ == "__main__":
    results = run_experiment2()
