# Research Plan: Factorio for Social Ecosystem

## Motivation & Novelty Assessment

### Why This Research Matters
Multi-agent LLM systems are proliferating (MetaGPT, ChatDev, AutoGen), but they remain expert-only tools requiring programming to configure. The vision of a "Factorio-like" game—where players visually wire up LLM personas into collaborative pipelines, watch them work/fail, and use LLM supervisors to diagnose problems—addresses a genuine gap: making multi-agent orchestration accessible, observable, and debuggable. If LLMs can reliably diagnose multi-agent failures, this enables a new paradigm of human-AI collaboration at scale.

### Gap in Existing Work
From the literature review:
1. **No game-based orchestration interface** exists for multi-agent LLM systems
2. **Failure diagnosis is reactive, not proactive**—MAST provides post-hoc taxonomy but no real-time LLM-based diagnostics
3. **Player agency in multi-agent design** is unexplored—no work studies how humans strategically configure agent pipelines
4. **The diagnostic scaling question is untested**—can LLMs diagnose failures that are too complex for manual inspection?

### Our Novel Contribution
We test three core claims empirically:
1. LLMs can accurately diagnose failure modes in multi-agent system traces (using MAST taxonomy as ground truth)
2. Different pipeline topologies (chain, star, debate) produce different failure profiles, informing game design
3. LLM diagnostic accuracy degrades gracefully (or not) as trace complexity increases—validating the "too complex for manual intervention" claim

### Experiment Justification
- **Experiment 1 (Failure Diagnosis)**: Tests the fundamental feasibility—can an LLM supervisor identify what went wrong? Without this, the game concept fails.
- **Experiment 2 (Pipeline Topology)**: Tests whether different agent configurations produce meaningfully different outcomes—essential for the "Factorio" strategic element.
- **Experiment 3 (Scaling Diagnostics)**: Tests the scaling claim—as systems grow complex, do LLM diagnostics remain useful?

## Research Question
Can LLMs serve as effective diagnostic supervisors for multi-agent systems, and does pipeline topology meaningfully affect failure modes—validating the feasibility of a Factorio-like game for orchestrating LLM persona systems?

## Hypothesis Decomposition

### H1: LLM Diagnostic Accuracy
An LLM (GPT-4.1) can classify failure modes in multi-agent execution traces with ≥70% accuracy against the MAST taxonomy ground truth labels.

### H2: Topology-Dependent Failure Profiles
Different multi-agent pipeline topologies (chain, star/hub, debate) produce statistically different distributions of failure modes when applied to the same tasks.

### H3: Diagnostic Scaling
LLM diagnostic accuracy remains above 60% even as trace length/complexity increases (>5000 tokens), demonstrating viability for scale-beyond-human-inspection.

## Proposed Methodology

### Approach
Three-phase experimental design using real LLM API calls and the MAST dataset:

1. **Phase A**: Use MAST-Data's 19 human-labeled traces as ground truth to evaluate GPT-4.1's failure diagnosis accuracy across multiple prompting strategies (zero-shot, few-shot, chain-of-thought).
2. **Phase B**: Build a lightweight multi-agent pipeline system with configurable topologies, run it on standardized tasks, and classify resulting failures.
3. **Phase C**: Analyze diagnostic accuracy as a function of trace complexity (token count, agent count, interaction depth).

### Experimental Steps

#### Experiment 1: LLM Failure Diagnosis on MAST Traces
1. Load MAST human-labeled dataset (19 traces with expert annotations)
2. Load MAST full dataset (1242 traces with LLM labels) for extended evaluation
3. Design prompts for failure classification using MAST taxonomy (14 failure modes)
4. Test three prompting strategies: zero-shot, 3-shot, CoT
5. Evaluate against human labels using accuracy, F1, and confusion matrices
6. Analyze which failure modes are easiest/hardest to diagnose

#### Experiment 2: Multi-Agent Pipeline Topologies
1. Implement 3 pipeline topologies using real LLM API calls:
   - **Chain**: Agent A → Agent B → Agent C (assembly line, Factorio-style)
   - **Hub/Star**: Central coordinator dispatches to specialists
   - **Debate**: Multiple agents propose, critique, and converge
2. Run each topology on 10 diverse tasks (math, coding, reasoning)
3. Collect execution traces and classify failures using the Exp 1 diagnostic
4. Compare failure mode distributions across topologies

#### Experiment 3: Diagnostic Scaling Analysis
1. Segment MAST traces by complexity (token count, number of agent turns)
2. Measure diagnostic accuracy per complexity bin
3. Fit regression model to accuracy vs. complexity
4. Identify the "diagnostic ceiling"—complexity level where accuracy drops below useful thresholds

### Baselines
- **Random classifier**: Lower bound for diagnosis
- **Keyword heuristic**: Simple pattern matching for failure modes
- **Zero-shot LLM**: GPT-4.1 with no examples
- **Few-shot LLM**: GPT-4.1 with 3 examples (our primary method)

### Evaluation Metrics
- **Accuracy**: Overall classification correctness
- **Macro F1**: Balanced performance across failure modes
- **Per-class precision/recall**: Which failures are diagnosable?
- **Cohen's Kappa**: Agreement beyond chance with human labels
- **Spearman correlation**: Accuracy vs. trace complexity

### Statistical Analysis Plan
- McNemar's test for comparing prompting strategies
- Chi-squared test for topology-dependent failure distributions
- Spearman rank correlation for scaling analysis
- Significance level: α = 0.05, Bonferroni-corrected for multiple comparisons

## Expected Outcomes
- H1 supported: ≥70% accuracy on human-labeled traces with few-shot prompting
- H2 supported: Statistically different failure distributions across topologies (p < 0.05)
- H3 partially supported: Accuracy degrades but remains >60% for moderate complexity

## Timeline and Milestones
1. Environment setup & data loading: 10 min
2. Experiment 1 (diagnosis): 45 min
3. Experiment 2 (topologies): 60 min
4. Experiment 3 (scaling): 20 min
5. Analysis & visualization: 30 min
6. Documentation: 20 min

## Potential Challenges
- MAST human-labeled set is small (19 traces)—limits statistical power → mitigate by also evaluating on full dataset
- API rate limits → implement retry with exponential backoff
- Trace truncation for long traces → use summarization or sliding window
- Topology experiments are computationally expensive → limit to 10 tasks per topology

## Success Criteria
1. Demonstrate ≥70% diagnostic accuracy (validating "LLMs can diagnose")
2. Show topology matters for failure profiles (validating "Factorio" strategic element)
3. Characterize the diagnostic scaling curve (informing game design boundaries)
4. Produce a concrete game design specification grounded in empirical findings
