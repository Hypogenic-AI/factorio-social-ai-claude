# Literature Review: Factorio for Social Ecosystem

## Research Area Overview

This research explores the intersection of game-like automation systems (inspired by Factorio and Lemmings) with LLM-based multi-agent collaboration. The hypothesis proposes creating a game where players set up systems of LLM personas to collaboratively complete tasks — analogous to factory assembly lines — and where LLMs diagnose and address failures that emerge at scale.

The literature spans three key areas:
1. **Multi-agent LLM collaboration frameworks** — systems where multiple LLM agents with specialized roles work together
2. **Emergent social behaviors in agent societies** — simulations where agent interactions produce unexpected collective dynamics
3. **Scaling challenges and failure diagnosis** — understanding what breaks when multi-agent systems grow in complexity

---

## Key Papers

### 1. MetaGPT: Meta Programming for Multi-Agent Collaborative Framework
- **Authors**: Hong et al. (DeepWisdom, KAUST)
- **Year**: 2023 (ICLR 2024)
- **Key Contribution**: Introduces Standardized Operating Procedures (SOPs) into LLM multi-agent collaboration, encoding human workflow patterns as prompt sequences. Agents have specialized roles (Product Manager, Architect, Engineer, QA) in an assembly-line paradigm.
- **Methodology**: Uses structured communication interfaces (documents/diagrams instead of chat), a publish-subscribe message pool, and executable feedback for iterative debugging. Agents follow React-style behavior monitoring the environment.
- **Datasets**: HumanEval, MBPP, SoftwareDev (custom benchmark)
- **Results**: 85.9% Pass@1 on HumanEval, 87.7% on MBPP. 100% task completion rate on software projects. Outperforms ChatDev, AutoGPT, LangChain, AgentVerse.
- **Code**: https://github.com/geekan/MetaGPT
- **Relevance**: **CRITICAL** — MetaGPT's assembly-line paradigm directly mirrors the Factorio factory metaphor. The SOP-based role specialization is analogous to the "social operator roles" in the hypothesis. Key design patterns: structured outputs prevent cascading hallucinations, publish-subscribe prevents information overload.

### 2. Generative Agents: Interactive Simulacra of Human Behavior
- **Authors**: Park et al. (Stanford, Google)
- **Year**: 2023 (UIST 2023)
- **Key Contribution**: Creates a sandbox environment ("Smallville") with 25 LLM-powered agents that simulate believable human behavior, including daily routines, social interactions, relationship formation, and coordinated events.
- **Methodology**: Architecture with three components: (1) **Memory Stream** — comprehensive experience log with retrieval based on recency, importance, and relevance; (2) **Reflection** — synthesizes observations into higher-level inferences; (3) **Planning** — translates reflections into action plans. All stored as natural language.
- **Key Finding**: Emergent social dynamics: agents autonomously spread party invitations, form relationships, coordinate group activities, and discuss community events — all from minimal seed specifications.
- **Code**: https://github.com/joonspk-research/generative_agents
- **Relevance**: **CRITICAL** — This is the closest existing work to the "Lemmings" aspect of the hypothesis — autonomous agents navigating a social world. The memory/reflection/planning architecture is foundational for any persona-based system. Demonstrates that LLM agents can exhibit emergent coordination without explicit programming.

### 3. Why Do Multi-Agent LLM Systems Fail?
- **Authors**: Cemri et al. (UC Berkeley)
- **Year**: 2025 (NeurIPS 2025)
- **Key Contribution**: Introduces MAST (Multi-Agent System Failure Taxonomy) with 14 failure modes across 3 categories, and MAST-Data — 1642 annotated execution traces from 7 MAS frameworks.
- **Failure Categories**:
  - **System Design Issues (44.2%)**: Disobey task/role specification, step repetition, loss of conversation history, unaware of termination conditions
  - **Inter-Agent Misalignment (32.3%)**: Conversation reset, fail to ask for clarification, task derailment, information withholding, ignored input, reasoning-action mismatch
  - **Task Verification (23.5%)**: Premature termination, no/incomplete verification, incorrect verification
- **Key Finding**: 41-86.7% failure rate across 7 SOTA MAS frameworks. Failures stem from system design, not just LLM limitations. Simple fixes (e.g., ensuring CEO has final say) can yield +9.4% improvement, but robust reliability requires structural redesigns.
- **Code**: https://github.com/multi-agent-systems-failure-taxonomy/MAST
- **Dataset**: https://huggingface.co/datasets/mcemri/MAST-Data
- **Relevance**: **CRITICAL** — Directly addresses the hypothesis's claim that "LLMs can diagnose and address problems that become too complex for manual intervention." MAST provides the taxonomy for what goes wrong; the LLM-as-a-Judge pipeline demonstrates automated failure diagnosis. This is the empirical foundation for the diagnostic component of the game.

### 4. Scaling Large Language Model-Based Multi-Agent Collaboration
- **Authors**: Qian et al. (Tsinghua University)
- **Year**: 2024 (ICLR 2025)
- **Key Contribution**: Introduces MACNET — multi-agent collaboration networks organized as directed acyclic graphs (DAGs). Discovers a **collaborative scaling law**: performance follows logistic growth as agents scale, with collaborative emergence occurring earlier than neural emergence.
- **Methodology**: DAG-based topology with 6 sub-types (chain, star, tree, mesh, layer, random). Agents have bipartite roles (supervisory critics on edges, compliant actors on nodes). Memory control reduces context complexity from O(n²) to O(n).
- **Key Findings**: Supports 1000+ agents. Irregular topologies unexpectedly outperform regular ones. Random topology achieves best average quality (0.6522).
- **Datasets**: MMLU, HumanEval, SRDD, CommonGen-Hard
- **Code**: https://github.com/OpenBMB/ChatDev/tree/macnet
- **Relevance**: **CRITICAL** — Directly addresses the Factorio scaling aspect. The DAG-based topology mirrors factory conveyor belt systems. The collaborative scaling law informs how the game should handle growing complexity. Memory control mechanisms are essential for maintaining scalability.

### 5. AgentVerse: Facilitating Multi-Agent Collaboration and Exploring Emergent Behaviors
- **Authors**: Chen et al. (Tsinghua University)
- **Year**: 2023
- **Key Contribution**: Four-stage framework: Expert Recruitment → Collaborative Decision-Making → Action Execution → Evaluation. Supports dynamic adjustment of group composition.
- **Methodology**: Modeled as MDP. Supports horizontal (democratic) and vertical (hierarchical) communication structures. Automated expert recruitment via LLM-generated role descriptions.
- **Emergent Behaviors**: (1) Volunteer behaviors — agents spontaneously help peers; (2) Conformity behaviors — agents align with group goals under criticism; (3) Destructive behaviors — occasionally harmful outcomes.
- **Code**: https://github.com/OpenBMB/AgentVerse
- **Relevance**: The dynamic recruitment and emergent behaviors directly map to the "setting up systems of LLM personas" concept. The four-stage loop is a natural game loop. Destructive behaviors parallel the "failures emerge" aspect of the hypothesis.

### 6. CAMEL: Communicative Agents for "Mind" Exploration of Large Language Model Society
- **Authors**: Li et al. (KAUST)
- **Year**: 2023
- **Key Contribution**: Role-playing framework using inception prompting for autonomous agent cooperation. Explores how agents with different roles can collaborate with minimal human intervention.
- **Methodology**: Assigns AI Assistant and AI User roles that engage in multi-turn conversations to complete tasks. Uses inception prompting to maintain role consistency.
- **Code**: https://github.com/camel-ai/camel
- **Relevance**: The role-playing mechanism is foundational for the "social operator roles" concept. Provides patterns for how players would configure LLM personas.

### 7. ChatDev: Communicative Agents for Software Development
- **Authors**: Qian et al. (Tsinghua University)
- **Year**: 2023
- **Key Contribution**: Chat-chain mechanism where agents in specialized roles (CEO, CTO, programmer, tester) collaborate through structured dialogue phases to develop software.
- **Code**: https://github.com/OpenBMB/ChatDev
- **Relevance**: Another assembly-line model directly analogous to Factorio. The chat-chain is essentially a production pipeline where each station performs a specialized function.

### 8. Improving Factuality and Reasoning through Multiagent Debate
- **Authors**: Du et al. (MIT)
- **Year**: 2023
- **Key Contribution**: Multiple LLM instances propose and debate individual responses over multiple rounds to arrive at a consensus — a "society of minds" approach.
- **Results**: Significantly enhances mathematical and strategic reasoning, reduces hallucinations.
- **Relevance**: The debate mechanism could serve as the failure diagnosis component — when something goes wrong in the factory, agents debate the root cause.

### 9. AutoGen: Enabling Next-Gen LLM Applications via Multi-Agent Conversation
- **Authors**: Wu et al. (Microsoft)
- **Year**: 2023
- **Key Contribution**: Open-source framework for building LLM applications via customizable, conversable agents that can operate with combinations of LLMs, human inputs, and tools.
- **Code**: https://github.com/microsoft/autogen
- **Relevance**: AutoGen provides the most flexible infrastructure for implementing the game's agent orchestration layer. Its conversation-based programming model could underpin the game's configuration interface.

### 10. MultiAgentBench: Evaluating Collaboration and Competition of LLM Agents
- **Authors**: (2025)
- **Key Contribution**: Benchmark for evaluating multi-agent LLM systems across collaborative and competitive tasks, including Minecraft-based scenarios.
- **Code**: https://github.com/ulab-uiuc/MARBLE
- **Relevance**: Provides evaluation methodology and game-based task environments directly applicable to benchmarking the Factorio Social Ecosystem.

---

## Common Methodologies

### Role Specialization
Used in MetaGPT, ChatDev, CAMEL, AgentVerse. Agents are assigned distinct professional roles with specific capabilities, constraints, and output formats. This mirrors the Factorio game concept of specialized machines.

### Structured Communication
MetaGPT's publish-subscribe and structured outputs outperform free-form chat. Information flows through defined channels rather than unconstrained dialogue. Analogous to conveyor belts in Factorio.

### Iterative Refinement
Used across all frameworks. Agents review, critique, and improve each other's work in cycles. This self-correction mechanism is the factory's quality control system.

### DAG-Based Orchestration
MACNET's directed acyclic graph topology provides the most general framework for organizing agent interactions, supporting chain, tree, and graph topologies. This is essentially the Factorio blueprint system.

### Memory Architecture
Generative Agents' three-part architecture (memory stream, reflection, planning) is foundational. MACNET's short-term/long-term memory control is essential for scalability.

---

## Standard Baselines

- **Single Agent (CoT)**: Chain-of-thought prompting with a single LLM
- **AutoGPT**: Single agent with tool use and planning
- **Best-of-N Sampling**: Generate N solutions, pick the best
- **ChatDev/MetaGPT**: Multi-agent with fixed roles and pipelines
- **AgentVerse**: Multi-agent with dynamic role assignment

---

## Evaluation Metrics

- **Task Completion Rate**: Whether the system achieves the goal (used by MetaGPT, ChatDev)
- **Pass@k**: Code correctness (HumanEval, MBPP)
- **Accuracy**: Answer correctness (MMLU, GSM)
- **Failure Mode Distribution**: MAST taxonomy labels for diagnostic analysis
- **Emergent Behavior Identification**: Qualitative analysis of agent interactions (AgentVerse, Generative Agents)
- **Scaling Curves**: Performance vs. number of agents (MACNET)

---

## Datasets in the Literature

| Dataset | Used By | Task | Size |
|---------|---------|------|------|
| HumanEval | MetaGPT, MACNET | Code generation | 164 problems |
| MBPP | MetaGPT | Code generation | 974 problems |
| MMLU | MACNET, MAST | General knowledge | 15K+ questions |
| SoftwareDev/ProgramDev | MetaGPT, ChatDev, MAST | Software projects | 70+ tasks |
| GAIA | Magentic-One, MAST | General AI assistant | 466 questions |
| GSM-Plus/OlympiadBench | AG2/MAST | Math | 1000+ problems |
| SWE-Bench Lite | HyperAgent/MAST | Bug fixing | 300 issues |
| MAST-Data | MAST paper | Failure analysis | 1642 traces |
| CommonGen-Hard | MACNET | Creative writing | 200 examples |

---

## Gaps and Opportunities

### 1. No Game-Based Orchestration Interface
All existing frameworks require programming to set up agent pipelines. No system offers a visual, game-like interface (like Factorio's blueprint system) for configuring multi-agent workflows. This is the core innovation opportunity.

### 2. Failure Diagnosis is Reactive, Not Proactive
MAST provides post-hoc failure analysis. No system uses LLMs to proactively monitor and diagnose issues in real-time as the agent system scales. The hypothesis's claim that "LLMs can diagnose problems too complex for manual intervention" is untested.

### 3. Scaling Beyond 1000 Agents is Unexplored
MACNET demonstrates 1000+ agents but in simple task settings. Real-world social ecosystems with diverse, interacting personas remain unexplored at scale.

### 4. No "Lemmings-Style" Autonomous Navigation
Generative Agents comes closest, but its agents operate in a simple 2D grid world. A richer environment with obstacles, goals, and emergent challenges — like Lemmings — has not been explored with LLM agents.

### 5. Player Agency in Multi-Agent Design
No existing system explores the game design aspect: how a human player strategically configures agent personas, assigns roles, designs workflows, and iterates on failures as a gameplay loop.

---

## Recommendations for Our Experiment

### Recommended Datasets
1. **MAST-Data** (primary) — For studying failure modes and testing diagnostic capabilities
2. **HumanEval/MBPP** — For code generation benchmarks
3. **ProgramDev tasks from MAST** — For evaluating multi-agent software development

### Recommended Baselines
1. **MetaGPT** — SOP-based pipeline (the "pre-configured factory")
2. **ChatDev** — Chat-chain pipeline (the "simple factory")
3. **AgentVerse** — Dynamic recruitment (the "adaptive factory")
4. **Single Agent (CoT)** — Lower bound

### Recommended Metrics
1. **Task completion rate** — Does the system achieve the goal?
2. **Failure mode distribution** (MAST taxonomy) — What goes wrong?
3. **Diagnostic accuracy** — Can LLMs correctly identify failure modes?
4. **Scaling efficiency** — How does performance change with agent count?
5. **Player intervention frequency** — How often does a human need to step in?

### Methodological Considerations
- Start with MetaGPT's SOP-based architecture as the foundation
- Use DAG-based topology (MACNET) for scalable orchestration
- Implement Generative Agents' memory architecture for persona persistence
- Apply MAST taxonomy for failure classification
- Use LLM-as-a-Judge (from MAST paper) for automated failure diagnosis
- Design the game loop around AgentVerse's four-stage process
