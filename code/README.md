# Reference Code Repositories

Open-source multi-agent LLM frameworks cloned for the "Factorio for Social Ecosystem" research project. Each repository was cloned with `--depth 1` to conserve space.

---

## 1. MetaGPT

- **URL:** https://github.com/geekan/MetaGPT
- **Purpose:** Multi-agent meta-programming framework that encodes human-like Standard Operating Procedures (SOPs) into LLM agent teams. Agents take on roles (Product Manager, Architect, Engineer, QA) and collaborate through structured workflows to produce software artifacts.
- **Key files/directories:**
  - `metagpt/` -- core library: roles, actions, memory, environment, management modules
  - `metagpt/environment/` -- environment abstractions for agent interaction
  - `metagpt/memory/` -- agent memory systems
  - `metagpt/actions/` -- composable action definitions per role
  - `examples/` -- usage examples and pipelines
  - `config/` -- configuration templates
- **Relevance to research:** MetaGPT's SOP-driven coordination is analogous to Factorio's assembly-line automation. It demonstrates how structured role assignment and message-passing protocols reduce hallucination and improve multi-agent output quality -- directly informing the "factory pipeline" metaphor for social ecosystem design.

---

## 2. ChatDev

- **URL:** https://github.com/OpenBMB/ChatDev
- **Purpose:** Communicative agents for software development organized as a virtual software company. Agents (CEO, CTO, Programmer, Tester, etc.) collaborate through chat-chain phases. The project includes MACNET (Multi-Agent Collaboration Network) for scaling to larger agent groups.
- **Key files/directories:**
  - `workflow/` -- YAML-defined phase workflows and chat chains
  - `yaml_template/` -- templates for defining agent collaboration patterns
  - `entity/` -- agent entity definitions
  - `server/` -- backend server for running agent pipelines
  - `tools/` -- utility tools available to agents
  - `frontend/` -- web UI for observing agent collaboration
- **Relevance to research:** ChatDev's phase-based chat-chain architecture models social collaboration as a production pipeline. Its MACNET extension explores how to scale agent collaboration networks, directly relevant to the question of whether Factorio-like modular scaling patterns apply to social AI ecosystems.

---

## 3. AgentVerse

- **URL:** https://github.com/OpenBMB/AgentVerse
- **Purpose:** Platform for multi-agent collaboration featuring both task-solving and simulation modes. Supports emergent social behaviors among LLM agents, including group discussions, debates, and collaborative problem-solving.
- **Key files/directories:**
  - `agentverse/` -- core library
  - `agentverse/environments/` -- environment definitions for simulation and task-solving
  - `agentverse/agents/` -- agent implementations with different behavioral patterns
  - `agentverse/memory/` and `agentverse/memory_manipulator/` -- memory architectures
  - `agentverse/tasks/` -- predefined collaboration tasks
  - `agentverse/simulation.py` -- simulation runtime
  - `agentverse/tasksolving.py` -- task-solving runtime
- **Relevance to research:** AgentVerse provides the simulation infrastructure for studying emergent social dynamics among agents. Its dual simulation/task-solving modes allow testing whether factory-like coordination patterns emerge naturally from agent interactions or require explicit design, a central question in the Factorio social ecosystem hypothesis.

---

## 4. CAMEL

- **URL:** https://github.com/camel-ai/camel
- **Purpose:** Communicative Agents for "Mind" Exploration of Large Language Model Society. Implements role-playing between agents using inception prompting, enabling autonomous cooperation with minimal human intervention. Provides a comprehensive framework for agent societies.
- **Key files/directories:**
  - `camel/agents/` -- agent implementations (chat agents, role-playing agents, critic agents)
  - `camel/societies/` (within agents) -- multi-agent society constructs
  - `camel/environments/` -- environment abstractions
  - `camel/memories/` -- memory systems for agent persistence
  - `camel/personas/` -- persona/role definitions
  - `camel/messages/` -- inter-agent message protocols
  - `camel/models/` -- LLM backend integrations
  - `examples/` -- role-playing and collaboration examples
- **Relevance to research:** CAMEL's role-playing paradigm is foundational for understanding how LLM agents can autonomously divide labor and cooperate. Its inception prompting technique for bootstrapping agent cooperation without human scaffolding is directly relevant to designing self-organizing social production systems.

---

## 5. Generative Agents (Smallville)

- **URL:** https://github.com/joonspk-research/generative_agents
- **Purpose:** The landmark "Generative Agents: Interactive Simulacra of Human Behavior" project. Simulates a small town (Smallville) of 25 AI agents with memory, reflection, and planning capabilities that produce emergent social behaviors (organizing parties, spreading information, forming relationships).
- **Key files/directories:**
  - `reverie/` -- core simulation engine
  - `reverie/backend_server/` -- agent cognition, memory streams, reflection, and planning
  - `environment/` -- Smallville game environment (Phaser-based frontend)
  - `requirements.txt` -- dependencies
- **Relevance to research:** This is the foundational reference for social agent simulation. The emergent behaviors observed in Smallville (information diffusion, collective decision-making, social norm formation) provide the baseline for what a "social ecosystem" of AI agents can produce. The research question is whether adding Factorio-like production constraints and modular automation patterns to such a simulation yields more productive and scalable social outcomes.

---

## 6. MAST (Multi-Agent System Failure Taxonomy)

- **URL:** https://github.com/multi-agent-systems-failure-taxonomy/MAST
- **Purpose:** A systematic taxonomy of failure modes in multi-agent LLM systems, derived from empirical analysis of agent collaboration traces. Provides definitions, examples, and an LLM-based judge pipeline for automated failure classification.
- **Key files/directories:**
  - `taxonomy_definitions_examples/definitions.txt` -- failure mode definitions
  - `taxonomy_definitions_examples/examples.txt` -- annotated failure examples
  - `traces/` -- raw multi-agent collaboration traces
  - `inter_annotator_agreement_annotations/` -- human annotation data for validation
  - `llm_judge_pipeline.ipynb` -- automated failure classification pipeline
- **Relevance to research:** MAST provides the diagnostic framework for evaluating multi-agent social ecosystems. Understanding where and how agent collaboration fails (cascading errors, role confusion, degenerate loops) is essential for designing robust Factorio-like production pipelines. The failure taxonomy directly informs what guardrails and quality-control mechanisms the social ecosystem architecture must include.

---

## Cross-Cutting Themes

| Theme | Repos |
|-------|-------|
| Structured role assignment / SOPs | MetaGPT, ChatDev, CAMEL |
| Emergent social behavior | Generative Agents, AgentVerse |
| Scalable agent coordination | ChatDev (MACNET), AgentVerse |
| Memory and reflection | Generative Agents, CAMEL, AgentVerse |
| Failure analysis and robustness | MAST |
| Production pipeline metaphor | MetaGPT, ChatDev |
