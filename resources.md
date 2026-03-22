# Resources Catalog

## Summary

This document catalogs all resources gathered for the "Factorio for Social Ecosystem" research project. The research investigates creating a game that combines elements of Lemmings, Factorio, and social operator roles, where players set up systems of LLM personas to collaboratively complete tasks, with LLMs diagnosing failures at scale.

## Papers

Total papers downloaded: 18

| # | Title | Authors | Year | File | Key Relevance |
|---|-------|---------|------|------|---------------|
| 1 | MetaGPT | Hong et al. | 2023 | papers/metagpt_2023.pdf | SOP-based assembly line for agents |
| 2 | Generative Agents | Park et al. | 2023 | papers/generative_agents_2023.pdf | LLM agent society simulation |
| 3 | Why Do MAS Fail? | Cemri et al. | 2025 | papers/why_multiagent_fail_2025.pdf | Failure taxonomy + diagnostic dataset |
| 4 | Scaling MAS | Qian et al. | 2024 | papers/scaling_multiagent_2024.pdf | DAG topology, scaling law |
| 5 | AgentVerse | Chen et al. | 2023 | papers/agentverse_2023.pdf | Dynamic recruitment, emergent behavior |
| 6 | MultiAgentBench | 2025 | 2025 | papers/multiagentbench_2025.pdf | Collaboration/competition benchmark |
| 7 | Multiagent Debate | Du et al. | 2023 | papers/multiagent_debate_2023.pdf | Debate for reasoning improvement |
| 8 | AutoGen | Wu et al. | 2023 | papers/autogen_2023.pdf | Flexible multi-agent framework |
| 9 | CAMEL | Li et al. | 2023 | papers/camel_2023.pdf | Role-playing agents |
| 10 | MAD | Liang et al. | 2023 | papers/mad_divergent_thinking_2023.pdf | Divergent thinking via debate |
| 11 | ChatDev | Qian et al. | 2023 | papers/chatdev_2023.pdf | Chat-chain software development |
| 12 | Collaboration (Social Psych) | Zhang et al. | 2023 | papers/collaboration_social_psych_2023.pdf | Social psychology of agent collaboration |
| 13 | Theory of Mind | Li et al. | 2023 | papers/theory_of_mind_multiagent_2023.pdf | ToM for multi-agent collaboration |
| 14 | Cooperative Embodied Agents | Zhang et al. | 2023 | papers/cooperative_embodied_agents_2023.pdf | Modular cooperative agent building |
| 15 | Dynamic Agent Network | Liu et al. | 2023 | papers/dynamic_agent_network_2023.pdf | Dynamic agent team formation |
| 16 | AgentOrchestra | 2025 | 2025 | papers/agentorchestra_2025.pdf | Hierarchical multi-agent orchestration |
| 17 | LLM Agent Survey | Xi et al. | 2023 | papers/llm_agent_survey_2023.pdf | Comprehensive LLM agent survey |
| 18 | LLM Agent-Based Modeling Survey | 2023 | 2023 | papers/llm_agent_society_abm_2023.pdf | Agent-based modeling with LLMs |

See papers/README.md for detailed descriptions.

## Datasets

Total datasets downloaded: 2 (+ 2 documented for download)

| Name | Source | Size | Task | Location | Status |
|------|--------|------|------|----------|--------|
| MAST-Data | HuggingFace (mcemri/MAST-Data) | 1242 traces, ~13MB | MAS failure analysis | datasets/mast_data/ | Downloaded |
| MAST-Data-Human | HuggingFace (mcemri/MAST-Data) | 19 traces, ~509KB | Human-annotated failures | datasets/mast_data/ | Downloaded |
| MultiAgentBench/MARBLE | GitHub (ulab-uiuc/MARBLE) | Config files | Multi-agent evaluation | datasets/multiagentbench/ | Partial (configs) |
| GAIA | HuggingFace (gaia-benchmark/GAIA) | 466 questions | General AI assistant | Not downloaded | Requires HF auth |

See datasets/README.md for download instructions and detailed descriptions.

## Code Repositories

Total repositories cloned: 6

| Name | URL | Purpose | Location |
|------|-----|---------|----------|
| MetaGPT | github.com/geekan/MetaGPT | SOP-based multi-agent framework | code/MetaGPT/ |
| ChatDev | github.com/OpenBMB/ChatDev | Chat-chain + MACNET scaling | code/ChatDev/ |
| AgentVerse | github.com/OpenBMB/AgentVerse | Dynamic multi-agent collaboration | code/AgentVerse/ |
| CAMEL | github.com/camel-ai/camel | Role-playing agent framework | code/camel/ |
| Generative Agents | github.com/joonspk-research/generative_agents | Smallville agent simulation | code/generative_agents/ |
| MAST | github.com/multi-agent-systems-failure-taxonomy/MAST | Failure taxonomy + LLM judge | code/MAST/ |

See code/README.md for detailed descriptions.

## Resource Gathering Notes

### Search Strategy
- Used paper-finder service with diligent mode for comprehensive search across Semantic Scholar
- Searched 5 query variations covering: multi-agent collaboration, LLM personas, game simulation, failure diagnosis, agent orchestration
- Identified 439 unique papers, filtered to 235 with relevance >= 2, selected top 20 for download
- Also added 3 critical papers by direct arXiv ID (Generative Agents, LLM Agent Survey, ABM Survey)

### Selection Criteria
Papers were prioritized based on:
1. Direct relevance to the Factorio-like automation metaphor (assembly lines, factory pipelines)
2. Multi-agent LLM collaboration with role specialization
3. Scaling behavior and failure modes in multi-agent systems
4. Game-like or simulation-based agent environments
5. Citation count and venue quality (ICLR, NeurIPS, UIST)

### Challenges Encountered
- Paper-finder service initially failed due to missing `httpx` dependency (resolved)
- One search query timed out (LLM persona/role cooperative game) — covered by other queries
- GAIA benchmark requires HuggingFace authentication for download
- SoftwareDev benchmark from MetaGPT paper not publicly released as standalone dataset

### Gaps and Workarounds
- **No Factorio-specific AI papers exist** — The Factorio metaphor is novel; closest analogues are assembly-line frameworks (MetaGPT, ChatDev)
- **No Lemmings-style LLM agent papers** — Generative Agents is closest but simpler environment
- **Limited game-design-oriented MAS research** — Most MAS research focuses on task performance, not player experience

## Recommendations for Experiment Design

### 1. Primary Dataset
**MAST-Data** — Use the 1242 annotated traces to:
- Study failure mode distributions across different MAS architectures
- Test whether LLMs can diagnose failures using the MAST taxonomy
- Evaluate if game-like interventions (player actions) can address common failure modes

### 2. Baseline Methods
- **MetaGPT** (SOP-based pipeline) — represents the "pre-configured factory"
- **ChatDev** (chat-chain) — represents the "simple factory"
- **AgentVerse** (dynamic recruitment) — represents the "adaptive factory"
- **Single Agent CoT** — lower bound baseline

### 3. Evaluation Metrics
- Task completion rate (does the agent system achieve the goal?)
- Failure mode distribution (MAST taxonomy labels)
- Diagnostic accuracy (can LLMs identify failure modes correctly?)
- Scaling efficiency (performance vs. agent count)
- Player intervention frequency (how often must a human intervene?)

### 4. Code to Adapt/Reuse
- **MetaGPT** — SOP framework and role definitions as the game's agent pipeline engine
- **MAST** — LLM-as-a-Judge pipeline for automated failure diagnosis
- **ChatDev/MACNET** — DAG-based topology for scalable agent orchestration
- **Generative Agents** — Memory stream architecture for persona persistence
- **AgentVerse** — Dynamic expert recruitment for the game's team composition mechanic

### 5. Experimental Approach
1. **Phase 1**: Replicate MAST failure analysis on existing MAS traces
2. **Phase 2**: Build a prototype "Factorio-like" interface for configuring agent pipelines
3. **Phase 3**: Test LLM-based failure diagnosis using MAST taxonomy
4. **Phase 4**: Evaluate whether player-configured pipelines outperform pre-configured ones
5. **Phase 5**: Scale to 100+ agents and measure emergent failure patterns
