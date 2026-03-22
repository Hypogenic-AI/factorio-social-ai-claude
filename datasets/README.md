# Datasets for Factorio Social Ecosystem Research

Datasets used for studying multi-agent LLM system failures, collaboration patterns, and diagnostic frameworks.

## 1. MAST-Data (Primary Dataset)

**Source:** https://huggingface.co/datasets/mcemri/MAST-Data
**Paper:** "Why Do Multi-Agent LLM Systems Fail?" (NeurIPS 2025) - https://arxiv.org/abs/2503.13657
**GitHub:** https://github.com/multi-agent-systems-failure-taxonomy/MAST
**Status:** Downloaded (local)

The Multi-Agent System Failure Taxonomy (MAST) dataset contains 1242 LLM-annotated traces and 19 human-labelled traces across 7 MAS frameworks.

### Files
- `mast_data/MAD_full_dataset.json` (13MB) - 1242 traces with MAST annotations
- `mast_data/MAD_human_labelled_dataset.json` (509KB) - 19 human-labelled traces

### Coverage
| Dimension | Values |
|-----------|--------|
| MAS Frameworks | ChatDev (130), MetaGPT (230), OpenManus (30), Magentic (195), AG2 (597), AppWorld (30), HyperAgent (30) |
| Benchmarks | ProgramDev (390), GAIA (195), GSM (223), Test-C (30), SWE-Bench-Lite (30), MMLU (168), Olympiad (206) |
| LLMs | GPT-4o (919), Claude (323) |

### MAST Taxonomy (14 Failure Modes in 3 Categories)

**Category 1: Specification & Constraint Issues**
- 1.1 Poor task constraint compliance (29.5%)
- 1.2 Inconsistency between reasoning and action (0.8%)
- 1.3 Undetected conversation ambiguities and contradictions (36.3%)
- 1.4 Fail to elicit clarification between agents (5.7%)
- 1.5 Unaware of stopping conditions (27.9%)

**Category 2: Inter-Agent Coordination Issues**
- 2.1 Unbatched repetitive execution (4.0%)
- 2.2 Step repetition (24.4%)
- 2.3 Backtracking interruption (18.0%)
- 2.4 Conversation reset (3.2%)
- 2.5 Derailment from task
- 2.6 Disobey role specification (39.9%)

**Category 3: Verification & Agreement Issues**
- 3.1 Disagreement induced inaction (16.7%)
- 3.2 Withholding relevant information (17.4%)
- 3.3 Ignoring suggestions from agents (22.8%)

### Download Instructions
```python
from datasets import load_dataset

# Load full LLM-annotated dataset
ds_full = load_dataset('mcemri/MAST-Data', data_files='MAD_full_dataset.json', split='train')

# Load human-labelled dataset
ds_human = load_dataset('mcemri/MAST-Data', data_files='MAD_human_labelled_dataset.json', split='train')
```

---

## 2. MultiAgentBench (MARBLE)

**Source:** https://github.com/ulab-uiuc/MARBLE
**Paper:** "MultiAgentBench: Evaluating the Collaboration and Competition of LLM agents" (ACL 2025) - https://arxiv.org/abs/2503.01935
**Status:** Config files downloaded; full benchmark requires cloning repo

A benchmark for evaluating LLM agent collaboration and competition across diverse scenarios (e.g., Werewolf game). Tests coordination protocols including star, chain, tree, and graph topologies.

### Files
- `multiagentbench/map.json` - Environment map data
- `multiagentbench/map_description.json` - Map descriptions
- `multiagentbench/score.json` - Scoring data
- `multiagentbench/url_prefix.json` - URL configuration

### Full Setup
```bash
git clone https://github.com/ulab-uiuc/MARBLE.git
cd MARBLE
conda create -n marble python=3.10
conda activate marble
poetry install
cp .env.template .env  # Add API keys
```

---

## 3. GAIA Benchmark

**Source:** https://huggingface.co/datasets/gaia-benchmark/GAIA
**Paper:** "GAIA: a benchmark for General AI Assistants" - https://arxiv.org/abs/2311.12983
**Status:** Not downloaded (requires HuggingFace authentication)

450+ non-trivial questions requiring reasoning, web browsing, and tool use. Three difficulty levels. Humans achieve 92% vs GPT-4 at 15%.

### Download Instructions
Requires HuggingFace account and acceptance of dataset terms:
1. Visit https://huggingface.co/datasets/gaia-benchmark/GAIA and accept terms
2. Create a HuggingFace access token
3. Download:
```python
import os
os.environ['HF_TOKEN'] = 'your_token_here'

from datasets import load_dataset
from huggingface_hub import snapshot_download

data_dir = snapshot_download(repo_id="gaia-benchmark/GAIA", repo_type="dataset")
dataset = load_dataset(data_dir, "2023_level1", split="test")
```

---

## 4. ProgramDev / SoftwareDev

**Source:** Embedded within MAST-Data traces (390 traces from ProgramDev benchmark)
**Status:** Available via MAST-Data

ProgramDev contains programming challenges (Tic-Tac-Toe, Chess, Sudoku, etc.) used to evaluate multi-agent software development systems like ChatDev and MetaGPT. The original SoftwareDev dataset (70 tasks from MetaGPT paper) may not be publicly available as a standalone download -- it is referenced in GitHub issues as potentially closed-source.

ProgramDev-v2 extends to 100 problems for comparative MAS analysis. The traces from ProgramDev are already included in the MAST-Data dataset above.

---

## Relevance to Factorio Social Ecosystem

These datasets support the core research questions:

| Dataset | Relevance |
|---------|-----------|
| **MAST-Data** | Primary dataset for understanding how multi-agent systems fail, providing the failure taxonomy that maps to Factorio operator role failures |
| **MultiAgentBench** | Collaboration/competition dynamics between agents -- maps to social operator interactions in the game |
| **GAIA** | General task completion benchmarks for evaluating individual agent capabilities within the ecosystem |
| **ProgramDev** | Software development as a collaborative task -- prototype for Factorio-style assembly line workflows |
