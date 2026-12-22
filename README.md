# OpenMech: Universal Mechanistic Interpretability for ML, DL & RL

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-brightgreen.svg)](pyproject.toml)
[![Paradigms: ML | DL | RL](https://img.shields.io/badge/Paradigms-Classical%20ML%20%7C%20Deep%20Learning%20%7C%20RL-purple.svg)](#universal-3-line-api)
[![MCP Ready](https://img.shields.io/badge/Agentic-MCP%20Server-orange.svg)](#agentic-reverse-engineering-via-mcp)

**OpenMech (`openmech`)** is an open-source mechanistic interpretability engine built to **reverse-engineer, causally verify, steer, and formally audit any Machine Learning (ML), Deep Learning (DL), or Reinforcement Learning (RL) model** through a single unified computation-graph Intermediate Representation (IR).

> Looking for the standalone educational primer? See [Mechanistic Interpretability: A Practical Guide](mechanistic_interpretability_readme.md).

---

## Why OpenMech?

Existing interpretability tools are siloed by **paradigm** (95% focus solely on GPT-style LLMs) and **methodology** (visualizations without causal faithfulness checks or statistical baselines). OpenMech unifies the full reverse-engineering stack:

| Capability Pillar | What OpenMech Ships Out of the Box |
| :--- | :--- |
| **1. Zero-Rewrite Universal Adapters** | **Classical ML** (`DecisionTree`, `RandomForest`, `GradientBoosting`, `Pipeline`, linear/GLM estimators compiled into exact Boolean DNF rule circuits & split-interaction graphs), **Deep Learning** (arbitrary PyTorch `nn.Module` — Transformers, MoE routers, State-Space / recurrent $\Delta$-bottlenecks, CNNs, MLPs), **Reinforcement Learning** (Policies $\pi_\theta$, Value nets $V_\phi$, Latent World Models $z_{t+1} = f(z_t, a_t)$, and Goal-Misgeneralization detectors), plus pure **NumPy Callables**. |
| **2. High-Speed Circuit Discovery** | Single/few-backward **Edge Attribution Patching with Integrated Gradients (`EAP-IG`)**, Activation & Path Patching, Boolean tree interval minimization, and **Transcoder Attribution Graphs**. |
| **3. Next-Gen Feature Dictionaries** | **`TopKSAE`**, **`BatchTopKSAE`**, **`JumpReLUSAE`**, and **`MatryoshkaSAE`** (multi-granularity nested feature hierarchies), **`Transcoder`**, **`CrossLayerTranscoder` (CLT)**, and **`Crosscoder`** (joint Base-vs-FineTuned model diffing). |
| **4. Scientific Rigor by Default** | Built-in *"No Claim Without a Baseline"* harness (`auto_baselines=True`): automatically compares every SAE and circuit against **Dense Linear Probes**, **Difference-in-Means**, **PCA**, and **Random Subspace** controls across **Sufficiency, Necessity, Counterfactual $R^2$, Sparsity Pareto AUC, and Cross-Seed Hungarian Stability**. |
| **5. Causal Control, Dynamics & Formal Proofs** | Closed-form **LEACE** concept erasure, **Contrastive Activation Addition (CAA)**, SSM/MLP **Subspace Bottleneck Steering**, **FP8/INT8 Quantized Activation Caching**, longitudinal **Learning Dynamics** (CKA drift, effective rank, empirical Local Learning Coefficient), and **Interval Bound Propagation (IBP)** formal robustness certificates. |
| **6. Interactive Circuit Studio & MCP Server** | Zero-server interactive HTML/SVG **Circuit Studio** exporter, Neuronpedia-compatible **`CircuitCard`** JSON, CLI (`openmech`), and a stdio **Model Context Protocol (MCP) Server** (`openmech mcp`) enabling AI coding agents to autonomously dissect models. |

---

## Installation

```bash
# Core framework (pure NumPy zero-heavy-dependency engine)
pip install -e .

# Full stack with PyTorch DL, Scikit-Learn ML, and Developer Test Tools
pip install -e ".[all,dev]"
```

---

## Universal 3-Line API

Whether you are reverse-engineering a **Gradient Boosted Tree**, a **PyTorch Transformer / SSM / MoE**, or a **Reinforcement Learning World Model**, the workflow is identical:

```python
import openmech as om

# 1. Wrap ANY model without rewriting its class
inspector = om.wrap(model, backend="auto")

# 2. Discover minimal causal circuit + automatic statistical baselines
circuit = inspector.discover_circuit(
    clean=clean_inputs,
    corrupted=counterfactual_inputs,
    method="auto",          # Dispatches EAP-IG (PyTorch), Boolean DNF (Trees), or Trajectory Patching (RL)
    auto_baselines=True,
)

# 3. Verify causal faithfulness & export interactive HTML Circuit Studio
print(circuit.summary())
circuit.save_html("circuit_studio.html")
```

---

## Paradigm Walkthroughs

### A. Classical ML: Compiling GBDTs into Exact Boolean Circuits
```python
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
import openmech as om

rng = np.random.default_rng(0)
X = rng.normal(size=(300, 5))
y = ((X[:, 0] > 0.2) & (X[:, 1] < -0.1)).astype(int)

gbdt = GradientBoostingClassifier(n_estimators=20, max_depth=3, random_state=0).fit(X, y)
inspector = om.wrap(gbdt, feature_names=["latency_ms", "error_rate", "cpu_noise", "mem_noise", "disk_noise"])

rules = inspector.adapter.extract_boolean_dnf_rules(top_k=5)
circuit = inspector.discover_circuit(clean=X[:40], corrupted=X[40:80], top_k_edges=4)
print("Top Boolean Rule:", rules[0])
print("Circuit Sufficiency:", circuit.metrics["sufficiency"])
```

### B. Deep Learning: `EAP-IG` Patching, `MatryoshkaSAE` & `CrossLayerTranscoder`
```python
import torch
import torch.nn as nn
import openmech as om
from openmech.features import MatryoshkaSAE, CrossLayerTranscoder

class MiniTransformerBlock(nn.Module):
    def __init__(self, d_model: int = 16):
        super().__init__()
        self.attn = nn.Linear(d_model, d_model)
        self.mlp_in = nn.Linear(d_model, d_model * 2)
        self.act = nn.GELU()
        self.mlp_out = nn.Linear(d_model * 2, d_model)
        self.head = nn.Linear(d_model, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x + self.attn(x)
        h = h + self.mlp_out(self.act(self.mlp_in(h)))
        return self.head(h)

model = MiniTransformerBlock(d_model=16).eval()
clean = torch.randn(16, 16)
corrupted = torch.randn(16, 16)

inspector = om.wrap(model)
circuit = inspector.discover_circuit(
    clean=clean,
    corrupted=corrupted,
    method="eap_ig",
    steps=10,
    top_k_edges=4,
)
print(circuit.summary())
```

### C. Reinforcement Learning: World-Model Planning Surgery & Goal Misgeneralization
```python
import numpy as np
import openmech as om
from openmech.adapters.rl_adapter import TabularWorldModelAgent

# Agent trained where a proxy coin beacon coincided with the true goal during training
agent = TabularWorldModelAgent.create_demo_goal_misgeneralization_agent()
inspector = om.wrap(agent, backend="rl")

# Test whether internal latent rollouts genuinely plan ahead + detect goal shift
planning_report = inspector.adapter.verify_latent_planning(horizon=3)
misgen_report = inspector.adapter.detect_goal_misgeneralization(
    in_dist_states=agent.sample_in_distribution_states(32),
    shifted_states=agent.sample_shifted_states(32),
)
print("Genuine multi-step planner:", planning_report["uses_lookahead_planning"])
print("Goal misgeneralization alert:", misgen_report["misgeneralization_detected"])
```

---

## Agentic Reverse-Engineering via MCP

OpenMech includes a native **Model Context Protocol (MCP)** stdio server so AI coding agents (Antigravity, Claude Code, Gemini CLI, Cursor) can autonomously inspect graphs, run causal ablations, erase leaked concepts with LEACE, and verify formal bounds:

```bash
# Launch the MCP server over stdio
openmech mcp

# Or run a multi-paradigm terminal demonstration & generate an HTML Circuit Studio
openmech demo --paradigm all --output-html studio_demo.html
```

---

## Repository Structure

```text
src/openmech/
├── core/          # Universal ComputationGraph IR, CircuitCard, QuantizedActivationCache, Hooks
├── adapters/      # Zero-rewrite PyTorch (FX/Hooks + EAP-IG), Tabular/GBDT Boolean DNF, RL World Models, NumPy
├── features/      # TopK / BatchTopK / JumpReLU / Matryoshka SAEs, Transcoders, CLTs, Crosscoders, Baselines
├── circuits/      # EAP-IG, Attribution/Activation Patching, Transcoder Attribution Graphs
├── control/       # LEACE Concept Erasure, Contrastive Activation Addition (CAA), Subspace Bottleneck Steering
├── dynamics/      # Longitudinal Checkpoint Tracker (CKA Drift, Effective Rank, Empirical LLC, Phase Shifts)
├── formal/        # Interval Bound Propagation (IBP) Robustness Verifier for ReLU Nets & Decision Trees
├── eval/          # 5-Axis Faithfulness Suite, Hungarian Feature Stability & Compliance Audit Scorecard
├── viz/           # Self-Contained Interactive HTML/SVG Circuit Studio & Neuronpedia Exporter
└── agent/         # JSON-RPC 2.0 MCP Server for Autonomous Agentic Model Dissection
```

---

## Running Tests & Examples

```bash
pytest -v
ruff check src tests examples

python examples/01_tabular_gbdt_boolean_circuits.py
python examples/02_pytorch_transformer_eap_sae_clt.py
python examples/03_rl_world_model_and_goal_misgeneralization.py
python examples/04_model_diffing_and_leace_erasure.py
```

---

## License

Released under the [MIT License](LICENSE). See [CONTRIBUTING.md](CONTRIBUTING.md) and [SECURITY.md](SECURITY.md) for contribution guidelines and responsible disclosure policies.
