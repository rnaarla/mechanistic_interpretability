# Contributing to OpenMech

Thank you for helping build the universal open-source mechanistic interpretability platform for **Machine Learning (ML)**, **Deep Learning (DL)**, and **Reinforcement Learning (RL)**!

## Core Design Principles

1. **Zero-Rewrite Model Introspection**: Users should never have to rewrite a model class to inspect or intervene on it. New model support belongs in `src/openmech/adapters/`.
2. **No Claim Without a Baseline**: Every feature-learning or circuit-discovery module must support `auto_baselines=True` (comparing against a Dense Linear Probe, PCA, and Random Subspace control).
3. **Cross-Paradigm Unification**: Represent computations using `openmech.core.ir` (`Node`, `Edge`, `ComputationGraph`, `Circuit`) so evaluation, visualization, and MCP agent tools work identically on a GBDT, a Transformer/SSM, or an RL World Model.
4. **Executable Documentation**: Every code snippet in `README.md`, `mechanistic_interpretability_readme.md`, and `examples/` must be tested in CI.

## Local Development Setup

```bash
uv venv .venv --python 3.12
source .venv/bin/activate
uv pip install -e ".[all,dev]"
```

## Running Quality Checks

```bash
# Run lint and formatting checks
ruff check src tests examples

# Run the full multi-paradigm test suite
pytest -v
```

## Adding a New Model Adapter

1. Subclass `BaseAdapter` in `src/openmech/adapters/`.
2. Implement `list_nodes()`, `trace(inputs, interventions=...)`, and `discover_circuit(...)`.
3. Register automatic backend detection in `src/openmech/core/wrapper.py`.
4. Add unit tests covering forward caching, causal intervention/ablation, and faithfulness scoring.

## Pull Request Checklist

- [ ] Tests added and passing (`pytest`)
- [ ] Linter clean (`ruff check`)
- [ ] Docstrings and clickable example references updated
- [ ] Statistical baselines included for any new interpretability algorithm
