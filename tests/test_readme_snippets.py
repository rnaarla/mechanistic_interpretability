"""Executable documentation tests verifying OpenMech snippets in README.md and Practical Guide."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.ensemble import GradientBoostingClassifier

import openmech as om
from openmech.adapters.rl_adapter import TabularWorldModelAgent
from openmech.features import MatryoshkaSAE, evaluate_feature_dictionary
from openmech.formal import IntervalVerifier, LinearReLUNetwork


def test_readme_ml_gbdt_snippet() -> None:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 5)).astype(np.float32)
    y = ((X[:, 0] > 0.2) & (X[:, 1] < -0.1)).astype(int)

    gbdt = GradientBoostingClassifier(n_estimators=20, max_depth=3, random_state=0).fit(X, y)
    inspector = om.wrap(gbdt, feature_names=["latency_ms", "error_rate", "cpu_noise", "mem_noise", "disk_noise"])
    rules = inspector.adapter.extract_boolean_dnf_rules(top_k=5)
    circuit = inspector.discover_circuit(clean=X[:40], corrupted=X[40:80], top_k_edges=4)
    assert len(rules) >= 1
    assert "sufficiency" in circuit.metrics


def test_readme_dl_pytorch_snippet_and_fused_sdpa() -> None:
    class MiniTransformerBlock(nn.Module):
        def __init__(self, d_model: int = 16) -> None:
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
    circuit = inspector.discover_circuit(clean=clean, corrupted=corrupted, method="eap_ig", steps=6, top_k_edges=4)
    assert "MiniTransformerBlock" in circuit.summary()

    # Verify repaired Fused SDPA / FlashAttention snippet from mechanistic_interpretability_readme.md
    q = torch.randn(2, 16, 4, 8)
    k = torch.randn(2, 16, 4, 8)
    v = torch.randn(2, 16, 4, 8)
    out = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True)
    assert out.transpose(1, 2).shape == (2, 16, 4, 8)


def test_readme_rl_sae_and_formal_snippets() -> None:
    agent = TabularWorldModelAgent.create_demo_goal_misgeneralization_agent()
    inspector = om.wrap(agent, backend="rl")
    planning_report = inspector.adapter.verify_latent_planning(horizon=3)
    misgen_report = inspector.adapter.detect_goal_misgeneralization(
        in_dist_states=agent.sample_in_distribution_states(32),
        shifted_states=agent.sample_shifted_states(32),
    )
    assert planning_report["uses_lookahead_planning"] is True
    assert misgen_report["misgeneralization_detected"] is True

    rng = np.random.default_rng(7)
    activations = rng.normal(size=(128, 16)).astype(np.float32)
    concept_labels = (activations[:, 0] - 0.5 * activations[:, 1] > 0).astype(int)
    sae = MatryoshkaSAE(input_dim=16, dict_size=32, k=6, nested_prefixes=[16, 32]).fit(activations, epochs=15)
    sae_rep = evaluate_feature_dictionary(sae, activations, concept_labels)
    assert "dense_linear_probe_acc" in sae_rep["baselines"]

    W1 = np.array([[1.2, -0.4], [0.5, 0.9]], dtype=np.float32)
    b1 = np.array([0.1, -0.1], dtype=np.float32)
    W2 = np.array([[1.5, -0.8], [-1.0, 1.1]], dtype=np.float32)
    b2 = np.array([0.2, -0.2], dtype=np.float32)
    net = LinearReLUNetwork(weights=[W1, W2], biases=[b1, b2])
    cert = IntervalVerifier(net).verify_robustness(x=np.array([1.0, 0.0], dtype=np.float32), epsilon=0.15, expected_class=0)
    assert cert.certified is True
