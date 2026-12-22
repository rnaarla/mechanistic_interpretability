"""Unit tests for LEACE/CAA control, 5-axis evaluation harness, learning dynamics, and formal IBP bounds."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from sklearn.tree import DecisionTreeClassifier

import openmech as om
from openmech.control import ContrastiveActivationAddition, LEACEEraser, SubspaceBottleneckSteerer
from openmech.dynamics import (
    CheckpointTrajectoryAnalyzer,
    effective_rank,
    estimate_empirical_llc,
    linear_cka,
)
from openmech.eval import (
    counterfactual_effect_r2,
    cross_seed_feature_stability,
    sparsity_faithfulness_pareto,
)
from openmech.formal import IntervalVerifier, LinearReLUNetwork


def test_leace_provably_zeroes_linear_concept_covariance() -> None:
    rng = np.random.default_rng(10)
    z = rng.integers(0, 2, size=200)
    X = rng.normal(size=(200, 8)).astype(np.float32)
    X[:, 0] += 2.5 * z
    X[:, 1] -= 1.7 * z

    eraser = LEACEEraser().fit(X, z)
    assert eraser.max_covariance_leakage(X, z) > 0.5
    X_erased = eraser.transform(X)
    assert eraser.max_covariance_leakage(X_erased, z) < 1e-4

    # Check CAA & SubspaceBottleneckSteerer produce valid InterventionSpecs
    caa = ContrastiveActivationAddition().fit(X[z == 1], X[z == 0])
    spec_caa = caa.to_intervention("layer1", scale=1.5)
    assert spec_caa.mode == "add_vector"

    sbs = SubspaceBottleneckSteerer(subspace_dim=3).fit(X)
    spec_sbs = sbs.to_intervention("ssm_mixer", scale=2.5)
    assert spec_sbs.mode == "scale_subspace" and spec_sbs.subspace is not None
    assert spec_sbs.subspace.shape == (3, 8)


def test_evaluation_harness_and_audit_report() -> None:
    y_true = np.array([1.0, 2.0, 3.0, 4.0])
    y_pred = np.array([1.05, 1.95, 3.02, 3.98])
    assert counterfactual_effect_r2(y_true, y_pred) > 0.99

    rng = np.random.default_rng(0)
    D = rng.normal(size=(8, 16))
    D /= np.linalg.norm(D, axis=1, keepdims=True)
    perm = rng.permutation(8)
    # Permuted & sign-flipped dictionary must have Hungarian stability ~1.0!
    D_perm = D[perm] * rng.choice([-1.0, 1.0], size=(8, 1))
    assert cross_seed_feature_stability(D, D_perm) > 0.999

    torch.manual_seed(2)
    net = nn.Sequential(nn.Linear(6, 8), nn.ReLU(), nn.Linear(8, 2)).eval()
    insp = om.wrap(net)
    clean = np.ones((24, 6), dtype=np.float32)
    corr = -np.ones((24, 6), dtype=np.float32)
    pareto = sparsity_faithfulness_pareto(insp, clean, corr, k_grid=[1, 3, 6])
    assert 0.0 <= pareto["pareto_auc"] <= 1.05

    concepts = np.array([0, 1] * 12)
    audit = insp.audit(clean=clean, corrupted=corr, sensitive_concepts=concepts)
    assert "Mechanistic Audit Report" in audit["markdown_report"]
    assert len(audit["concept_leakage"]) >= 1


def test_learning_dynamics_cka_rank_and_llc() -> None:
    rng = np.random.default_rng(4)
    A = rng.normal(size=(50, 8))
    # Linear CKA is invariant to isotropic scaling and orthogonal rotation
    Q, _ = np.linalg.qr(rng.normal(size=(8, 8)))
    assert abs(linear_cka(A, 3.0 * (A @ Q)) - 1.0) < 1e-5

    rank1 = np.outer(np.ones(6), np.arange(1, 7, dtype=float))
    full_eye = np.eye(6)
    assert abs(effective_rank(rank1) - 1.0) < 1e-5
    assert abs(effective_rank(full_eye) - 6.0) < 1e-5

    # Quadratic loss in k=3 active dimensions out of 10 has theoretical LLC = k/2 = 1.5
    llc_3 = estimate_empirical_llc(lambda w: float(0.5 * np.sum(w[:3] ** 2)), np.zeros(10), gamma=50.0, num_samples=200)
    llc_8 = estimate_empirical_llc(lambda w: float(0.5 * np.sum(w[:8] ** 2)), np.zeros(10), gamma=50.0, num_samples=200)
    assert llc_8 > llc_3

    analyzer = CheckpointTrajectoryAnalyzer()
    R0 = rng.normal(size=(40, 6))
    R1 = rng.normal(size=(40, 6))
    analyzer.record(10, R0, weight_matrix=full_eye)
    analyzer.record(20, 0.98 * R0 + 0.02 * R1, weight_matrix=full_eye)
    analyzer.record(30, R1, weight_matrix=rank1)
    res = analyzer.analyze()
    assert res["detected_phase_transition_step"] == 30


def test_formal_interval_bound_propagation_soundness() -> None:
    torch.manual_seed(9)
    seq = nn.Sequential(nn.Linear(4, 6), nn.ReLU(), nn.Linear(6, 3)).eval()
    pnet = LinearReLUNetwork.from_pytorch_sequential(seq)
    verifier = IntervalVerifier(pnet)

    x0 = np.array([1.2, -0.8, 0.5, 0.3], dtype=np.float32)
    eps = 0.08
    cert = verifier.verify_robustness(x0, epsilon=eps)

    # Monte-Carlo soundness check: 500 random points inside L_inf ball must strictly stay within [lo, hi]
    rng = np.random.default_rng(9)
    samples = x0 + rng.uniform(-eps, eps, size=(500, 4)).astype(np.float32)
    outs = pnet.forward(samples)
    assert np.all(outs >= cert.lower_bounds - 1e-5)
    assert np.all(outs <= cert.upper_bounds + 1e-5)
    if cert.certified:
        assert np.all(np.argmax(outs, axis=-1) == cert.expected_class)

    # Exact Decision Tree Hyper-Rectangle verification
    X_tree = np.array([[-1.0, -1.0], [-0.8, -0.9], [1.0, 1.0], [0.9, 1.1]], dtype=np.float32)
    y_tree = np.array([0, 0, 1, 1])
    clf = DecisionTreeClassifier(random_state=0).fit(X_tree, y_tree)
    t_safe = IntervalVerifier.verify_decision_tree_robustness(clf, np.array([1.0, 1.0]), epsilon=0.1)
    t_unsafe = IntervalVerifier.verify_decision_tree_robustness(clf, np.array([0.05, 0.05]), epsilon=0.5)
    assert t_safe["certified_invariant"] is True
    assert t_unsafe["certified_invariant"] is False
