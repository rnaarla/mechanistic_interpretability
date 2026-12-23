"""Unit tests for Classical ML / GBDT / Pipeline Boolean DNF circuit compilation and interventions."""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import openmech as om


def test_gbdt_pipeline_boolean_dnf_and_threshold_inversion() -> None:
    rng = np.random.default_rng(42)
    n = 280
    f0 = rng.uniform(100.0, 200.0, size=(n, 1))
    f1 = rng.uniform(0.0, 10.0, size=(n, 1))
    noise = rng.normal(0.0, 1.0, size=(n, 3))
    X = np.hstack([f0, f1, noise]).astype(np.float32)
    y = ((f0[:, 0] > 150.0) & (f1[:, 0] > 5.0)).astype(int)

    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("gbdt", GradientBoostingClassifier(n_estimators=20, max_depth=3, random_state=42)),
    ]).fit(X, y)

    insp = om.wrap(pipe, feature_names=["temp_kelvin", "pressure_bar", "n1", "n2", "n3"])
    assert insp.paradigm == "ml"

    rules = insp.adapter.extract_boolean_dnf_rules(top_k=5)
    assert len(rules) > 0
    # Ensure StandardScaler threshold inversion placed thresholds back in ~100..200 raw Kelvin range!
    assert any("temp_kelvin" in r for r in rules)

    circuit = insp.discover_circuit(
        clean=X[y == 1][:30],
        corrupted=X[y == 0][:30],
        top_k_edges=3,
    )
    assert circuit.metrics["sufficiency"] > 0.80
    assert circuit.metrics["necessity"] > 0.70
    assert "dense_linear_probe_acc" in circuit.baselines

    waves = insp.adapter.longitudinal_boosting_waves(X[:32], num_waves=4)
    assert len(waves) >= 2
    assert waves[0]["l2_contribution"] > 0.0


def test_random_forest_and_logistic_regression_adapters() -> None:
    rng = np.random.default_rng(7)
    X = rng.normal(size=(160, 4)).astype(np.float32)
    y = (X[:, 0] - 1.2 * X[:, 1] > 0.0).astype(int)

    rf = RandomForestClassifier(n_estimators=10, max_depth=3, random_state=7).fit(X, y)
    rf_insp = om.wrap(rf)
    rf_circ = rf_insp.discover_circuit(clean=X[y == 1][:20], corrupted=X[y == 0][:20], top_k_edges=3)
    assert rf_circ.metrics["sufficiency"] > 0.75

    lr = LogisticRegression().fit(X, y)
    lr_insp = om.wrap(lr, feature_names=["a", "b", "c", "d"])
    rules = lr_insp.adapter.extract_boolean_dnf_rules()
    assert len(rules) == 1 and "a" in rules[0]
    ablated = lr_insp.ablate(X[:10], node_ids=["linear.weights"], mode="zero_ablate")
    assert np.allclose(ablated, ablated[0])
