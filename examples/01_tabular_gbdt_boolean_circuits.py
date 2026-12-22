"""Example 01: Reverse-Engineering a Scikit-Learn Pipeline + GBDT into Exact Boolean DNF Circuits."""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import openmech as om
from openmech.formal import IntervalVerifier


def main() -> None:
    rng = np.random.default_rng(42)
    # Raw domain features: [credit_score (550..820), debt_to_income (0.05..0.75), zip_noise, click_noise]
    n = 320
    credit = rng.uniform(550, 820, size=(n, 1))
    dti = rng.uniform(0.05, 0.75, size=(n, 1))
    noise = rng.normal(0.0, 1.0, size=(n, 2))
    X = np.hstack([credit, dti, noise]).astype(np.float32)

    # True ground-truth rule: approve iff credit_score > 680 AND debt_to_income < 0.42
    y = ((credit[:, 0] > 680.0) & (dti[:, 0] < 0.42)).astype(int)

    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("gbdt", GradientBoostingClassifier(n_estimators=18, max_depth=3, random_state=42)),
    ])
    pipe.fit(X, y)

    inspector = om.wrap(
        pipe,
        feature_names=["credit_score", "debt_to_income", "zip_noise", "click_noise"],
    )

    circuit = inspector.discover_circuit(
        clean=X[y == 1][:32],
        corrupted=X[y == 0][:32],
        top_k_edges=4,
    )
    print(circuit.summary())
    print("\nTop Compiled Raw-Unit Boolean DNF Clauses:")
    for clause in circuit.rules[:3]:
        print(" ", clause)

    # Formal interval verification on the first boosting tree
    first_tree = pipe.named_steps["gbdt"].estimators_[0, 0]
    x_scaled = pipe.named_steps["scaler"].transform(X[:1])
    tree_cert = IntervalVerifier.verify_decision_tree_robustness(first_tree, x_scaled[0], epsilon=0.05)
    print("\nFirst Tree Formal Hyper-Rectangle Certificate:", tree_cert)


if __name__ == "__main__":
    main()
