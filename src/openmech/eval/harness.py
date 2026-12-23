"""5-Axis Standardized Mechanistic Evaluation Suite.

Evaluates:
  1. Causal Faithfulness (Sufficiency, Necessity, Counterfactual Effect Recovery R^2)
  2. Minimality & Completeness (Area under the Sparsity-Sufficiency Pareto Frontier)
  3. Dictionary Identifiability & Seed Stability (Hungarian Optimal Cosine Matching)
  4. Baseline Calibration (Advantage over Dense Linear Probes and Random Subspace controls)
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np


def counterfactual_effect_r2(true_effects: np.ndarray, predicted_effects: np.ndarray) -> float:
    """Coefficient of determination R^2 between exact intervention deltas and circuit-predicted deltas."""
    y_true = np.asarray(true_effects, dtype=np.float64).ravel()
    y_pred = np.asarray(predicted_effects, dtype=np.float64).ravel()
    ss_tot = float(np.sum(np.square(y_true - np.mean(y_true)))) + 1e-12
    ss_res = float(np.sum(np.square(y_true - y_pred)))
    return float(1.0 - ss_res / ss_tot)


def cross_seed_feature_stability(W_dec_a: np.ndarray, W_dec_b: np.ndarray) -> float:
    """Compute Hungarian optimal bipartite cosine alignment between two learned dictionaries.

    Returns mean matched cosine similarity in [0, 1]; >0.80 indicates high dictionary identifiability.
    """
    A = np.asarray(W_dec_a, dtype=np.float64)
    B = np.asarray(W_dec_b, dtype=np.float64)
    A = A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-12)
    B = B / (np.linalg.norm(B, axis=1, keepdims=True) + 1e-12)
    sim = np.abs(A @ B.T)  # (M_a, M_b)

    try:
        from scipy.optimize import linear_sum_assignment

        row_ind, col_ind = linear_sum_assignment(-sim)
        return float(np.mean(sim[row_ind, col_ind]))
    except ImportError:
        # Greedy bipartite fallback if scipy is absent
        return float(np.mean(np.max(sim, axis=1)))


def sparsity_faithfulness_pareto(
    inspector: Any,
    clean: Any,
    corrupted: Any,
    k_grid: list[int] | None = None,
    metric: Callable[[Any], Any] | None = None,
) -> dict[str, Any]:
    """Sweep circuit edge budgets `k_grid` to map the Sparsity-Sufficiency Pareto frontier & AUC."""
    base_circuit = inspector.discover_circuit(
        clean=clean,
        corrupted=corrupted,
        metric=metric,
        top_k_edges=1,
        auto_baselines=False,
    )
    max_edges = max(1, len(base_circuit.full_graph.edges))
    if k_grid is None:
        raw_grid = sorted({1, max(1, max_edges // 4), max(1, max_edges // 2), max_edges})
        k_grid = raw_grid

    frontier: list[dict[str, float]] = []
    for k in k_grid:
        circ = inspector.discover_circuit(
            clean=clean,
            corrupted=corrupted,
            metric=metric,
            top_k_edges=k,
            auto_baselines=False,
        )
        frontier.append(
            {
                "k_edges": float(k),
                "edge_sparsity": float(circ.edge_sparsity),
                "sufficiency": float(circ.metrics.get("sufficiency", 0.0)),
                "necessity": float(circ.metrics.get("necessity", 0.0)),
            }
        )

    # Sort by fraction of edges retained (1 - sparsity) ascending and integrate sufficiency via trapezoid rule
    frontier_sorted = sorted(frontier, key=lambda item: 1.0 - item["edge_sparsity"])
    xs = np.array([1.0 - pt["edge_sparsity"] for pt in frontier_sorted], dtype=np.float64)
    ys = np.array([np.clip(pt["sufficiency"], 0.0, 1.0) for pt in frontier_sorted], dtype=np.float64)
    if len(xs) >= 2 and (xs[-1] - xs[0]) > 1e-8:
        area = float(np.sum(0.5 * (ys[1:] + ys[:-1]) * (xs[1:] - xs[:-1])))
        auc = float(area / (xs[-1] - xs[0]))
    else:
        auc = float(np.mean(ys))

    return {"pareto_auc": auc, "frontier": frontier_sorted}
