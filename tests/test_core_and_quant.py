"""Unit tests for core ComputationGraph IR, quantized ActivationCache, Welford moments, and hooks."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from openmech.core.cache import ActivationCache, QuantizedActivationBuffer, RunningMoments
from openmech.core.hooks import InterventionSpec, apply_intervention_numpy, apply_intervention_torch
from openmech.core.ir import Circuit, ComputationGraph, Edge, Node
from openmech.core.wrapper import wrap


def test_computation_graph_pruning_and_circuit_card(tmp_path: Path) -> None:
    g = ComputationGraph(paradigm="dl")
    g.add_node(Node(id="in", name="In", node_type="input", layer=0))
    g.add_node(Node(id="h1", name="H1", node_type="mlp", layer=1))
    g.add_node(Node(id="h2", name="H2", node_type="mlp", layer=1))
    g.add_node(Node(id="out", name="Out", node_type="output", layer=2))

    g.add_edge(Edge(source="in", target="h1", weight=0.9))
    g.add_edge(Edge(source="h1", target="out", weight=0.85))
    g.add_edge(Edge(source="in", target="h2", weight=0.02))
    g.add_edge(Edge(source="h2", target="out", weight=-0.01))

    pruned = g.prune_top_k(2)
    assert len(pruned.edges) == 2
    assert "h1" in pruned.nodes
    assert "h2" not in pruned.nodes

    circ = Circuit(
        graph=pruned,
        full_graph=g,
        paradigm="dl",
        model_name="ToyModel",
        method="eap_ig",
        metrics={"sufficiency": 0.96, "necessity": 0.91},
        baselines={"random_circuit_sufficiency": 0.12},
    )
    assert abs(circ.edge_sparsity - 0.5) < 1e-6
    json_path = circ.save_json(tmp_path / "card.json")
    assert json_path.exists()
    assert "ToyModel" in circ.summary()


def test_quantized_activation_cache_and_running_moments() -> None:
    rng = np.random.default_rng(0)
    arr = rng.normal(0.0, 2.5, size=(32, 64)).astype(np.float32)

    q8 = QuantizedActivationBuffer.compress(arr, bits=8)
    deq8 = q8.decompress()
    rel_err = np.linalg.norm(arr - deq8) / np.linalg.norm(arr)
    assert rel_err < 0.015

    cache = ActivationCache(quantize_bits=8)
    cache.store("layer0", arr)
    report = cache.memory_report()
    assert report["compression_ratio"] > 3.2
    np.testing.assert_allclose(cache.mean("layer0"), arr.mean(axis=0), atol=1e-4)

    moments = RunningMoments()
    moments.update(arr[:16])
    moments.update(arr[16:])
    np.testing.assert_allclose(moments.mean, arr.mean(axis=0), atol=1e-5)
    np.testing.assert_allclose(moments.variance, arr.var(axis=0, ddof=1), atol=1e-4)


def test_all_intervention_modes_numpy_and_torch() -> None:
    x_np = np.array([[1.0, 2.0, 3.0], [3.0, 4.0, 5.0]], dtype=np.float32)
    x_t = torch.as_tensor(x_np)

    # 1. Zero ablation on subset index
    s_zero = InterventionSpec(node_id="n", mode="zero_ablate", feature_indices=[1])
    np.testing.assert_allclose(apply_intervention_numpy(x_np, s_zero)[:, 1], 0.0)
    np.testing.assert_allclose(apply_intervention_torch(x_t, s_zero).numpy()[:, 1], 0.0)

    # 2. Mean ablation
    s_mean = InterventionSpec(node_id="n", mode="mean_ablate")
    np.testing.assert_allclose(apply_intervention_numpy(x_np, s_mean)[0], [2.0, 3.0, 4.0])
    np.testing.assert_allclose(apply_intervention_torch(x_t, s_mean).numpy()[0], [2.0, 3.0, 4.0])

    # 3. Additive vector steering
    s_add = InterventionSpec(node_id="n", mode="add_vector", value=np.array([1.0, 0.0, -1.0]), scale=0.5)
    np.testing.assert_allclose(apply_intervention_numpy(x_np, s_add)[0], [1.5, 2.0, 2.5])
    np.testing.assert_allclose(apply_intervention_torch(x_t, s_add).numpy()[0], [1.5, 2.0, 2.5])

    # 4. Subspace bottleneck scaling
    basis = np.array([[1.0, 0.0, 0.0]], dtype=np.float32)
    s_sub = InterventionSpec(node_id="n", mode="scale_subspace", subspace=basis, scale=3.0)
    np.testing.assert_allclose(apply_intervention_numpy(x_np, s_sub)[:, 0], [3.0, 9.0])
    np.testing.assert_allclose(apply_intervention_torch(x_t, s_sub).numpy()[:, 0], [3.0, 9.0])


def test_numpy_callable_adapter() -> None:
    def poly_circuit(x: np.ndarray) -> np.ndarray:
        return (2.5 * x[:, 0:1] - 1.8 * x[:, 1:2] + 0.0 * x[:, 2:3]).astype(np.float32)

    insp = wrap(poly_circuit)
    rng = np.random.default_rng(3)
    clean = rng.uniform(0.5, 1.5, size=(20, 3)).astype(np.float32)
    corr = rng.uniform(-1.5, -0.5, size=(20, 3)).astype(np.float32)
    circ = insp.discover_circuit(clean=clean, corrupted=corr, top_k_edges=2)
    assert circ.metrics["sufficiency"] > 0.95
    assert "input.dim_2" not in circ.graph.nodes
