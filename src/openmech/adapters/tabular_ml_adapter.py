"""Classical & Tabular ML Mechanistic Adapter (GBDTs, Random Forests, Decision Trees, Pipelines, GLMs).

Compiles tree ensembles into simplified Boolean DNF rule circuits, extracts parent-child split
interaction graphs, tracks longitudinal boosting waves, and inverts preprocessing pipelines.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from typing import Any

import numpy as np

from openmech.adapters.base import BaseAdapter
from openmech.core.cache import ActivationCache
from openmech.core.hooks import InterventionSpec, apply_intervention_numpy
from openmech.core.ir import Circuit, ComputationGraph, Edge, Node
from openmech.core.metrics import default_scalar_metric


class TabularMLAdapter(BaseAdapter):
    """Zero-rewrite mechanistic adapter for Scikit-Learn / Tree-Ensemble / GLM estimators."""

    paradigm = "ml"

    def __init__(self, model: Any, feature_names: list[str] | None = None) -> None:
        self.raw_model = model
        self.scaler, self.estimator = self._unwrap_pipeline(model)
        self.model_name = type(self.estimator).__name__
        self.n_features = int(getattr(self.estimator, "n_features_in_", 0))
        if feature_names is not None:
            self.feature_names = list(feature_names)
            if self.n_features == 0:
                self.n_features = len(self.feature_names)
        else:
            self.feature_names = [f"x_{i}" for i in range(self.n_features)]
        self._trees = self._extract_sklearn_trees(self.estimator)

    @staticmethod
    def _unwrap_pipeline(model: Any) -> tuple[Any | None, Any]:
        if hasattr(model, "steps") and isinstance(model.steps, list) and len(model.steps) >= 1:
            estimator = model.steps[-1][1]
            scaler = model.steps[0][1] if len(model.steps) == 2 and hasattr(model.steps[0][1], "mean_") else None
            return scaler, estimator
        return None, model

    @staticmethod
    def _extract_sklearn_trees(estimator: Any) -> list[tuple[Any, float]]:
        """Return list of (tree_struct, weight) across single trees, forests, and GBDTs."""
        lr = float(getattr(estimator, "learning_rate", 1.0))
        if hasattr(estimator, "tree_"):
            return [(estimator.tree_, 1.0)]
        if hasattr(estimator, "estimators_"):
            ests = estimator.estimators_
            trees: list[tuple[Any, float]] = []
            if isinstance(ests, np.ndarray):
                flat_ests = ests.ravel().tolist()
                is_boosting = hasattr(estimator, "learning_rate")
                weight = lr if is_boosting else (1.0 / max(1, len(flat_ests)))
                for sub in flat_ests:
                    if hasattr(sub, "tree_"):
                        trees.append((sub.tree_, weight))
            elif isinstance(ests, list):
                weight = 1.0 / max(1, len(ests))
                for sub in ests:
                    if hasattr(sub, "tree_"):
                        trees.append((sub.tree_, weight))
            return trees
        return []

    def _invert_threshold(self, feat_idx: int, threshold: float) -> float:
        """Invert StandardScaler normalization so Boolean rules read in raw domain units."""
        if self.scaler is not None and hasattr(self.scaler, "scale_") and hasattr(self.scaler, "mean_"):
            return float(threshold * self.scaler.scale_[feat_idx] + self.scaler.mean_[feat_idx])
        return float(threshold)

    def list_nodes(self) -> list[Node]:
        nodes: list[Node] = []
        for i, fname in enumerate(self.feature_names):
            nodes.append(Node(id=f"feature.{fname}", name=fname, node_type="input", layer=0, metadata={"index": i}))
        for t_idx, _ in enumerate(self._trees):
            nodes.append(
                Node(
                    id=f"tree.{t_idx}",
                    name=f"Tree_{t_idx}",
                    node_type="feature_split",
                    layer=1,
                    metadata={"tree_index": t_idx},
                )
            )
        if not self._trees and hasattr(self.estimator, "coef_"):
            nodes.append(Node(id="linear.weights", name="LinearWeights", node_type="linear", layer=1))
        nodes.append(Node(id="output", name="ModelOutput", node_type="output", layer=2))
        return nodes

    def _predict_scores(self, X: np.ndarray) -> np.ndarray:
        if hasattr(self.raw_model, "decision_function"):
            scores = self.raw_model.decision_function(X)
            return np.asarray(scores, dtype=np.float32)
        if hasattr(self.raw_model, "predict_proba"):
            probs = self.raw_model.predict_proba(X)
            return np.asarray(probs, dtype=np.float32)
        return np.asarray(self.raw_model.predict(X), dtype=np.float32)

    def trace(
        self,
        inputs: Any,
        interventions: list[InterventionSpec] | None = None,
        quantize_bits: int | None = None,
    ) -> tuple[np.ndarray, ActivationCache]:
        X = np.asarray(inputs, dtype=np.float32).copy()
        if X.ndim == 1:
            X = X[None, :]
        if self.n_features == 0:
            self.n_features = X.shape[1]
            self.feature_names = [f"x_{i}" for i in range(self.n_features)]

        spec_map: dict[str, list[InterventionSpec]] = defaultdict(list)
        for spec in interventions or []:
            spec_map[spec.node_id].append(spec)

        cache = ActivationCache(quantize_bits=quantize_bits)

        # 1. Apply feature-level interventions before passing through trees/pipeline
        for i, fname in enumerate(self.feature_names):
            nid = f"feature.{fname}"
            col = X[:, i : i + 1]
            for spec in spec_map.get(nid, []):
                col = apply_intervention_numpy(col, spec)
            X[:, i : i + 1] = col
            cache.store(nid, col)

        X_internal = self.scaler.transform(X) if self.scaler is not None else X

        # 2. Trace individual tree leaf contributions & cumulative boosting waves
        if self._trees:
            init_score = 0.0
            tree_contribs: list[np.ndarray] = []
            for t_idx, (tree_struct, weight) in enumerate(self._trees):
                nid = f"tree.{t_idx}"
                leaf_ids = tree_struct.apply(X_internal.astype(np.float32))
                raw_vals = tree_struct.value[leaf_ids]
                # Collapse singleton output dims while keeping class logits if multi-output
                if raw_vals.ndim == 3 and raw_vals.shape[1] == 1:
                    raw_vals = raw_vals[:, 0, :]
                if raw_vals.ndim == 2 and raw_vals.shape[1] == 1:
                    raw_vals = raw_vals[:, 0]
                contrib = (raw_vals * weight).astype(np.float32)
                if contrib.ndim == 1:
                    contrib = contrib[:, None]
                for spec in spec_map.get(nid, []):
                    contrib = apply_intervention_numpy(contrib, spec)
                cache.store(nid, contrib)
                tree_contribs.append(contrib)

            # If no tree-level interventions occurred, return exact estimator score; else intervened sum
            has_tree_interventions = any(k.startswith("tree.") for k in spec_map)
            if has_tree_interventions:
                baseline_raw = self._predict_scores(X)
                if baseline_raw.ndim == 1:
                    baseline_raw = baseline_raw[:, None]
                unintervened_sum = np.zeros_like(tree_contribs[0])
                for tree_struct, weight in self._trees:
                    lids = tree_struct.apply(X_internal.astype(np.float32))
                    rv = tree_struct.value[lids]
                    if rv.ndim == 3 and rv.shape[1] == 1:
                        rv = rv[:, 0, :]
                    if rv.ndim == 2 and rv.shape[1] == 1:
                        rv = rv[:, 0]
                    c = (rv * weight).astype(np.float32)
                    if c.ndim == 1:
                        c = c[:, None]
                    unintervened_sum += c
                if unintervened_sum.shape == baseline_raw.shape:
                    init_offset = baseline_raw - unintervened_sum
                else:
                    init_offset = np.array(init_score, dtype=np.float32)
                out = init_offset + sum(tree_contribs)
            else:
                out = self._predict_scores(X)
        else:
            if hasattr(self.estimator, "coef_"):
                coef = np.asarray(self.estimator.coef_, dtype=np.float32)
                linear_terms = X_internal * coef.reshape(1, -1)[:, : X_internal.shape[1]]
                for spec in spec_map.get("linear.weights", []):
                    linear_terms = apply_intervention_numpy(linear_terms, spec)
                cache.store("linear.weights", linear_terms)
                if "linear.weights" in spec_map:
                    intercept = float(np.asarray(getattr(self.estimator, "intercept_", 0.0)).ravel()[0])
                    out = np.sum(linear_terms, axis=-1) + intercept
                else:
                    out = self._predict_scores(X)
            else:
                out = self._predict_scores(X)

        for spec in spec_map.get("output", []):
            out = apply_intervention_numpy(out, spec)
        cache.store("output", out)
        return out, cache

    def extract_boolean_dnf_rules(self, top_k: int = 8) -> list[str]:
        """Compile decision trees into simplified Boolean DNF rules with dead-interval pruning."""
        if not self._trees:
            if hasattr(self.estimator, "coef_"):
                coef = np.asarray(self.estimator.coef_, dtype=np.float32).ravel()
                terms = [f"({w:+.3f} * {self.feature_names[i]})" for i, w in enumerate(coef)]
                return [" + ".join(terms)]
            return []

        compiled_clauses: list[tuple[float, str]] = []

        for t_idx, (tree, weight) in enumerate(self._trees):
            left = tree.children_left
            right = tree.children_right
            feat = tree.feature
            thresh = tree.threshold
            values = tree.value

            # DFS stack: (node_id, lower_bounds_dict, upper_bounds_dict)
            stack: list[tuple[int, dict[int, float], dict[int, float]]] = [(0, {}, {})]
            while stack:
                nid, lowers, uppers = stack.pop()
                if left[nid] == right[nid]:  # Leaf node
                    # Check interval satisfiability (dead-branch pruning)
                    feasible = True
                    for f_i in set(lowers) & set(uppers):
                        if lowers[f_i] >= uppers[f_i]:
                            feasible = False
                            break
                    if not feasible:
                        continue

                    raw_leaf = values[nid].ravel()
                    score = float(raw_leaf[-1] - raw_leaf[0]) * weight if raw_leaf.size >= 2 else float(raw_leaf[0]) * weight
                    literals: list[str] = []
                    for f_i in sorted(set(lowers) | set(uppers)):
                        fname = self.feature_names[f_i] if f_i < len(self.feature_names) else f"x_{f_i}"
                        lo = lowers.get(f_i)
                        hi = uppers.get(f_i)
                        if lo is not None and hi is not None:
                            literals.append(f"({lo:.3f} < {fname} <= {hi:.3f})")
                        elif lo is not None:
                            literals.append(f"({fname} > {lo:.3f})")
                        elif hi is not None:
                            literals.append(f"({fname} <= {hi:.3f})")
                    cond_str = " AND ".join(literals) if literals else "TRUE"
                    compiled_clauses.append((abs(score), f"[Tree {t_idx} | delta={score:+.4f}] IF {cond_str}"))
                else:
                    f_i = int(feat[nid])
                    raw_t = self._invert_threshold(f_i, float(thresh[nid]))
                    # Left branch: feature <= raw_t
                    up_left = dict(uppers)
                    up_left[f_i] = min(up_left[f_i], raw_t) if f_i in up_left else raw_t
                    stack.append((int(left[nid]), dict(lowers), up_left))
                    # Right branch: feature > raw_t
                    lo_right = dict(lowers)
                    lo_right[f_i] = max(lo_right[f_i], raw_t) if f_i in lo_right else raw_t
                    stack.append((int(right[nid]), lo_right, dict(uppers)))

        compiled_clauses.sort(key=lambda item: item[0], reverse=True)
        return [clause for _, clause in compiled_clauses[:top_k]]

    def extract_split_interaction_scores(self) -> dict[tuple[int, int], float]:
        """Extract exact parent->child split conjunctive interaction strengths across all trees."""
        interactions: dict[tuple[int, int], float] = defaultdict(float)
        for tree, weight in self._trees:
            left = tree.children_left
            right = tree.children_right
            feat = tree.feature
            imp = getattr(tree, "impurity", None)
            n_samples = getattr(tree, "n_node_samples", None)

            for nid in range(tree.node_count):
                if left[nid] == right[nid]:
                    continue
                parent_f = int(feat[nid])
                gain = float(weight)
                if imp is not None and n_samples is not None:
                    gain *= float(imp[nid]) * float(n_samples[nid]) / max(1.0, float(n_samples[0]))
                for child in (int(left[nid]), int(right[nid])):
                    if left[child] != right[child]:
                        child_f = int(feat[child])
                        if parent_f != child_f:
                            pair = (min(parent_f, child_f), max(parent_f, child_f))
                            interactions[pair] += gain
        return dict(interactions)

    def longitudinal_boosting_waves(self, X: np.ndarray, num_waves: int = 4) -> list[dict[str, float]]:
        """Decompose boosting iterations into temporal waves to separate main effects from residual patches."""
        if not self._trees:
            return []
        _, cache = self.trace(X)
        n_trees = len(self._trees)
        wave_size = max(1, (n_trees + num_waves - 1) // num_waves)
        waves: list[dict[str, float]] = []
        for w in range(0, n_trees, wave_size):
            end = min(n_trees, w + wave_size)
            wave_sum = sum(cache[f"tree.{t}"] for t in range(w, end))
            waves.append(
                {
                    "tree_start": float(w),
                    "tree_end": float(end - 1),
                    "l2_contribution": float(np.sqrt(np.mean(np.square(wave_sum)))),
                    "variance": float(np.var(wave_sum)),
                }
            )
        return waves

    def discover_circuit(
        self,
        clean: Any,
        corrupted: Any,
        metric: Callable[[Any], Any] | None = None,
        method: str = "auto",
        top_k_edges: int = 6,
        auto_baselines: bool = True,
        **kwargs: Any,
    ) -> Circuit:
        metric_fn = metric or default_scalar_metric
        X_clean = np.asarray(clean, dtype=np.float32)
        X_corr = np.asarray(corrupted, dtype=np.float32)
        n = min(len(X_clean), len(X_corr))
        X_clean, X_corr = X_clean[:n], X_corr[:n]

        clean_out, clean_cache = self.trace(X_clean)
        corr_out, _ = self.trace(X_corr)
        clean_score = float(metric_fn(clean_out))
        corr_score = float(metric_fn(corr_out))
        denom = clean_score - corr_score if abs(clean_score - corr_score) > 1e-8 else 1.0

        full_graph = ComputationGraph(paradigm=self.paradigm)
        for i, fname in enumerate(self.feature_names):
            full_graph.add_node(Node(id=f"feature.{fname}", name=fname, node_type="input", layer=0, metadata={"index": i}))
        full_graph.add_node(Node(id="ensemble.rules", name="BooleanRuleEnsemble", node_type="feature_split", layer=1))
        full_graph.add_node(Node(id="output", name="ModelOutput", node_type="output", layer=2))

        # Causal feature patching: patch each feature from clean into corrupted
        feature_effects: dict[int, float] = {}
        for i, fname in enumerate(self.feature_names):
            nid = f"feature.{fname}"
            patched_out, _ = self.trace(
                X_corr,
                interventions=[InterventionSpec(node_id=nid, mode="patch", value=clean_cache[nid])],
            )
            effect = float(metric_fn(patched_out)) - corr_score
            feature_effects[i] = effect
            full_graph.nodes[nid].importance = abs(effect)
            full_graph.add_edge(Edge(source=nid, target="ensemble.rules", weight=effect, edge_type="feature_patch"))

        # Add top conjunctive split interactions as feature-to-feature structural edges
        for (fi, fj), strength in self.extract_split_interaction_scores().items():
            if fi < len(self.feature_names) and fj < len(self.feature_names) and strength > 0:
                full_graph.add_edge(
                    Edge(
                        source=f"feature.{self.feature_names[fi]}",
                        target=f"feature.{self.feature_names[fj]}",
                        weight=float(strength),
                        edge_type="split_conjunction",
                    )
                )

        full_graph.add_edge(
            Edge(
                source="ensemble.rules",
                target="output",
                weight=float(clean_score - corr_score),
                edge_type="ensemble_aggregation",
            )
        )

        pruned = full_graph.prune_top_k(top_k_edges)

        # Compute exact Causal Sufficiency & Necessity of discovered active input features
        active_features = [
            nid for nid in pruned.nodes if nid.startswith("feature.") and any(e.source == nid for e in pruned.edges)
        ]
        if not active_features:
            active_features = [f"feature.{self.feature_names[0]}"]

        suff_specs = [InterventionSpec(node_id=nid, mode="patch", value=clean_cache[nid]) for nid in active_features]
        suff_out, _ = self.trace(X_corr, interventions=suff_specs)
        sufficiency = float(np.clip((float(metric_fn(suff_out)) - corr_score) / denom, 0.0, 1.5))

        nec_specs = [
            InterventionSpec(node_id=nid, mode="patch", value=X_corr[:, self.feature_names.index(nid.split(".", 1)[1]) : self.feature_names.index(nid.split(".", 1)[1]) + 1])
            for nid in active_features
        ]
        nec_out, _ = self.trace(X_clean, interventions=nec_specs)
        necessity = float(np.clip((clean_score - float(metric_fn(nec_out))) / denom, 0.0, 1.5))

        baselines: dict[str, Any] = {}
        if auto_baselines:
            from openmech.features.baselines import compute_representation_baselines

            rng = np.random.default_rng(0)
            rand_feat = f"feature.{self.feature_names[int(rng.integers(0, len(self.feature_names)))]}"
            rand_out, _ = self.trace(
                X_corr,
                interventions=[InterventionSpec(node_id=rand_feat, mode="patch", value=clean_cache[rand_feat])],
            )
            baselines["random_single_feature_sufficiency"] = float((float(metric_fn(rand_out)) - corr_score) / denom)

            rep_mat = np.vstack([X_clean, X_corr])
            rep_labels = np.concatenate([np.ones(n, dtype=int), np.zeros(n, dtype=int)])
            baselines.update(compute_representation_baselines(rep_mat, rep_labels))

        rules = self.extract_boolean_dnf_rules(top_k=6)
        return Circuit(
            graph=pruned,
            full_graph=full_graph,
            paradigm=self.paradigm,
            model_name=self.model_name,
            method="boolean_dnf_feature_patching" if method == "auto" else method,
            metrics={
                "sufficiency": sufficiency,
                "necessity": necessity,
                "clean_metric": clean_score,
                "corrupted_metric": corr_score,
            },
            baselines=baselines,
            rules=rules,
            metadata={"boosting_waves": self.longitudinal_boosting_waves(X_clean)},
        )
