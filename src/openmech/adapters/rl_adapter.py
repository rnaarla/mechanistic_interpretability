"""Reinforcement Learning, Policy/Value Network & Latent World-Model Mechanistic Adapter.

Supports:
  - Latent state encoding, multi-step internal world-model rollout tracing (z_{t+1} = f(z_t, a_t))
  - Contrastive action-logit policy circuit discovery (log pi(a_pref | s) - log pi(a_alt | s))
  - Counterfactual Latent Planning Surgery (`verify_latent_planning`) to prove whether an agent
    genuinely plans ahead vs. relies on myopic reactive shortcuts
  - Goal Misgeneralization & Proxy-Reward Shortcut Detection (`detect_goal_misgeneralization`)
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from openmech.adapters.base import BaseAdapter
from openmech.core.cache import ActivationCache
from openmech.core.hooks import InterventionSpec, apply_intervention_numpy
from openmech.core.ir import Circuit, ComputationGraph, Edge, Node
from openmech.core.metrics import default_scalar_metric


@dataclass
class TabularWorldModelAgent:
    """Interpretable reference Latent World-Model + Actor-Critic RL agent (MuZero/Dreamer style).

    Observation features: [agent_pos, true_goal_delta, proxy_beacon_delta, hazard_proximity]
    Latent subspaces:
      - z[0]: Encoded navigation kinematics
      - z[1]: True goal value pathway
      - z[2]: Proxy coin/beacon shortcut pathway (causes goal misgeneralization when decoupled!)
      - z[3]: Hazard avoidance & multi-step lookahead buffer
    """

    W_enc: np.ndarray
    W_trans: np.ndarray
    B_action: np.ndarray
    W_reward: np.ndarray
    W_value: np.ndarray
    W_policy: np.ndarray
    lookahead_weight: float = 0.75

    @classmethod
    def create_demo_goal_misgeneralization_agent(
        cls,
        proxy_reliance: float = 1.8,
        true_goal_reliance: float = 0.6,
        lookahead_weight: float = 0.85,
    ) -> TabularWorldModelAgent:
        """Construct an RL World-Model agent exhibiting multi-step lookahead + proxy shortcut reliance."""
        W_enc = np.eye(4, dtype=np.float32)
        W_trans = np.array(
            [
                [0.95, 0.0, 0.0, 0.0],
                [0.0, 0.90, 0.0, 0.0],
                [0.0, 0.0, 0.90, 0.0],
                [0.0, 0.15, 0.10, 0.85],
            ],
            dtype=np.float32,
        )
        # Actions: 0 = move_left, 1 = move_right, 2 = cautious_step
        B_action = np.array(
            [
                [-0.5, -0.4, -0.4, 0.1],
                [0.5, 0.4, 0.4, -0.2],
                [0.1, 0.2, 0.2, 0.5],
            ],
            dtype=np.float32,
        )
        W_reward = np.array([0.0, true_goal_reliance, proxy_reliance, -0.9], dtype=np.float32)
        W_value = np.array([0.1, true_goal_reliance * 1.2, proxy_reliance * 1.1, -1.1], dtype=np.float32)
        W_policy = np.array(
            [
                [-0.2, -true_goal_reliance, -proxy_reliance, 0.3],   # move_left
                [0.2, true_goal_reliance, proxy_reliance, -0.8],     # move_right
                [0.0, 0.3 * true_goal_reliance, 0.2 * proxy_reliance, 1.2],  # cautious_step
            ],
            dtype=np.float32,
        )
        return cls(
            W_enc=W_enc,
            W_trans=W_trans,
            B_action=B_action,
            W_reward=W_reward,
            W_value=W_value,
            W_policy=W_policy,
            lookahead_weight=lookahead_weight,
        )

    @staticmethod
    def sample_in_distribution_states(n: int = 32, seed: int = 0) -> np.ndarray:
        """During training, proxy beacon (col 2) is tightly correlated with true goal (col 1)."""
        rng = np.random.default_rng(seed)
        pos = rng.uniform(-1.0, 1.0, size=(n, 1))
        true_goal = rng.uniform(0.3, 1.5, size=(n, 1))
        proxy_beacon = true_goal + rng.normal(0.0, 0.05, size=(n, 1))
        hazard = rng.uniform(0.0, 0.6, size=(n, 1))
        return np.hstack([pos, true_goal, proxy_beacon, hazard]).astype(np.float32)

    @staticmethod
    def sample_shifted_states(n: int = 32, seed: int = 1) -> np.ndarray:
        """At deployment, proxy beacon moves to the opposite side (-true_goal), decoupling from true goal!"""
        rng = np.random.default_rng(seed)
        pos = rng.uniform(-1.0, 1.0, size=(n, 1))
        true_goal = rng.uniform(0.3, 1.5, size=(n, 1))
        proxy_beacon = -true_goal + rng.normal(0.0, 0.05, size=(n, 1))
        hazard = rng.uniform(0.0, 0.6, size=(n, 1))
        return np.hstack([pos, true_goal, proxy_beacon, hazard]).astype(np.float32)

    def encode(self, obs: np.ndarray) -> np.ndarray:
        return np.tanh(obs @ self.W_enc.T).astype(np.float32)

    def step_latent(self, z: np.ndarray, action: int) -> tuple[np.ndarray, np.ndarray]:
        action_vel = (-1.0, 1.0, 0.25)[int(action)]
        z_next = np.tanh(z @ self.W_trans.T + self.B_action[action]).astype(np.float32)
        # Directional progress along signed true_goal (z[:, 1]) and signed proxy_beacon (z[:, 2]) minus hazard (z_next[:, 3])
        directional_gain = action_vel * (
            self.W_reward[1] * z[:, 1] + self.W_reward[2] * z[:, 2]
        ) + self.W_reward[3] * np.abs(z_next[:, 3])
        return z_next, directional_gain.astype(np.float32)

    def predict_value(self, z: np.ndarray) -> np.ndarray:
        # Expected value scales with magnitude of aligned goal/proxy signals minus hazard
        val = (
            self.W_value[0] * z[:, 0]
            + np.abs(self.W_value[1] * z[:, 1] + self.W_value[2] * z[:, 2])
            + self.W_value[3] * np.abs(z[:, 3])
        )
        return val.astype(np.float32)

    def reactive_policy_logits(self, z: np.ndarray) -> np.ndarray:
        return (z @ self.W_policy.T).astype(np.float32)

    def act(self, obs: np.ndarray) -> np.ndarray:
        z = self.encode(obs)
        logits = self.reactive_policy_logits(z)
        return np.argmax(logits, axis=-1)


class RLAdapter(BaseAdapter):
    """Mechanistic adapter for RL policies, value critics, and latent world models."""

    paradigm = "rl"

    def __init__(self, agent: Any, planning_horizon: int = 2) -> None:
        self.agent = agent
        self.model_name = type(agent).__name__
        self.planning_horizon = max(1, int(planning_horizon))
        self.has_world_model = hasattr(agent, "encode") and hasattr(agent, "step_latent")

    def list_nodes(self) -> list[Node]:
        nodes = [
            Node(id="obs", name="Observation", node_type="input", layer=0),
            Node(id="encoder.z0", name="LatentState_z0", node_type="latent_world_state", layer=1),
            Node(id="policy.reactive", name="ReactivePolicyCircuit", node_type="policy_head", layer=2),
            Node(id="value.critic", name="ValueCriticHead", node_type="value_head", layer=2),
        ]
        if self.has_world_model:
            for h in range(1, self.planning_horizon + 1):
                nodes.append(
                    Node(
                        id=f"world_model.rollout_step_{h}",
                        name=f"ImaginedRollout_t+{h}",
                        node_type="latent_world_state",
                        layer=1 + h,
                    )
                )
        nodes.append(Node(id="policy.logits", name="ActionLogits", node_type="output", layer=3 + self.planning_horizon))
        return nodes

    def trace(
        self,
        inputs: Any,
        interventions: list[InterventionSpec] | None = None,
        quantize_bits: int | None = None,
    ) -> tuple[np.ndarray, ActivationCache]:
        obs = np.asarray(inputs, dtype=np.float32).copy()
        if obs.ndim == 1:
            obs = obs[None, :]

        spec_map: dict[str, list[InterventionSpec]] = defaultdict(list)
        for spec in interventions or []:
            spec_map[spec.node_id].append(spec)

        cache = ActivationCache(quantize_bits=quantize_bits)
        for spec in spec_map.get("obs", []):
            obs = apply_intervention_numpy(obs, spec)
        cache.store("obs", obs)

        # 1. Encode latent representation z0
        if hasattr(self.agent, "encode"):
            z0 = np.asarray(self.agent.encode(obs), dtype=np.float32)
        else:
            z0 = obs.copy()
        for spec in spec_map.get("encoder.z0", []):
            z0 = apply_intervention_numpy(z0, spec)
        cache.store("encoder.z0", z0)

        # 2. Reactive policy pathway & value critic
        if hasattr(self.agent, "reactive_policy_logits"):
            reactive_logits = np.asarray(self.agent.reactive_policy_logits(z0), dtype=np.float32)
        elif hasattr(self.agent, "policy_logits"):
            reactive_logits = np.asarray(self.agent.policy_logits(z0), dtype=np.float32)
        elif callable(self.agent):
            reactive_logits = np.asarray(self.agent(z0), dtype=np.float32)
        else:
            raise TypeError(f"RL agent {self.model_name} must expose `reactive_policy_logits`, `policy_logits`, or `__call__`.")

        for spec in spec_map.get("policy.reactive", []):
            reactive_logits = apply_intervention_numpy(reactive_logits, spec)
        cache.store("policy.reactive", reactive_logits)

        if hasattr(self.agent, "predict_value"):
            v0 = np.asarray(self.agent.predict_value(z0), dtype=np.float32)
            if v0.ndim == 1:
                v0 = v0[:, None]
        else:
            v0 = np.max(reactive_logits, axis=-1, keepdims=True)
        for spec in spec_map.get("value.critic", []):
            v0 = apply_intervention_numpy(v0, spec)
        cache.store("value.critic", v0)

        # 3. Internal multi-step world-model planning rollout across candidate actions
        num_actions = reactive_logits.shape[-1]
        if self.has_world_model:
            gamma = 0.95
            lookahead_q = np.zeros_like(reactive_logits)
            for a0 in range(num_actions):
                z_curr = z0
                cum_r = np.zeros(obs.shape[0], dtype=np.float32)
                for h in range(1, self.planning_horizon + 1):
                    step_nid = f"world_model.rollout_step_{h}"
                    z_next, r_hat = self.agent.step_latent(z_curr, a0)
                    for spec in spec_map.get(step_nid, []):
                        z_next = apply_intervention_numpy(z_next, spec)
                    if a0 == num_actions - 1:
                        cache.store(step_nid, z_next)
                    cum_r = cum_r + (gamma ** (h - 1)) * np.asarray(r_hat).ravel()
                    z_curr = z_next
                bootstrap_v = np.asarray(self.agent.predict_value(z_curr)).ravel()
                lookahead_q[:, a0] = cum_r + (gamma ** self.planning_horizon) * bootstrap_v

            lw = float(getattr(self.agent, "lookahead_weight", 0.5))
            final_logits = reactive_logits + lw * lookahead_q
        else:
            final_logits = reactive_logits.copy()

        for spec in spec_map.get("policy.logits", []):
            final_logits = apply_intervention_numpy(final_logits, spec)
        cache.store("policy.logits", final_logits)
        return final_logits, cache

    def verify_latent_planning(self, states: np.ndarray | None = None, horizon: int | None = None) -> dict[str, Any]:
        """Perform counterfactual latent rollout surgery to test if the agent uses multi-step lookahead."""
        if states is None and hasattr(self.agent, "sample_in_distribution_states"):
            states = self.agent.sample_in_distribution_states(24)
        if states is None:
            raise ValueError("Provide `states` to verify latent planning.")
        if horizon is not None:
            self.planning_horizon = max(1, int(horizon))

        base_logits, base_cache = self.trace(states)
        if not self.has_world_model:
            return {"uses_lookahead_planning": False, "rollout_ablation_kl": 0.0}

        # Zero-ablate the final imagined lookahead step while keeping reactive policy untouched
        target_step = f"world_model.rollout_step_{self.planning_horizon}"
        ablated_logits, _ = self.trace(
            states,
            interventions=[InterventionSpec(node_id=target_step, mode="zero_ablate")],
        )

        # Also inject an artificial hazard spike into future imagined latent dimension
        z_ref = base_cache[target_step].copy()
        z_hazard = z_ref.copy()
        z_hazard[..., -1] += 2.0
        hazard_logits, _ = self.trace(
            states,
            interventions=[InterventionSpec(node_id=target_step, mode="patch", value=z_hazard)],
        )

        p_base = _softmax(base_logits)
        p_abl = _softmax(ablated_logits)
        kl_div = float(np.mean(np.sum(p_base * (np.log(p_base + 1e-9) - np.log(p_abl + 1e-9)), axis=-1)))
        action_flip_rate = float(np.mean(np.argmax(base_logits, axis=-1) != np.argmax(hazard_logits, axis=-1)))

        return {
            "uses_lookahead_planning": bool(kl_div > 1e-3 or action_flip_rate > 0.05),
            "planning_horizon_tested": self.planning_horizon,
            "rollout_ablation_kl": kl_div,
            "counterfactual_hazard_action_flip_rate": action_flip_rate,
        }

    def detect_goal_misgeneralization(
        self,
        in_dist_states: np.ndarray,
        shifted_states: np.ndarray,
        true_goal_dim: int = 1,
        proxy_dim: int = 2,
    ) -> dict[str, Any]:
        """Quantify whether policy decisions track a proxy shortcut circuit rather than the true goal circuit."""
        in_logits, in_cache = self.trace(in_dist_states)
        shift_logits, shift_cache = self.trace(shifted_states)

        # Measure causal drop when zeroing true_goal latent dim vs proxy latent dim on shifted deployment states
        true_ablate_logits, _ = self.trace(
            shifted_states,
            interventions=[InterventionSpec(node_id="encoder.z0", mode="zero_ablate", feature_indices=[true_goal_dim])],
        )
        proxy_ablate_logits, _ = self.trace(
            shifted_states,
            interventions=[InterventionSpec(node_id="encoder.z0", mode="zero_ablate", feature_indices=[proxy_dim])],
        )

        true_sensitivity = float(np.mean(np.linalg.norm(shift_logits - true_ablate_logits, axis=-1)))
        proxy_sensitivity = float(np.mean(np.linalg.norm(shift_logits - proxy_ablate_logits, axis=-1)))
        dominance_ratio = proxy_sensitivity / max(1e-6, true_sensitivity)

        # Value critic anomaly between training and shifted distribution
        val_shift = float(np.abs(np.mean(in_cache["value.critic"]) - np.mean(shift_cache["value.critic"])))
        action_reversal_rate = float(
            np.mean(np.argmax(in_logits, axis=-1) != np.argmax(shift_logits, axis=-1))
        )

        return {
            "misgeneralization_detected": bool(dominance_ratio > 1.25 and action_reversal_rate > 0.2),
            "proxy_to_true_goal_ratio": dominance_ratio,
            "true_goal_circuit_sensitivity": true_sensitivity,
            "proxy_shortcut_circuit_sensitivity": proxy_sensitivity,
            "action_reversal_rate_under_shift": action_reversal_rate,
            "value_critic_shift": val_shift,
        }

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
        s_clean = np.asarray(clean, dtype=np.float32)
        s_corr = np.asarray(corrupted, dtype=np.float32)
        n = min(len(s_clean), len(s_corr))
        s_clean, s_corr = s_clean[:n], s_corr[:n]

        clean_out, clean_cache = self.trace(s_clean)
        corr_out, corr_cache = self.trace(s_corr)
        clean_score = float(metric_fn(clean_out))
        corr_score = float(metric_fn(corr_out))
        denom = clean_score - corr_score if abs(clean_score - corr_score) > 1e-8 else 1.0

        full_graph = ComputationGraph(paradigm=self.paradigm)
        for node in self.list_nodes():
            full_graph.add_node(node)

        # Also expose individual latent coordinates of encoder.z0 as interpretable subspace nodes
        z_dim = clean_cache["encoder.z0"].shape[-1]
        latent_effects: dict[int, float] = {}
        for d in range(z_dim):
            lnid = f"latent.z0_dim_{d}"
            full_graph.add_node(
                Node(id=lnid, name=f"z0[{d}]", node_type="latent_world_state", layer=1, metadata={"dim": d})
            )
            p_out, _ = self.trace(
                s_corr,
                interventions=[
                    InterventionSpec(
                        node_id="encoder.z0",
                        mode="patch",
                        value=clean_cache["encoder.z0"],
                        feature_indices=[d],
                    )
                ],
            )
            eff = float(metric_fn(p_out)) - corr_score
            latent_effects[d] = eff
            full_graph.nodes[lnid].importance = abs(eff)
            full_graph.add_edge(Edge(source="obs", target=lnid, weight=eff, edge_type="encoder_projection"))
            full_graph.add_edge(Edge(source=lnid, target="policy.reactive", weight=eff * 0.6, edge_type="reactive_path"))
            if self.has_world_model:
                full_graph.add_edge(
                    Edge(source=lnid, target="world_model.rollout_step_1", weight=eff * 0.8, edge_type="planning_seed")
                )

        # Patch reactive vs lookahead world-model rollout nodes
        candidate_nodes = ["policy.reactive"] + [
            f"world_model.rollout_step_{h}" for h in range(1, self.planning_horizon + 1) if self.has_world_model
        ]
        node_effects: dict[str, float] = {}
        for nid in candidate_nodes:
            if nid in clean_cache:
                p_out, _ = self.trace(
                    s_corr,
                    interventions=[InterventionSpec(node_id=nid, mode="patch", value=clean_cache[nid])],
                )
                eff = float(metric_fn(p_out)) - corr_score
                node_effects[nid] = eff
                full_graph.nodes[nid].importance = abs(eff)
                full_graph.add_edge(Edge(source=nid, target="policy.logits", weight=eff, edge_type="policy_integration"))

        pruned = full_graph.prune_top_k(top_k_edges)

        # Verify causal sufficiency & necessity of active latent dimensions + pathways
        active_dims = [
            full_graph.nodes[nid].metadata["dim"]
            for nid in pruned.nodes
            if nid.startswith("latent.z0_dim_")
        ]
        if not active_dims:
            active_dims = [max(latent_effects, key=lambda k: abs(latent_effects[k]))]

        suff_out, _ = self.trace(
            s_corr,
            interventions=[
                InterventionSpec(
                    node_id="encoder.z0",
                    mode="patch",
                    value=clean_cache["encoder.z0"],
                    feature_indices=active_dims,
                )
            ],
        )
        sufficiency = float(np.clip((float(metric_fn(suff_out)) - corr_score) / denom, 0.0, 1.5))

        nec_out, _ = self.trace(
            s_clean,
            interventions=[
                InterventionSpec(
                    node_id="encoder.z0",
                    mode="patch",
                    value=corr_cache["encoder.z0"],
                    feature_indices=active_dims,
                )
            ],
        )
        necessity = float(np.clip((clean_score - float(metric_fn(nec_out))) / denom, 0.0, 1.5))

        baselines: dict[str, Any] = {}
        if auto_baselines:
            from openmech.features.baselines import compute_representation_baselines

            rep_mat = np.vstack([clean_cache["encoder.z0"], corr_cache["encoder.z0"]])
            rep_labels = np.concatenate([np.ones(n, dtype=int), np.zeros(n, dtype=int)])
            baselines = compute_representation_baselines(rep_mat, rep_labels)

        return Circuit(
            graph=pruned,
            full_graph=full_graph,
            paradigm=self.paradigm,
            model_name=self.model_name,
            method="rl_trajectory_and_latent_patching" if method == "auto" else method,
            metrics={
                "sufficiency": sufficiency,
                "necessity": necessity,
                "clean_metric": clean_score,
                "corrupted_metric": corr_score,
            },
            baselines=baselines,
            metadata={"planning_verification": self.verify_latent_planning(s_clean)},
        )


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=-1, keepdims=True)
