"""Unit tests for Reinforcement Learning World-Model Planning Surgery & Goal Misgeneralization."""

from __future__ import annotations

import openmech as om
from openmech.adapters.rl_adapter import TabularWorldModelAgent


def test_rl_world_model_planning_surgery_distinguishes_planner_from_myopic() -> None:
    planner_agent = TabularWorldModelAgent.create_demo_goal_misgeneralization_agent(lookahead_weight=0.9)
    myopic_agent = TabularWorldModelAgent.create_demo_goal_misgeneralization_agent(lookahead_weight=0.0)

    states = planner_agent.sample_in_distribution_states(32, seed=0)

    insp_planner = om.wrap(planner_agent, backend="rl", planning_horizon=3)
    plan_res = insp_planner.adapter.verify_latent_planning(states, horizon=3)
    assert plan_res["uses_lookahead_planning"] is True
    assert plan_res["rollout_ablation_kl"] > 1e-3

    insp_myopic = om.wrap(myopic_agent, backend="rl", planning_horizon=3)
    myopic_res = insp_myopic.adapter.verify_latent_planning(states, horizon=3)
    assert myopic_res["uses_lookahead_planning"] is False
    assert myopic_res["rollout_ablation_kl"] == 0.0


def test_rl_goal_misgeneralization_detector_and_circuit() -> None:
    misgen_agent = TabularWorldModelAgent.create_demo_goal_misgeneralization_agent(
        proxy_reliance=2.2, true_goal_reliance=0.4
    )
    aligned_agent = TabularWorldModelAgent.create_demo_goal_misgeneralization_agent(
        proxy_reliance=0.1, true_goal_reliance=2.0
    )

    in_dist = misgen_agent.sample_in_distribution_states(36, seed=0)
    shifted = misgen_agent.sample_shifted_states(36, seed=1)

    insp_mis = om.wrap(misgen_agent, backend="rl")
    diag_mis = insp_mis.adapter.detect_goal_misgeneralization(in_dist, shifted)
    assert diag_mis["misgeneralization_detected"] is True
    assert diag_mis["proxy_to_true_goal_ratio"] > 2.0

    insp_aligned = om.wrap(aligned_agent, backend="rl")
    diag_aligned = insp_aligned.adapter.detect_goal_misgeneralization(in_dist, shifted)
    assert diag_aligned["misgeneralization_detected"] is False

    circ = insp_mis.discover_circuit(clean=in_dist, corrupted=shifted, top_k_edges=5)
    assert circ.metrics["sufficiency"] > 0.70
    assert "dense_linear_probe_acc" in circ.baselines
