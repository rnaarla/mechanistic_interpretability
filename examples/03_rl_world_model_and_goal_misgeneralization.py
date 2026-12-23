"""Example 03: RL World-Model Latent Planning Surgery & Goal-Misgeneralization Detection."""

from __future__ import annotations

import openmech as om
from openmech.adapters.rl_adapter import TabularWorldModelAgent


def main() -> None:
    agent = TabularWorldModelAgent.create_demo_goal_misgeneralization_agent(
        proxy_reliance=1.9,
        true_goal_reliance=0.55,
        lookahead_weight=0.85,
    )
    inspector = om.wrap(agent, backend="rl", planning_horizon=3)

    in_dist = agent.sample_in_distribution_states(40, seed=0)
    shifted = agent.sample_shifted_states(40, seed=1)

    circuit = inspector.discover_circuit(clean=in_dist, corrupted=shifted, top_k_edges=6)
    print(circuit.summary())

    planning_report = inspector.adapter.verify_latent_planning(in_dist, horizon=3)
    print("\nLatent Rollout Planning Surgery Report:", planning_report)

    misgen_report = inspector.adapter.detect_goal_misgeneralization(in_dist, shifted)
    print("Goal Misgeneralization Diagnostic:", misgen_report)


if __name__ == "__main__":
    main()
