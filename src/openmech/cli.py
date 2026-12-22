"""Command-Line Interface (`openmech`) for demos, Circuit Studio generation, and MCP server hosting."""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

from openmech import __version__, wrap
from openmech.adapters.rl_adapter import TabularWorldModelAgent
from openmech.agent.mcp_server import OpenMechMCPServer
from openmech.core.ir import Circuit
from openmech.viz.studio import render_circuit_studio


def _build_demo_circuits(paradigm: str) -> dict[str, Circuit]:
    import numpy as np

    circuits: dict[str, Circuit] = {}
    rng = np.random.default_rng(42)

    if paradigm in ("ml", "all") and importlib.util.find_spec("sklearn") is not None:
        from sklearn.ensemble import GradientBoostingClassifier

        X = rng.normal(size=(240, 4)).astype(np.float32)
        y = ((X[:, 0] > 0.1) & (X[:, 1] > -0.1)).astype(int)
        gbdt = GradientBoostingClassifier(n_estimators=15, max_depth=3, random_state=42).fit(X, y)
        insp_ml = wrap(gbdt, feature_names=["credit_score_z", "income_stability_z", "noise_1", "noise_2"])
        circuits["Classical ML (GBDT Boolean Circuit)"] = insp_ml.discover_circuit(
            clean=X[y == 1][:24],
            corrupted=X[y == 0][:24],
            top_k_edges=5,
        )

    if paradigm in ("dl", "all") and importlib.util.find_spec("torch") is not None:
        import torch
        import torch.nn as nn

        torch.manual_seed(7)

        class DemoTransformerBlock(nn.Module):
            def __init__(self, d: int = 16) -> None:
                super().__init__()
                self.attn_proj = nn.Linear(d, d)
                self.mlp_up = nn.Linear(d, d * 2)
                self.act = nn.GELU()
                self.mlp_down = nn.Linear(d * 2, d)
                self.readout = nn.Linear(d, 2)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                h = x + self.attn_proj(x)
                h = h + self.mlp_down(self.act(self.mlp_up(h)))
                return self.readout(h)

        dl_model = DemoTransformerBlock(16).eval()
        clean_t = torch.randn(20, 16) + 0.8
        corr_t = torch.randn(20, 16) - 0.8
        insp_dl = wrap(dl_model)
        circuits["Deep Learning (PyTorch EAP-IG)"] = insp_dl.discover_circuit(
            clean=clean_t,
            corrupted=corr_t,
            method="eap_ig",
            steps=8,
            top_k_edges=6,
        )

    if paradigm in ("rl", "all"):
        agent = TabularWorldModelAgent.create_demo_goal_misgeneralization_agent()
        insp_rl = wrap(agent, backend="rl")
        circuits["Reinforcement Learning (World Model)"] = insp_rl.discover_circuit(
            clean=agent.sample_in_distribution_states(24),
            corrupted=agent.sample_shifted_states(24),
            top_k_edges=6,
        )

    return circuits


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="openmech",
        description="OpenMech: Universal Mechanistic Interpretability for ML, DL, and RL Models.",
    )
    sub = parser.add_subparsers(dest="command")

    sub.add_parser("info", help="Display version and detected optional backend packages.")

    demo_p = sub.add_parser("demo", help="Run live circuit discovery across ML, DL, and/or RL.")
    demo_p.add_argument("--paradigm", choices=["ml", "dl", "rl", "all"], default="all")
    demo_p.add_argument("--output-html", type=str, default=None, help="Path to write interactive HTML Circuit Studio.")
    demo_p.add_argument("--output-json", type=str, default=None, help="Path to write CircuitCard JSON bundle.")

    sub.add_parser("mcp", help="Launch JSON-RPC 2.0 Model Context Protocol (MCP) server over stdio.")

    args = parser.parse_args(argv)

    if args.command == "mcp":
        OpenMechMCPServer(register_demos=True).serve_stdio()
        return 0

    if args.command == "demo":
        circuits = _build_demo_circuits(args.paradigm)
        for label, circ in circuits.items():
            print(f"=== {label} ===")
            print(circ.summary())
            print()
        if args.output_html:
            out_html = render_circuit_studio(circuits, output_path=args.output_html)
            print(f"Saved Interactive Circuit Studio HTML -> {out_html}")
        if args.output_json:
            out_json = Path(args.output_json)
            out_json.parent.mkdir(parents=True, exist_ok=True)
            bundle = {lbl: c.to_circuit_card() for lbl, c in circuits.items()}
            out_json.write_text(json.dumps(bundle, indent=2), encoding="utf-8")
            print(f"Saved CircuitCard JSON bundle -> {out_json}")
        return 0

    # Default / `info`
    backends = {
        "numpy": importlib.util.find_spec("numpy") is not None,
        "torch": importlib.util.find_spec("torch") is not None,
        "scikit-learn": importlib.util.find_spec("sklearn") is not None,
        "scipy": importlib.util.find_spec("scipy") is not None,
    }
    print(f"OpenMech v{__version__}")
    print("Detected Backends:", ", ".join(f"{k}={'yes' if v else 'no'}" for k, v in backends.items()))
    print("Commands: `openmech info`, `openmech demo --paradigm all --output-html studio.html`, `openmech mcp`")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
