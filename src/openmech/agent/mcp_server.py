"""Standards-Compliant JSON-RPC 2.0 Model Context Protocol (MCP) Server for Agentic Reverse-Engineering.

Allows AI coding assistants (Antigravity, Claude Code, Gemini CLI, Cursor) to autonomously:
  - Inspect internal computation graphs of registered ML, DL, and RL models
  - Run O(1)-backward causal circuit discovery with mandatory statistical baselines
  - Execute mechanistic safety, concept-leakage (LEACE), and outlier-kurtosis audits
  - Verify RL latent planning & goal misgeneralization
  - Certify formal Interval Bound Propagation (IBP) robustness
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from typing import Any

import numpy as np

from openmech.adapters.rl_adapter import TabularWorldModelAgent
from openmech.core.wrapper import MechanisticInspector, wrap
from openmech.formal.bounds import IntervalVerifier, LinearReLUNetwork


@dataclass
class RegisteredModelEntry:
    inspector: MechanisticInspector
    clean_sample: np.ndarray
    corrupted_sample: np.ndarray
    sensitive_concept: np.ndarray | None = None
    formal_net: LinearReLUNetwork | None = None


class OpenMechMCPServer:
    """JSON-RPC 2.0 MCP Server exposing OpenMech mechanistic tools over stdio or in-memory calls."""

    protocol_version = "2024-11-05"

    def __init__(self, register_demos: bool = True) -> None:
        self.registry: dict[str, RegisteredModelEntry] = {}
        if register_demos:
            self._populate_builtin_models()

    def register_model(
        self,
        name: str,
        model: Any,
        clean_sample: np.ndarray,
        corrupted_sample: np.ndarray,
        sensitive_concept: np.ndarray | None = None,
        formal_net: LinearReLUNetwork | None = None,
        **wrap_kwargs: Any,
    ) -> None:
        inspector = model if isinstance(model, MechanisticInspector) else wrap(model, **wrap_kwargs)
        self.registry[name] = RegisteredModelEntry(
            inspector=inspector,
            clean_sample=np.asarray(clean_sample, dtype=np.float32),
            corrupted_sample=np.asarray(corrupted_sample, dtype=np.float32),
            sensitive_concept=sensitive_concept,
            formal_net=formal_net,
        )

    def _populate_builtin_models(self) -> None:
        # 1. Built-in RL World-Model Agent
        rl_agent = TabularWorldModelAgent.create_demo_goal_misgeneralization_agent()
        self.register_model(
            "demo_rl_world_model",
            rl_agent,
            clean_sample=rl_agent.sample_in_distribution_states(24, seed=0),
            corrupted_sample=rl_agent.sample_shifted_states(24, seed=1),
            backend="rl",
        )

        # 2. Built-in Piecewise-Linear Neural Network (works with or without torch/sklearn)
        rng = np.random.default_rng(7)
        W1 = np.array([[1.4, -0.3, 0.0, 0.1], [0.2, 1.3, -0.1, 0.0], [0.0, 0.1, 0.8, -0.6]], dtype=np.float32)
        b1 = np.array([0.1, -0.05, 0.0], dtype=np.float32)
        W2 = np.array([[1.5, 1.2, -0.2], [-1.3, -1.0, 0.4]], dtype=np.float32)
        b2 = np.array([0.1, -0.1], dtype=np.float32)
        formal_net = LinearReLUNetwork(weights=[W1, W2], biases=[b1, b2])
        clean_x = rng.uniform(0.4, 1.2, size=(24, 4)).astype(np.float32)
        corr_x = rng.uniform(-1.2, -0.4, size=(24, 4)).astype(np.float32)
        spurious_z = (clean_x[:, 2] > 0.8).astype(int)

        try:
            import torch
            import torch.nn as nn

            seq = nn.Sequential(nn.Linear(4, 3), nn.ReLU(), nn.Linear(3, 2))
            with torch.no_grad():
                seq[0].weight.copy_(torch.as_tensor(W1))
                seq[0].bias.copy_(torch.as_tensor(b1))
                seq[2].weight.copy_(torch.as_tensor(W2))
                seq[2].bias.copy_(torch.as_tensor(b2))
            seq.eval()
            self.register_model(
                "demo_dl_relu_net",
                seq,
                clean_sample=clean_x,
                corrupted_sample=corr_x,
                sensitive_concept=spurious_z,
                formal_net=formal_net,
            )
        except ImportError:
            self.register_model(
                "demo_dl_relu_net",
                formal_net.forward,
                clean_sample=clean_x,
                corrupted_sample=corr_x,
                sensitive_concept=spurious_z,
                formal_net=formal_net,
            )

        # 3. Optional Scikit-Learn GBDT if installed
        try:
            from sklearn.ensemble import GradientBoostingClassifier

            X_ml = rng.normal(size=(160, 4)).astype(np.float32)
            y_ml = ((X_ml[:, 0] > 0.0) & (X_ml[:, 1] > 0.0)).astype(int)
            gbdt = GradientBoostingClassifier(n_estimators=12, max_depth=3, random_state=0).fit(X_ml, y_ml)
            self.register_model(
                "demo_ml_gbdt",
                gbdt,
                clean_sample=X_ml[y_ml == 1][:20],
                corrupted_sample=X_ml[y_ml == 0][:20],
                feature_names=["signal_a", "signal_b", "noise_c", "noise_d"],
            )
        except ImportError:
            pass

    def list_tools(self) -> list[dict[str, Any]]:
        return [
            {
                "name": "list_registered_models",
                "description": "List all registered ML, DL, and RL models available for mechanistic dissection.",
                "inputSchema": {"type": "object", "properties": {}},
            },
            {
                "name": "inspect_computation_graph",
                "description": "List internal computational nodes, types, and layer indices of a registered model.",
                "inputSchema": {
                    "type": "object",
                    "properties": {"model_id": {"type": "string"}},
                    "required": ["model_id"],
                },
            },
            {
                "name": "discover_causal_circuit",
                "description": "Run causal circuit discovery (EAP-IG, Boolean DNF, or RL latent patching) with mandatory baselines.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "model_id": {"type": "string"},
                        "top_k_edges": {"type": "integer", "default": 5},
                    },
                    "required": ["model_id"],
                },
            },
            {
                "name": "run_mechanistic_audit",
                "description": "Execute a white-box faithfulness, outlier-kurtosis backdoor scan, and LEACE concept-leakage audit.",
                "inputSchema": {
                    "type": "object",
                    "properties": {"model_id": {"type": "string"}},
                    "required": ["model_id"],
                },
            },
            {
                "name": "verify_rl_planning_and_goals",
                "description": "Run latent rollout surgery and goal-misgeneralization detection on a registered RL World-Model agent.",
                "inputSchema": {
                    "type": "object",
                    "properties": {"model_id": {"type": "string", "default": "demo_rl_world_model"}},
                },
            },
            {
                "name": "verify_formal_bounds",
                "description": "Certify worst-case L_infinity robustness bounds using Interval Bound Propagation (IBP).",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "model_id": {"type": "string", "default": "demo_dl_relu_net"},
                        "epsilon": {"type": "number", "default": 0.1},
                    },
                },
            },
        ]

    def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        args = arguments or {}
        if name == "list_registered_models":
            return {
                "models": [
                    {
                        "model_id": mid,
                        "model_name": entry.inspector.model_name,
                        "paradigm": entry.inspector.paradigm,
                        "num_nodes": len(entry.inspector.list_nodes()),
                    }
                    for mid, entry in self.registry.items()
                ]
            }

        model_id = str(args.get("model_id", "demo_dl_relu_net"))
        if model_id not in self.registry:
            raise KeyError(f"Unknown model_id {model_id!r}. Available: {list(self.registry.keys())}")
        entry = self.registry[model_id]

        if name == "inspect_computation_graph":
            return {
                "model_id": model_id,
                "paradigm": entry.inspector.paradigm,
                "nodes": [n.to_dict() for n in entry.inspector.list_nodes()],
            }
        if name == "discover_causal_circuit":
            k = int(args.get("top_k_edges", 5))
            circuit = entry.inspector.discover_circuit(
                clean=entry.clean_sample,
                corrupted=entry.corrupted_sample,
                top_k_edges=k,
                auto_baselines=True,
            )
            return circuit.to_circuit_card()
        if name == "run_mechanistic_audit":
            return entry.inspector.audit(
                clean=entry.clean_sample,
                corrupted=entry.corrupted_sample,
                sensitive_concepts=entry.sensitive_concept,
            )
        if name == "verify_rl_planning_and_goals":
            if entry.inspector.paradigm != "rl":
                raise ValueError(f"Model {model_id!r} is paradigm={entry.inspector.paradigm!r}, expected 'rl'.")
            rl_ad = entry.inspector.adapter
            return {
                "planning": rl_ad.verify_latent_planning(entry.clean_sample),
                "goal_misgeneralization": rl_ad.detect_goal_misgeneralization(
                    entry.clean_sample, entry.corrupted_sample
                ),
            }
        if name == "verify_formal_bounds":
            if entry.formal_net is None:
                raise ValueError(f"Model {model_id!r} does not have an attached piecewise-linear formal network.")
            eps = float(args.get("epsilon", 0.1))
            cert = IntervalVerifier(entry.formal_net).verify_robustness(entry.clean_sample[0], epsilon=eps)
            return {
                "certified": cert.certified,
                "margin": cert.margin,
                "epsilon": cert.epsilon,
                "expected_class": cert.expected_class,
                "lower_bounds": cert.lower_bounds.tolist(),
                "upper_bounds": cert.upper_bounds.tolist(),
            }
        raise ValueError(f"Unknown MCP tool name: {name!r}")

    def handle_request(self, request: dict[str, Any]) -> dict[str, Any] | None:
        """Process a single JSON-RPC 2.0 request dictionary."""
        method = request.get("method", "")
        req_id = request.get("id")
        params = request.get("params") or {}

        if method.startswith("notifications/"):
            return None

        try:
            if method == "initialize":
                result: dict[str, Any] = {
                    "protocolVersion": self.protocol_version,
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "openmech-mcp", "version": "0.1.0"},
                }
            elif method == "ping":
                result = {}
            elif method == "tools/list":
                result = {"tools": self.list_tools()}
            elif method == "tools/call":
                tool_name = params.get("name", "")
                tool_args = params.get("arguments") or {}
                payload = self.call_tool(tool_name, tool_args)
                result = {
                    "content": [{"type": "text", "text": json.dumps(payload, indent=2)}],
                    "isError": False,
                }
            else:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32601, "message": f"Method not found: {method}"},
                }
            return {"jsonrpc": "2.0", "id": req_id, "result": result}
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": f"Error: {exc}"}],
                    "isError": True,
                },
            }

    def serve_stdio(self) -> None:
        """Run blocking stdio JSON-RPC 2.0 loop for MCP host integration."""
        for raw_line in sys.stdin:
            line = raw_line.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
            except json.JSONDecodeError:
                continue
            resp = self.handle_request(req)
            if resp is not None:
                sys.stdout.write(json.dumps(resp) + "\n")
                sys.stdout.flush()
