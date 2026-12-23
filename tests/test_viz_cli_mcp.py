"""Unit tests for Interactive HTML Circuit Studio, Neuronpedia JSON, CLI, and JSON-RPC 2.0 MCP Server."""

from __future__ import annotations

import json
from pathlib import Path

from openmech.adapters.rl_adapter import TabularWorldModelAgent
from openmech.agent.mcp_server import OpenMechMCPServer
from openmech.cli import main as cli_main
from openmech.core.wrapper import wrap
from openmech.viz.studio import export_neuronpedia_json


def test_html_circuit_studio_and_neuronpedia_export(tmp_path: Path) -> None:
    agent = TabularWorldModelAgent.create_demo_goal_misgeneralization_agent()
    insp = wrap(agent, backend="rl")
    circ = insp.discover_circuit(
        clean=agent.sample_in_distribution_states(16),
        corrupted=agent.sample_shifted_states(16),
        top_k_edges=4,
    )
    html_file = circ.save_html(tmp_path / "studio.html", title="RL Test Studio")
    assert html_file.exists()
    content = html_file.read_text(encoding="utf-8")
    assert "RL Test Studio" in content
    assert "<svg" in content

    np_file = export_neuronpedia_json(circ, tmp_path / "np.json")
    np_data = json.loads(np_file.read_text(encoding="utf-8"))
    assert np_data["format"] == "neuronpedia_attribution_graph_compat_v1"
    assert len(np_data["links"]) <= 4


def test_cli_info_and_demo(tmp_path: Path) -> None:
    assert cli_main(["info"]) == 0
    out_html = tmp_path / "all_paradigms.html"
    out_json = tmp_path / "all_paradigms.json"
    rc = cli_main([
        "demo",
        "--paradigm",
        "all",
        "--output-html",
        str(out_html),
        "--output-json",
        str(out_json),
    ])
    assert rc == 0
    assert out_html.exists()
    bundle = json.loads(out_json.read_text(encoding="utf-8"))
    assert len(bundle) == 3  # Classical ML, Deep Learning, Reinforcement Learning


def test_mcp_server_jsonrpc_protocol_and_all_tools() -> None:
    server = OpenMechMCPServer(register_demos=True)

    init_resp = server.handle_request({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert init_resp is not None
    assert init_resp["result"]["serverInfo"]["name"] == "openmech-mcp"

    # Notifications return None per JSON-RPC 2.0 spec
    assert server.handle_request({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None

    tools_resp = server.handle_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    assert tools_resp is not None
    tool_names = {t["name"] for t in tools_resp["result"]["tools"]}
    assert {
        "list_registered_models",
        "inspect_computation_graph",
        "discover_causal_circuit",
        "run_mechanistic_audit",
        "verify_rl_planning_and_goals",
        "verify_formal_bounds",
    }.issubset(tool_names)

    for idx, (tname, targs) in enumerate(
        [
            ("list_registered_models", {}),
            ("inspect_computation_graph", {"model_id": "demo_ml_gbdt"}),
            ("discover_causal_circuit", {"model_id": "demo_dl_relu_net", "top_k_edges": 4}),
            ("run_mechanistic_audit", {"model_id": "demo_dl_relu_net"}),
            ("verify_rl_planning_and_goals", {"model_id": "demo_rl_world_model"}),
            ("verify_formal_bounds", {"model_id": "demo_dl_relu_net", "epsilon": 0.08}),
        ],
        start=10,
    ):
        resp = server.handle_request(
            {"jsonrpc": "2.0", "id": idx, "method": "tools/call", "params": {"name": tname, "arguments": targs}}
        )
        assert resp is not None
        assert resp["result"]["isError"] is False
        parsed = json.loads(resp["result"]["content"][0]["text"])
        assert isinstance(parsed, dict)
