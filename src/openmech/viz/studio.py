"""Zero-Server Interactive HTML5/SVG Circuit Studio & Neuronpedia JSON Exporter."""

from __future__ import annotations

import html
import json
from pathlib import Path

from openmech.core.ir import Circuit


def export_neuronpedia_json(circuit: Circuit, output_path: str | Path) -> Path:
    """Export discovered circuit in a Neuronpedia / Circuit-Tracer compatible attribution graph JSON."""
    card = circuit.to_circuit_card()
    payload = {
        "format": "neuronpedia_attribution_graph_compat_v1",
        "metadata": {
            "model": circuit.model_name,
            "paradigm": circuit.paradigm,
            "method": circuit.method,
            "metrics": circuit.metrics,
            "baselines": circuit.baselines,
        },
        "nodes": card["circuit_graph"]["nodes"],
        "links": [
            {
                "source": e["source"],
                "target": e["target"],
                "weight": e["weight"],
                "type": e["edge_type"],
            }
            for e in card["circuit_graph"]["edges"]
        ],
    }
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out


def render_circuit_studio(
    circuits: Circuit | list[Circuit] | dict[str, Circuit],
    output_path: str | Path,
    title: str | None = None,
) -> Path:
    """Render a self-contained, zero-CDN interactive SVG Circuit Studio HTML file."""
    if isinstance(circuits, Circuit):
        named_circuits = {f"{circuits.model_name} ({circuits.paradigm.upper()})": circuits}
    elif isinstance(circuits, list):
        named_circuits = {f"{c.model_name} ({c.paradigm.upper()})": c for c in circuits}
    elif isinstance(circuits, dict):
        named_circuits = dict(circuits)
    else:
        raise TypeError("`circuits` must be a Circuit, list[Circuit], or dict[str, Circuit].")

    serialized = {label: c.to_circuit_card() for label, c in named_circuits.items()}
    page_title = html.escape(title or "OpenMech Interactive Circuit Studio")
    json_blob = json.dumps(serialized).replace("</", "<\\/")

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>{page_title}</title>
<style>
  :root {{
    --bg: #0f172a;
    --panel: #1e293b;
    --panel-alt: #273549;
    --text: #f8fafc;
    --muted: #94a3b8;
    --accent: #38bdf8;
    --pos: #34d399;
    --neg: #fb7185;
    --border: #334155;
  }}
  * {{ box-sizing: border-box; font-family: ui-sans-serif, system-ui, -apple-system, sans-serif; }}
  body {{ margin: 0; background: var(--bg); color: var(--text); padding: 18px; }}
  .header {{ display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 12px; margin-bottom: 16px; }}
  .title {{ font-size: 1.25rem; font-weight: 700; letter-spacing: -0.01em; }}
  .subtitle {{ font-size: 0.85rem; color: var(--muted); }}
  .tabs {{ display: flex; flex-wrap: wrap; gap: 8px; }}
  .tab-btn {{
    background: var(--panel); color: var(--muted); border: 1px solid var(--border);
    padding: 7px 13px; border-radius: 8px; cursor: pointer; font-weight: 600; font-size: 0.83rem;
  }}
  .tab-btn.active {{ background: var(--accent); color: #082f49; border-color: var(--accent); }}
  .grid {{ display: grid; grid-template-columns: 2.1fr 1fr; gap: 16px; }}
  @media (max-width: 900px) {{ .grid {{ grid-template-columns: 1fr; }} }}
  .card {{ background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 14px; }}
  .controls {{ display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 12px; margin-bottom: 10px; font-size: 0.83rem; color: var(--muted); }}
  .slider-wrap {{ display: flex; align-items: center; gap: 8px; }}
  svg {{ width: 100%; height: 420px; background: #0b1120; border-radius: 8px; border: 1px solid var(--border); }}
  .kpi-row {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; margin-bottom: 12px; }}
  .kpi {{ background: var(--panel-alt); padding: 10px; border-radius: 8px; text-align: center; }}
  .kpi-val {{ font-size: 1.15rem; font-weight: 700; color: var(--accent); }}
  .kpi-lbl {{ font-size: 0.72rem; color: var(--muted); text-transform: uppercase; margin-top: 3px; }}
  .bar-row {{ margin-bottom: 8px; font-size: 0.8rem; }}
  .bar-head {{ display: flex; justify-content: space-between; margin-bottom: 3px; }}
  .bar-track {{ height: 8px; background: #0b1120; border-radius: 4px; overflow: hidden; }}
  .bar-fill {{ height: 100%; background: var(--pos); border-radius: 4px; }}
  .inspector {{ font-size: 0.82rem; line-height: 1.45; color: var(--text); background: var(--panel-alt); padding: 10px; border-radius: 8px; margin-top: 10px; }}
  .rules {{ font-family: ui-monospace, monospace; font-size: 0.76rem; background: #0b1120; padding: 10px; border-radius: 8px; border: 1px solid var(--border); max-height: 150px; overflow-y: auto; color: #cbd5e1; margin-top: 10px; }}
  .legend {{ display: flex; gap: 14px; font-size: 0.78rem; color: var(--muted); }}
  .dot {{ display: inline-block; width: 9px; height: 9px; border-radius: 50%; margin-right: 5px; }}
  .copy-btn {{ background: var(--panel-alt); color: var(--text); border: 1px solid var(--border); border-radius: 6px; padding: 5px 10px; cursor: pointer; font-size: 0.78rem; }}
</style>
</head>
<body>
  <div class="header">
    <div>
      <div class="title">{page_title}</div>
      <div class="subtitle">Click any computational node to trace incoming &amp; outgoing causal attributions</div>
    </div>
    <div class="tabs" id="tabs"></div>
  </div>

  <div class="grid">
    <div class="card">
      <div class="controls">
        <div class="slider-wrap">
          <label for="threshSlider">Edge Attribution Filter:</label>
          <input type="range" id="threshSlider" min="0" max="95" value="0" />
          <span id="threshLabel">0%</span>
        </div>
        <div class="legend">
          <span><span class="dot" style="background:var(--pos)"></span>Positive Causal Drive</span>
          <span><span class="dot" style="background:var(--neg)"></span>Negative / Inhibitory</span>
        </div>
        <button class="copy-btn" id="copyBtn">Copy CircuitCard JSON</button>
      </div>
      <svg id="graphSvg" viewBox="0 0 780 420"></svg>
      <div id="rulesContainer"></div>
    </div>

    <div class="card">
      <div class="kpi-row" id="kpiRow"></div>
      <div style="font-size:0.85rem;font-weight:600;margin-bottom:8px;">Faithfulness vs. Mandatory Baselines</div>
      <div id="barsContainer"></div>
      <div style="font-size:0.85rem;font-weight:600;margin-top:14px;">Selected Node Inspector</div>
      <div class="inspector" id="nodeInspector">Click a node in the circuit diagram to inspect its causal role.</div>
    </div>
  </div>

<script>
const CIRCUITS = {json_blob};
const labels = Object.keys(CIRCUITS);
let currentKey = labels[0];
let selectedNodeId = null;
let minPct = 0;

function initTabs() {{
  const wrap = document.getElementById("tabs");
  wrap.innerHTML = "";
  labels.forEach(lbl => {{
    const btn = document.createElement("button");
    btn.className = "tab-btn" + (lbl === currentKey ? " active" : "");
    btn.textContent = lbl;
    btn.onclick = () => {{
      currentKey = lbl;
      selectedNodeId = null;
      initTabs();
      render();
    }};
    wrap.appendChild(btn);
  }});
}}

document.getElementById("threshSlider").oninput = (e) => {{
  minPct = Number(e.target.value);
  document.getElementById("threshLabel").textContent = minPct + "%";
  render();
}};

document.getElementById("copyBtn").onclick = () => {{
  navigator.clipboard && navigator.clipboard.writeText(JSON.stringify(CIRCUITS[currentKey], null, 2));
  const btn = document.getElementById("copyBtn");
  btn.textContent = "Copied!";
  setTimeout(() => btn.textContent = "Copy CircuitCard JSON", 1400);
}};

function render() {{
  const card = CIRCUITS[currentKey];
  const nodes = card.circuit_graph.nodes || [];
  const allEdges = card.circuit_graph.edges || [];
  const maxW = Math.max(1e-6, ...allEdges.map(e => Math.abs(e.weight)));
  const cutoff = (minPct / 100.0) * maxW;
  const edges = allEdges.filter(e => Math.abs(e.weight) >= cutoff);

  // KPIs
  const suff = (card.metrics.sufficiency ?? 0);
  const nec = (card.metrics.necessity ?? 0);
  const totalFullEdges = Math.max(1, card.full_graph_summary.num_edges || allEdges.length);
  const liveSparsity = Math.max(0, 1 - edges.length / totalFullEdges);
  document.getElementById("kpiRow").innerHTML = `
    <div class="kpi"><div class="kpi-val">${{(suff * 100).toFixed(1)}}%</div><div class="kpi-lbl">Sufficiency</div></div>
    <div class="kpi"><div class="kpi-val">${{(nec * 100).toFixed(1)}}%</div><div class="kpi-lbl">Necessity</div></div>
    <div class="kpi"><div class="kpi-val">${{(liveSparsity * 100).toFixed(0)}}%</div><div class="kpi-lbl">Sparsity</div></div>
  `;

  // Bars: Faithfulness & Baselines
  const barItems = [
    ["Circuit Sufficiency", suff, "var(--pos)"],
    ["Circuit Necessity", nec, "var(--accent)"]
  ];
  Object.entries(card.baselines || {{}}).forEach(([k, v]) => {{
    if (typeof v === "number") barItems.push([k.replace(/_/g, " "), v, "#a78bfa"]);
  }});
  document.getElementById("barsContainer").innerHTML = barItems.map(([name, val, col]) => {{
    const pct = Math.max(0, Math.min(100, val * 100));
    return `<div class="bar-row">
      <div class="bar-head"><span>${{name}}</span><span>${{val.toFixed(3)}}</span></div>
      <div class="bar-track"><div class="bar-fill" style="width:${{pct}}%;background:${{col}}"></div></div>
    </div>`;
  }}).join("");

  // Symbolic / Boolean DNF rules
  const rulesDiv = document.getElementById("rulesContainer");
  if (card.symbolic_rules && card.symbolic_rules.length > 0) {{
    rulesDiv.innerHTML = `<div class="rules"><strong>Compiled Symbolic / Boolean DNF Rules:</strong><br/>` +
      card.symbolic_rules.map(r => "• " + r.replace(/</g, "&lt;")).join("<br/>") + `</div>`;
  }} else {{
    rulesDiv.innerHTML = "";
  }}

  // Layout nodes by layer left-to-right
  const layers = {{}};
  nodes.forEach(n => {{
    const l = n.layer ?? 0;
    if (!layers[l]) layers[l] = [];
    layers[l].push(n);
  }});
  const sortedLayers = Object.keys(layers).map(Number).sort((a, b) => a - b);
  const pos = {{}};
  const W = 780, H = 420;
  sortedLayers.forEach((l, li) => {{
    const x = sortedLayers.length === 1 ? W / 2 : 75 + (li / (sortedLayers.length - 1)) * (W - 150);
    const group = layers[l];
    group.forEach((n, ni) => {{
      const y = ((ni + 1) / (group.length + 1)) * H;
      pos[n.id] = {{ x, y, node: n }};
    }});
  }});

  const svg = document.getElementById("graphSvg");
  let htmlParts = [];

  edges.forEach(e => {{
    const s = pos[e.source], t = pos[e.target];
    if (!s || !t) return;
    const isHighlighted = !selectedNodeId || e.source === selectedNodeId || e.target === selectedNodeId;
    const opacity = isHighlighted ? 0.88 : 0.15;
    const strokeW = 1.5 + 4.5 * (Math.abs(e.weight) / maxW);
    const col = e.weight >= 0 ? "#34d399" : "#fb7185";
    const midX = (s.x + t.x) / 2;
    const curveY = s.x === t.x ? s.y - 30 : (s.y + t.y) / 2;
    htmlParts.push(`<path d="M ${{s.x}} ${{s.y}} Q ${{midX}} ${{curveY}} ${{t.x}} ${{t.y}}" stroke="${{col}}" stroke-width="${{strokeW.toFixed(2)}}" stroke-opacity="${{opacity}}" fill="none" />`);
  }});

  const typeColors = {{
    input: "#38bdf8",
    output: "#facc15",
    attention: "#c084fc",
    mlp: "#34d399",
    sae_feature: "#fb923c",
    feature_split: "#60a5fa",
    latent_world_state: "#f472b6",
    policy_head: "#2dd4bf"
  }};

  nodes.forEach(n => {{
    const p = pos[n.id];
    const fill = typeColors[n.node_type] || "#94a3b8";
    const ring = selectedNodeId === n.id ? "#ffffff" : "#0f172a";
    const r = selectedNodeId === n.id ? 19 : 15;
    const shortLbl = n.name.length > 16 ? n.name.slice(0, 15) + "…" : n.name;
    htmlParts.push(`
      <g class="node-g" data-id="${{n.id}}" style="cursor:pointer">
        <circle cx="${{p.x}}" cy="${{p.y}}" r="${{r}}" fill="${{fill}}" stroke="${{ring}}" stroke-width="2.5" />
        <text x="${{p.x}}" y="${{p.y + 30}}" text-anchor="middle" fill="#e2e8f0" font-size="11" font-weight="600">${{shortLbl}}</text>
      </g>
    `);
  }});

  svg.innerHTML = htmlParts.join("");
  svg.querySelectorAll(".node-g").forEach(g => {{
    g.onclick = () => {{
      const nid = g.getAttribute("data-id");
      selectedNodeId = (selectedNodeId === nid) ? null : nid;
      updateInspector(card, nid, edges);
      render();
    }};
  }});
  if (selectedNodeId) updateInspector(card, selectedNodeId, edges);
}}

function updateInspector(card, nid, edges) {{
  const box = document.getElementById("nodeInspector");
  if (!selectedNodeId) {{
    box.textContent = "Click a node in the circuit diagram to inspect its causal role.";
    return;
  }}
  const node = (card.circuit_graph.nodes || []).find(n => n.id === nid);
  if (!node) return;
  const incoming = edges.filter(e => e.target === nid);
  const outgoing = edges.filter(e => e.source === nid);
  box.innerHTML = `
    <div><strong>ID:</strong> <code>${{node.id}}</code></div>
    <div><strong>Type:</strong> <code>${{node.node_type}}</code> | <strong>Layer:</strong> ${{node.layer}}</div>
    <div><strong>Importance:</strong> ${{(node.importance ?? 0).toFixed(4)}}</div>
    <div style="margin-top:6px;"><strong>Incoming Causal Edges (${{incoming.length}}):</strong><br/>
      ${{incoming.map(e => `<code>${{e.source}}</code> → (${{e.weight >= 0 ? "+" : ""}}${{e.weight.toFixed(4)}})`).join("<br/>") || "None"}}
    </div>
    <div style="margin-top:6px;"><strong>Outgoing Causal Edges (${{outgoing.length}}):</strong><br/>
      ${{outgoing.map(e => `→ <code>${{e.target}}</code> (${{e.weight >= 0 ? "+" : ""}}${{e.weight.toFixed(4)}})`).join("<br/>") || "None"}}
    </div>
  `;
}}

initTabs();
render();
</script>
</body>
</html>
"""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(doc, encoding="utf-8")
    return out
