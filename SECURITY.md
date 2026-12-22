# Security & Responsible Interpretability Disclosure Policy

## Scope

`openmech` provides white-box mechanistic reverse-engineering, activation steering, concept erasure, and formal bound verification tools intended for **AI safety, debugging, auditing, and scientific transparency**.

Dual-use considerations apply whenever mechanistic tools uncover:
- Transferable jailbreak or refusal-ablation subspaces on frontier models
- Planted backdoor/trojan triggers in public model checkpoints
- Code-execution vulnerabilities in model serialization or remote execution adapters

## Reporting a Vulnerability

- **Software vulnerabilities** (e.g., unsafe deserialization in adapters, MCP server injection risks, or path traversal in artifact exporters): Please report privately via **GitHub Security Advisories** on `rnaarla/mechanistic_interpretability` rather than opening a public issue.
- **Safety-critical model findings**: If using `openmech` uncovers an undisclosed severe vulnerability in a deployed third-party frontier or open-weight model, please coordinate responsible disclosure with the upstream model provider before publishing exploit vectors.

## Security Guardrails Built Into OpenMech

- **Safe Serialization**: `CircuitCard` and quantized activation caches use JSON and raw typed numeric buffers rather than arbitrary `pickle` execution.
- **Local-Only Default MCP Transport**: `openmech mcp` communicates strictly over local `stdio` JSON-RPC 2.0 without opening network sockets by default.
