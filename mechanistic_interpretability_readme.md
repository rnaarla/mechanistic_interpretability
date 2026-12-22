# Mechanistic Interpretability: A Practical Guide

> **Note:** For the full **`openmech`** universal Python framework covering Classical ML, Deep Learning (Transformers, MoEs, SSMs, CNNs, GNNs), and Reinforcement Learning (Policies, Value Networks, World Models), see the root [README.md](README.md).

This guide provides a practical foundation in **mechanistic interpretability** — reverse-engineering and verifying the causal internal mechanisms of machine learning, deep learning, and reinforcement learning models.

---

## Table of Contents

- [Introduction](#introduction)
- [Why Mechanistic Interpretability?](#why-mechanistic-interpretability)
- [Core Techniques](#core-techniques)
- [Tools and Frameworks](#tools-and-frameworks)
- [Practical Implementation Guide](#practical-implementation-guide)
- [Summary Table of Tools and Techniques](#summary-table-of-tools-and-techniques)
- [Advanced Implementations in Mechanistic Interpretability](#advanced-implementations-in-mechanistic-interpretability)
- [Recommendations](#recommendations)
- [Further Resources](#further-resources)

---

## Introduction

Modern machine learning systems — from gradient-boosted decision trees to large transformers, state-space models, diffusion generators, and reinforcement learning agents — achieve remarkable capabilities yet often operate as opaque black boxes. Mechanistic interpretability aims to **recover the underlying algorithms, features, and causal circuits** that drive model behavior.

Understanding these mechanisms is essential for debugging spurious shortcuts, auditing fairness and safety, verifying robustness, and performing targeted surgical interventions.

---

## Why Mechanistic Interpretability?

- **Accountability:** Understand *why* and *how* models arrive at specific decisions.
- **Debugging:** Localize internal sources of bias, memorization, or goal misgeneralization.
- **Transparency:** Move from correlational black-box saliency toward causal glass-box circuits.
- **Control:** Enable surgical interventions — activation steering, concept erasure (LEACE), and weight editing.

---

## Core Techniques

| Technique | Description |
| :--- | :--- |
| **Boolean & Structural Compilation** | Compiling decision-tree ensembles into minimal Boolean DNF rules and feature-interaction graphs. |
| **Feature Decomposition (SAEs & Transcoders)** | Untangling polysemantic activations via TopK/Matryoshka Sparse Autoencoders and Cross-Layer Transcoders (CLTs). |
| **Attribution Methods** | Layer Integrated Gradients and Edge Attribution Patching (`EAP-IG`) assigning causal importance in $O(1)$ backward passes. |
| **Activation & Path Patching** | Swapping internal activations between clean and counterfactual inputs to test causal sufficiency and necessity. |
| **Circuit Discovery** | Extracting minimal computational subgraphs across ML splits, DL layers, or RL world-model rollouts. |
| **Concept Erasure & Steering** | Provably removing linear concept subspaces (LEACE) or steering behaviors via Contrastive Activation Addition (CAA). |
| **Formal Bound Verification** | Interval Bound Propagation (IBP) and linear relaxations proving output invariants under input perturbations. |

---

## Tools and Frameworks

| Tool / Library | Description | Installation | Notes |
| :--- | :--- | :--- | :--- |
| **OpenMech** *(this repo)* | Universal zero-rewrite mechanistic interpretability across ML, DL, and RL + MCP Agent Server. | `pip install -e ".[all]"` | Unified 3-line API + mandatory statistical baselines |
| **TransformerLens** | Programmatic API for GPT-style neuron inspection and activation patching. | `pip install transformer_lens` | Originally created by Neel Nanda as `EasyTransformer` |
| **NNsight** | Deferred execution tracing for arbitrary PyTorch models locally or remotely (NDIF). | `pip install nnsight` | Zero-rewrite PyTorch graph intervention |
| **SAELens** | Training and analyzing Sparse Autoencoders on model activations. | `pip install sae-lens` | Integrates with SAEBench & Neuronpedia |
| **Captum** | PyTorch attribution toolkit (Layer Integrated Gradients, DeepLIFT). | `pip install captum` | Use `LayerIntegratedGradients` on embeddings for discrete tokens |
| **BERTViz** | Interactive attention head visualization in notebooks. | `pip install bertviz` | Useful for exploratory attention inspection |

---

## Practical Implementation Guide

### 1. Universal 3-Line Circuit Discovery with `openmech` (ML, DL, or RL)

```python
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
import openmech as om

rng = np.random.default_rng(42)
X = rng.normal(size=(200, 4))
y = ((X[:, 0] > 0.0) & (X[:, 1] > 0.0)).astype(int)

clf = GradientBoostingClassifier(n_estimators=15, max_depth=3, random_state=42).fit(X, y)
inspector = om.wrap(clf, feature_names=["income_z", "credit_z", "noise_a", "noise_b"])
circuit = inspector.discover_circuit(clean=X[:32], corrupted=X[32:64], top_k_edges=4)
print("Faithfulness:", round(circuit.metrics["sufficiency"], 3))
```

### 2. Attribution Using Captum (`LayerIntegratedGradients` on Continuous Embeddings)

> **Why `LayerIntegratedGradients`?** Discrete token IDs (`torch.long`) are non-differentiable; path integrals must interpolate in the continuous embedding space (`model.bert.embeddings`), and `forward_func` should return full class logits when `target=1` is passed.

```python
import torch
from transformers import BertTokenizer, BertForSequenceClassification
from captum.attr import LayerIntegratedGradients

model_name = "textattack/bert-base-uncased-SST-2"
tokenizer = BertTokenizer.from_pretrained(model_name)
model = BertForSequenceClassification.from_pretrained(model_name)
model.eval()

text = "The movie was absolutely wonderful!"
inputs = tokenizer(text, return_tensors="pt")
ref_input_ids = torch.full_like(inputs["input_ids"], tokenizer.pad_token_id)

def forward_func(input_ids, attention_mask=None):
    return model(input_ids=input_ids, attention_mask=attention_mask).logits

lig = LayerIntegratedGradients(forward_func, model.bert.embeddings)
attributions, delta = lig.attribute(
    inputs=inputs["input_ids"],
    baselines=ref_input_ids,
    additional_forward_args=(inputs["attention_mask"],),
    target=1,
    return_convergence_delta=True,
)
token_scores = attributions.sum(dim=-1).squeeze(0)
print("Token attribution shape:", token_scores.shape, "Convergence delta:", delta.item())
```

### 3. Activation Patching in TransformerLens (Aligned Tokens & Calibrated Logit Diff)

> **Note:** Either hook `blocks.0.attn.hook_z` (always enabled) or explicitly enable `model.set_use_attn_result(True)` before hooking `hook_attn_result`, and ensure clean/corrupted prompts have aligned token positions.

```python
from transformer_lens import HookedTransformer

model = HookedTransformer.from_pretrained("gpt2-small")
model.set_use_attn_result(True)

clean_tokens = model.to_tokens("When Mary and John went to the store, John gave a drink to")
corrupted_tokens = model.to_tokens("When Mary and John went to the store, Mary gave a drink to")
assert clean_tokens.shape == corrupted_tokens.shape

mary_id = model.to_single_token(" Mary")
john_id = model.to_single_token(" John")

def logit_diff(logits):
    return (logits[0, -1, mary_id] - logits[0, -1, john_id]).item()

_, clean_cache = model.run_with_cache(clean_tokens)

def patch_head_z(tensor, hook):
    tensor[:, :, :] = clean_cache[hook.name]
    return tensor

patched_logits = model.run_with_hooks(
    corrupted_tokens,
    fwd_hooks=[("blocks.9.attn.hook_z", patch_head_z)],
)
print("Patched IOI Logit Diff:", logit_diff(patched_logits))
```

### 4. Surgical Head Ablation in Hugging Face Transformers

> **Note:** `GPT2Attention` returns a tuple `(attn_output, present_key_value, ...)` where `attn_output` is already projected through `c_proj`. To cleanly ablate a single attention head without `TypeError`, pass `head_mask` or hook the pre-projection input of `attn.c_proj`.

```python
import torch
from transformers import GPT2Model, GPT2Tokenizer

model = GPT2Model.from_pretrained("gpt2")
tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
model.eval()

input_ids = tokenizer.encode("Hello world!", return_tensors="pt")
num_heads = model.config.n_head
head_dim = model.config.n_embd // num_heads

def zero_head_pre_proj_hook(module, args):
    hidden = args[0].clone()  # shape: (batch, seq_len, n_embd) before c_proj mixing
    hidden[:, :, 0:head_dim] = 0.0  # Zero out head 0 slice cleanly
    return (hidden,) + args[1:]

hook = model.transformer.h[0].attn.c_proj.register_forward_pre_hook(zero_head_pre_proj_hook)
outputs = model(input_ids)
hook.remove()
print("Last hidden state shape:", outputs.last_hidden_state.shape)
```

---

## Summary Table of Tools and Techniques

| Technique | Tools / Libraries | Purpose |
| :--- | :--- | :--- |
| Universal Circuit Discovery | `openmech` (`EAP-IG`, Boolean DNF, RL Trajectories) | Unified causal graph discovery across ML, DL, and RL |
| Sparse Feature Dictionaries | `openmech.features` (`TopKSAE`, `MatryoshkaSAE`, `CLT`), `SAELens` | Disentangle superposition into monosemantic features |
| Model Diffing | `openmech.features.Crosscoder` | Isolate features added or suppressed by fine-tuning / RLHF |
| Attribution Methods | `openmech`, `Captum` | Fast gradient-based node and edge attributions |
| Concept Erasure & Steering | `openmech.control` (`LEACE`, `CAA`, Subspace Steering) | Provably erase linear concept leakage or steer generation |
| Formal Verification | `openmech.formal.IntervalVerifier` | Prove worst-case output bounds under $\ell_\infty$ perturbations |

---

## Advanced Implementations in Mechanistic Interpretability

### 1. Mechanistic LoRA Weight-Delta SVD & Crosscoder Diffing

Instead of treating a fine-tuned adapter as opaque weights, decompose $\Delta W = B A$ into its singular input/output directions to inspect exactly which residual-stream subspaces an adapter reads from and writes to:

```python
import numpy as np

# Suppose LoRA matrices A (r x d_in) and B (d_out x r) adapt an MLP projection
rng = np.random.default_rng(0)
A = rng.normal(size=(4, 64))
B = rng.normal(size=(64, 4))
delta_W = B @ A

U, singular_values, Vt = np.linalg.svd(delta_W, full_matrices=False)
top_read_direction = Vt[0]   # Unit vector in residual stream triggering largest update
top_write_direction = U[:, 0]  # Unit vector written back into downstream residual stream
print("Top LoRA singular value:", round(float(singular_values[0]), 4))
```

### 2. Fused SDPA / FlashAttention & the Observability Trade-off

PyTorch's native `scaled_dot_product_attention` dispatches to FlashAttention without materializing the $O(N^2)$ attention matrix in HBM. When you need head-level causal attribution without $O(N^2)$ memory blowup, hook **per-head value-weighted outputs (`z`)** with `EAP-IG` rather than materializing full attention weight matrices:

```python
import torch
import torch.nn.functional as F

def fused_multihead_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, causal: bool = True) -> torch.Tensor:
    """
    q, k, v: shape (batch_size, seq_len, num_heads, head_dim)
    Returns tensor of shape (batch_size, seq_len, num_heads, head_dim) using fused SDPA / Flash kernels.
    """
    q_t = q.transpose(1, 2)  # (batch, heads, seq, head_dim)
    k_t = k.transpose(1, 2)
    v_t = v.transpose(1, 2)
    out = F.scaled_dot_product_attention(q_t, k_t, v_t, is_causal=causal)
    return out.transpose(1, 2).contiguous()

q = torch.randn(2, 32, 4, 16)
k = torch.randn(2, 32, 4, 16)
v = torch.randn(2, 32, 4, 16)
attn_out = fused_multihead_attention(q, k, v, causal=True)
print("Fused attention output shape:", attn_out.shape)
```

### 3. Sparse Autoencoders (`MatryoshkaSAE`) with Mandatory Probe Baselines

```python
import numpy as np
from openmech.features import MatryoshkaSAE, evaluate_feature_dictionary

rng = np.random.default_rng(7)
activations = rng.normal(size=(256, 16)).astype(np.float32)
concept_labels = (activations[:, 0] - 0.5 * activations[:, 1] > 0).astype(int)

sae = MatryoshkaSAE(input_dim=16, dict_size=64, k=6, nested_prefixes=[16, 32, 64])
sae.fit(activations, epochs=30, lr=3e-2)
report = evaluate_feature_dictionary(sae, activations, concept_labels)
print("SAE R2:", round(report["r2_reconstruction"], 3), "Dense Probe Baseline Acc:", round(report["baselines"]["dense_linear_probe_acc"], 3))
```

### 4. Formal Verification of Piecewise-Linear Neural Layers (`IntervalVerifier`)

Rather than checking disconnected Boolean variables, propagate $\ell_\infty$ input perturbation intervals $[x - \epsilon, x + \epsilon]$ directly through weight matrices and ReLU activations to formally certify decision invariance:

```python
import numpy as np
from openmech.formal import IntervalVerifier, LinearReLUNetwork

W1 = np.array([[1.2, -0.4], [0.5, 0.9]], dtype=np.float32)
b1 = np.array([0.1, -0.1], dtype=np.float32)
W2 = np.array([[1.5, -0.8], [-1.0, 1.1]], dtype=np.float32)
b2 = np.array([0.2, -0.2], dtype=np.float32)

net = LinearReLUNetwork(weights=[W1, W2], biases=[b1, b2])
verifier = IntervalVerifier(net)
cert = verifier.verify_robustness(x=np.array([1.0, 0.0], dtype=np.float32), epsilon=0.15, expected_class=0)
print("Certified robust at eps=0.15:", cert.certified, "Worst-case margin:", round(cert.margin, 4))
```

---

## Recommendations

- **Always run simple baselines alongside complex decompositions:** Compare every SAE or circuit claim against a Dense Linear Probe, PCA, and Random Subspace control (`auto_baselines=True` in `openmech`).
- **Pair representational probes with causal interventions:** Linear decodability proves information is *present*, not that the model *uses* it; confirm causal usage via activation patching, `EAP-IG`, or LEACE erasure.
- **Scale across paradigms:** Apply mechanistic analysis not only to LLMs, but also to production GBDTs, State-Space Models, Diffusion models, and RL agents.

---

## Further Resources

- [OpenMech Root Documentation](README.md)
- [Transformer Circuits Thread](https://transformer-circuits.pub/) — Foundational papers on circuits, superposition, SAEs, and attribution graphs
- [TransformerLens GitHub](https://github.com/TransformerLensOrg/TransformerLens) — Programmatic transformer introspection
- [NNsight / NDIF](https://nnsight.net/) — Deferred execution graph intervention at scale
- [SAELens GitHub](https://github.com/jbloomAus/SAELens) — Sparse Autoencoder training & analysis
- [Captum Documentation](https://captum.ai/) — PyTorch attribution toolkit

---

## License

This work is provided under the [MIT License](LICENSE).
