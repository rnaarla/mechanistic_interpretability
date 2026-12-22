"""Example 04: Crosscoder Model Diffing, LEACE Concept Erasure, Learning Dynamics & Formal Bounds."""

from __future__ import annotations

import numpy as np

from openmech.control import LEACEEraser
from openmech.dynamics import CheckpointTrajectoryAnalyzer, estimate_empirical_llc
from openmech.features import Crosscoder, DenseLinearProbe
from openmech.formal import IntervalVerifier, LinearReLUNetwork


def main() -> None:
    rng = np.random.default_rng(21)

    # 1. Crosscoder Model Diffing: isolate fine-tuning / backdoor-added features
    shared_latents = rng.normal(0.0, 1.0, size=(200, 3)).astype(np.float32)
    ft_backdoor_signal = (rng.uniform(size=(200, 1)) > 0.7).astype(np.float32) * 3.0

    W_shared = rng.normal(0.0, 0.8, size=(3, 12)).astype(np.float32)
    w_added = rng.normal(0.0, 1.2, size=(1, 12)).astype(np.float32)

    X_base = shared_latents @ W_shared
    X_finetuned = shared_latents @ W_shared + ft_backdoor_signal @ w_added

    crosscoder = Crosscoder(d_model=12, dict_size=24, k=4).fit(X_base, X_finetuned, epochs=50)
    diff = crosscoder.diff_report(X_base, X_finetuned)
    print(
        f"Crosscoder Model Diff -> Shared: {len(diff['shared_invariant_features'])}, "
        f"Fine-Tuned Added: {len(diff['finetuned_added_features'])}, "
        f"Base Suppressed: {len(diff['base_suppressed_features'])}"
    )

    # 2. Provable Linear Concept Erasure via LEACE
    spurious_z = (ft_backdoor_signal[:, 0] > 0).astype(int)
    acc_before = DenseLinearProbe().fit(X_finetuned, spurious_z).score(X_finetuned, spurious_z)
    eraser = LEACEEraser().fit(X_finetuned, spurious_z)
    X_clean_erased = eraser.transform(X_finetuned)
    cov_after = eraser.max_covariance_leakage(X_clean_erased, spurious_z)
    print(f"LEACE Concept Erasure -> Probe Acc Before: {acc_before:.3f} | Post-LEACE Cov Norm: {cov_after:.6f}")

    # 3. Developmental Interpretability: Detecting a Grokking Phase Transition
    tracker = CheckpointTrajectoryAnalyzer()
    pre_grok_rep = rng.normal(size=(64, 10)).astype(np.float32)
    post_grok_rep = np.hstack([np.sin(np.linspace(0, 6, 64))[:, None]] * 10).astype(np.float32)
    for step, alpha in [(100, 0.02), (200, 0.05), (300, 0.92), (400, 0.98)]:
        rep = (1 - alpha) * pre_grok_rep + alpha * post_grok_rep
        tracker.record(step=step, representation=rep, weight_matrix=rep[:10, :10])
    dyn = tracker.analyze()
    llc = estimate_empirical_llc(lambda w: float(np.sum(w[:3] ** 2)), np.zeros(8), gamma=20.0)
    print(f"Detected Phase-Transition Step: {dyn['detected_phase_transition_step']} | Empirical LLC: {llc:.3f}")

    # 4. Formal Robustness Verification via Interval Bound Propagation (IBP)
    net = LinearReLUNetwork(
        weights=[
            np.array([[1.4, -0.2], [0.3, 1.1]], dtype=np.float32),
            np.array([[1.6, -0.5], [-1.2, 0.9]], dtype=np.float32),
        ],
        biases=[np.array([0.1, 0.0], dtype=np.float32), np.array([0.2, -0.2], dtype=np.float32)],
    )
    cert = IntervalVerifier(net).verify_robustness(np.array([1.0, -0.2], dtype=np.float32), epsilon=0.2)
    print(f"Formal IBP Certificate (eps=0.20): certified={cert.certified}, worst_margin={cert.margin:.4f}")


if __name__ == "__main__":
    main()
