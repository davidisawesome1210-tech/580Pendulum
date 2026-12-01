# -*- coding: utf-8 -*-
"""
Created on Fri Nov 27 11:12:54 2026

@author: david
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.cluster.vq import kmeans2
from scipy.integrate import solve_ivp
from scipy.linalg import eigh
from scipy.special import comb


def build_block_network(
    group_sizes=(20, 20, 20),
    p_in=0.7,
    p_out=0.08,
    w_in=2.5,
    w_out=0.15,
    seed=42,
):
    """Create a symmetric weighted adjacency matrix with planted block structure."""
    rng = np.random.default_rng(seed)
    n_total = sum(group_sizes)
    true_labels = np.concatenate(
        [np.full(size, k) for k, size in enumerate(group_sizes)]
    )

    W = np.zeros((n_total, n_total), dtype=float)
    for i in range(n_total):
        for j in range(i + 1, n_total):
            same_group = true_labels[i] == true_labels[j]
            prob = p_in if same_group else p_out
            if rng.random() < prob:
                base_w = w_in if same_group else w_out
                weight = base_w * rng.uniform(0.85, 1.15)
                W[i, j] = W[j, i] = weight

    return W, true_labels


def spectral_clustering_normalized(W, n_clusters, seed=42):
    """
    Normalized spectral clustering (Ng-Jordan-Weiss):
    1. Compute symmetric normalized Laplacian L_sym = I - D^(-1/2) W D^(-1/2).
    2. Take the K smallest eigenvectors and row-normalize them.
    3. Run k-means on the rows.
    """
    deg = W.sum(axis=1)
    inv_sqrt_deg = np.where(deg > 0, 1.0 / np.sqrt(deg), 0.0)
    D_inv_sqrt = np.diag(inv_sqrt_deg)
    L_sym = np.eye(W.shape[0]) - D_inv_sqrt @ W @ D_inv_sqrt

    _, eigvecs = eigh(L_sym, subset_by_index=[0, n_clusters - 1])
    norms = np.linalg.norm(eigvecs, axis=1, keepdims=True)
    U = np.where(norms > 0, eigvecs / norms, 0.0)

    _, labels = kmeans2(U, n_clusters, minit="points", iter=50, seed=seed)
    return labels


def adjusted_rand_index(labels_true, labels_pred):
    """Compute Adjusted Rand Index (ARI) using contingency table."""
    classes = np.unique(labels_true)
    clusters = np.unique(labels_pred)
    contingency = np.zeros((len(classes), len(clusters)), dtype=int)
    for i, c in enumerate(classes):
        for j, k in enumerate(clusters):
            contingency[i, j] = np.sum((labels_true == c) & (labels_pred == k))

    sum_comb_c = sum(comb(n_c, 2, exact=True) for n_c in contingency.sum(axis=1))
    sum_comb_k = sum(comb(n_k, 2, exact=True) for n_k in contingency.sum(axis=0))
    sum_comb = sum(comb(n_ij, 2, exact=True) for n_ij in contingency.ravel())
    total_comb = comb(len(labels_true), 2, exact=True)

    expected = (sum_comb_c * sum_comb_k) / total_comb
    max_index = 0.5 * (sum_comb_c + sum_comb_k)
    if max_index == expected:
        return 1.0
    return (sum_comb - expected) / (max_index - expected)


def simulate_full_system(W, omega, gamma, F_func, x0, v0, t_span, t_eval):
    """Integrate: x'' + gamma * x' + (omega^2 + L) x = F(t)."""
    N = W.shape[0]
    L = np.diag(W.sum(axis=1)) - W
    K_mat = np.diag(omega**2) + L

    def rhs(t, y):
        x = y[:N]
        v = y[N:]
        a = F_func(t) - gamma * v - K_mat @ x
        return np.concatenate([v, a])

    y0 = np.concatenate([x0, v0])
    sol = solve_ivp(rhs, t_span, y0, t_eval=t_eval, method="RK45", rtol=1e-7, atol=1e-9)
    return sol.t, sol.y[:N], sol.y[N:]


def build_indicator_matrix(labels):
    """Return N x K binary cluster indicator matrix P."""
    unique_labels = np.unique(labels)
    N = len(labels)
    K = len(unique_labels)
    P = np.zeros((N, K), dtype=float)
    for idx, lab in enumerate(unique_labels):
        P[labels == lab, idx] = 1.0
    return P


def simulate_reduced_system(W, omega, gamma, F_func, P, x0, v0, t_span, t_eval):
    """
    Galerkin projection onto cluster indicator P:
      M_red x_bar'' + Gamma_red x_bar' + (Omega2_red + L_red) x_bar = P^T F(t)
    """
    K = P.shape[1]
    L = np.diag(W.sum(axis=1)) - W

    n_k = P.sum(axis=0)  # cluster sizes
    inv_M = 1.0 / n_k    # diagonal of (P^T P)^(-1)

    Gamma_red = P.T @ np.diag(gamma) @ P
    K_red = P.T @ (np.diag(omega**2) + L) @ P

    # Project initial conditions onto cluster averages
    x_bar0 = (P.T @ x0) * inv_M
    v_bar0 = (P.T @ v0) * inv_M

    def rhs_red(t, y):
        x_bar = y[:K]
        v_bar = y[K:]
        F_red = P.T @ F_func(t)
        a_bar = inv_M * (F_red - Gamma_red @ v_bar - K_red @ x_bar)
        return np.concatenate([v_bar, a_bar])

    y0 = np.concatenate([x_bar0, v_bar0])
    sol = solve_ivp(rhs_red, t_span, y0, t_eval=t_eval, method="RK45", rtol=1e-7, atol=1e-9)
    return sol.t, sol.y[:K], sol.y[K:]


def main():
    rng = np.random.default_rng(7)
    group_sizes = (20, 20, 20)
    N = sum(group_sizes)
    K = len(group_sizes)

    # 1. Build weighted network with 3 groups of 20 oscillators
    W, true_labels = build_block_network(
        group_sizes=group_sizes,
        p_in=0.75,
        p_out=0.06,
        w_in=3.0,
        w_out=0.12,
        seed=42,
    )

    # Group-dependent natural frequencies (with small within-group spread)
    group_freqs = np.array([1.0, 1.8, 2.7])
    omega = group_freqs[true_labels] + rng.normal(0.0, 0.04, size=N)
    gamma = np.full(N, 0.05)

    # External forcing: uniform within each group, slow drive frequency
    group_amp = np.array([0.4, 0.0, -0.25])
    drive_omega = 1.2

    def F_func(t):
        return group_amp[true_labels] * np.cos(drive_omega * t)

    # Initial conditions: group-coherent displacement + small perturbation
    group_x0 = np.array([1.0, -0.6, 0.3])
    x0 = group_x0[true_labels] + rng.normal(0.0, 0.05, size=N)
    v0 = np.zeros(N)

    t_span = (0.0, 30.0)
    t_eval = np.linspace(t_span[0], t_span[1], 600)

    # 2. Simulate full 60-oscillator system
    t, X_full, _ = simulate_full_system(W, omega, gamma, F_func, x0, v0, t_span, t_eval)

    # 3. Spectral clustering baseline on W
    pred_labels = spectral_clustering_normalized(W, n_clusters=K, seed=42)
    ari = adjusted_rand_index(true_labels, pred_labels)
    print(f"Spectral clustering Adjusted Rand Index (ARI): {ari:.3f}")

    # 4. Build and simulate Galerkin reduced-order model using discovered clusters
    P = build_indicator_matrix(pred_labels)
    n_k = P.sum(axis=0)
    _, X_red, _ = simulate_reduced_system(W, omega, gamma, F_func, P, x0, v0, t_span, t_eval)

    # 5. Compute cluster averages from full simulation and error metrics
    X_true_avg = (P.T @ X_full) / n_k[:, None]          # shape (K, T)
    X_lifted = P @ X_red                                # shape (N, T)

    macro_rmse = np.sqrt(np.mean((X_true_avg - X_red) ** 2, axis=0))
    full_rmse = np.sqrt(np.mean((X_full - X_lifted) ** 2, axis=0))
    intra_spread = np.sqrt(np.mean((X_full - P @ X_true_avg) ** 2, axis=0))

    print(f"Mean macro RMSE (cluster averages): {macro_rmse.mean():.4f}")
    print(f"Mean full-state RMSE (N=60):        {full_rmse.mean():.4f}")

    # 6. Plot diagnostics (three separate figures)
    order = np.argsort(pred_labels)
    W_perm = W[np.ix_(order, order)]
    colors = ["#1f77b4", "#d62728", "#2ca02c"]

    # Figure 1: Permuted adjacency matrix
    fig1, ax1 = plt.subplots(figsize=(6, 5))
    im = ax1.imshow(W_perm, cmap="viridis", aspect="auto")
    ax1.set_title(f"Permuted W (ARI = {ari:.2f})")
    ax1.set_xlabel("Oscillator index (sorted)")
    ax1.set_ylabel("Oscillator index (sorted)")
    fig1.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)
    fig1.tight_layout()
    fig1.savefig("permuted_adjacency.png", dpi=150)

    # Figure 2: True cluster averages vs. reduced-order model
    fig2, ax2 = plt.subplots(figsize=(7, 5))
    for k in range(K):
        ax2.plot(t, X_true_avg[k], color=colors[k], lw=2.0, label=f"Full avg C{k+1}")
        ax2.plot(t, X_red[k], color=colors[k], lw=1.6, ls="--", label=f"ROM C{k+1}")
    ax2.set_title("Cluster-Averaged Trajectories")
    ax2.set_xlabel("Time t")
    ax2.set_ylabel("Mean displacement")
    ax2.legend(fontsize=8, ncol=2)
    ax2.grid(alpha=0.3)
    fig2.tight_layout()
    fig2.savefig("cluster_trajectories.png", dpi=150)

    # Figure 3: Error and within-cluster spread over time
    fig3, ax3 = plt.subplots(figsize=(7, 5))
    ax3.plot(t, macro_rmse, label="Macro RMSE (avg vs ROM)", lw=2.0)
    ax3.plot(t, full_rmse, label="Full RMSE (x_i vs ROM)", lw=1.6, ls="--")
    ax3.plot(t, intra_spread, label="Within-cluster spread", lw=1.5, ls=":")
    ax3.set_title("Approximation Error & Dispersion")
    ax3.set_xlabel("Time t")
    ax3.set_ylabel("RMSE / Spread")
    ax3.legend(fontsize=8)
    ax3.grid(alpha=0.3)
    fig3.tight_layout()
    fig3.savefig("error_and_spread.png", dpi=150)

    plt.show()


if __name__ == "__main__":
    main()