# -*- coding: utf-8 -*-
"""Recreate the supplied 60-oscillator model and export poster figures.

Run with Python packages numpy, scipy, matplotlib, and networkx installed.
The network figure uses the simulated W and spectral-clustering labels. Its
node positions are schematic and do not represent physical locations.
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.collections import LineCollection
import networkx as nx
import numpy as np
from scipy.cluster.vq import kmeans2
from scipy.integrate import solve_ivp
from scipy.linalg import eigh


OUT = Path(__file__).resolve().parent
COLORS = ["#2878B5", "#D65F5F", "#32936F"]


def build_block_network(group_sizes=(20, 20, 20), p_in=0.75, p_out=0.06,
                        w_in=3.0, w_out=0.12, seed=42):
    rng = np.random.default_rng(seed)
    labels = np.concatenate([np.full(size, k) for k, size in enumerate(group_sizes)])
    W = np.zeros((len(labels), len(labels)), dtype=float)
    for i in range(len(labels)):
        for j in range(i + 1, len(labels)):
            same = labels[i] == labels[j]
            if rng.random() < (p_in if same else p_out):
                weight = (w_in if same else w_out) * rng.uniform(0.85, 1.15)
                W[i, j] = W[j, i] = weight
    return W, labels


def spectral_clustering_normalized(W, n_clusters=3, seed=42):
    deg = W.sum(axis=1)
    inv = np.zeros_like(deg)
    positive = deg > 0
    inv[positive] = 1.0 / np.sqrt(deg[positive])
    L = np.eye(W.shape[0]) - inv[:, None] * W * inv[None, :]
    _, eigvecs = eigh(L, subset_by_index=[0, n_clusters - 1])
    norms = np.linalg.norm(eigvecs, axis=1, keepdims=True)
    U = np.divide(eigvecs, norms, out=np.zeros_like(eigvecs), where=norms > 0)
    _, labels = kmeans2(U, n_clusters, minit="points", iter=50, seed=seed)
    return labels


def simulate_full_system(W, omega, gamma, force, x0, v0, t_eval):
    n = W.shape[0]
    L = np.diag(W.sum(axis=1)) - W
    K = np.diag(omega**2) + L

    def rhs(t, y):
        x, v = y[:n], y[n:]
        return np.concatenate((v, force(t) - gamma * v - K @ x))

    y0 = np.concatenate((x0, v0))
    sol = solve_ivp(rhs, (t_eval[0], t_eval[-1]), y0, t_eval=t_eval,
                    method="RK45", rtol=1e-7, atol=1e-9)
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol.t, sol.y[:n]


def simulate_data():
    rng = np.random.default_rng(7)
    true_labels = np.repeat(np.arange(3), 20)
    W, _ = build_block_network()
    omega = np.array([1.0, 1.8, 2.7])[true_labels] + rng.normal(0, 0.04, 60)
    gamma = np.full(60, 0.05)
    group_amp = np.array([0.4, 0.0, -0.25])
    drive_omega = 1.2

    def force(t):
        return group_amp[true_labels] * np.cos(drive_omega * t)

    x0 = np.array([1.0, -0.6, 0.3])[true_labels] + rng.normal(0, 0.05, 60)
    t_eval = np.linspace(0.0, 30.0, 600)
    t, X = simulate_full_system(W, omega, gamma, force, x0, np.zeros(60), t_eval)
    labels = spectral_clustering_normalized(W, 3, seed=42)
    # Give panels and colors a stable order based on which original block each
    # discovered cluster contains most often. This only orders labels; it does
    # not replace the discovered memberships.
    unique = np.unique(labels)
    ordered = sorted(unique, key=lambda lab: np.mean(true_labels[labels == lab]))
    remap = {lab: i for i, lab in enumerate(ordered)}
    labels = np.array([remap[lab] for lab in labels])
    return t, X, W, labels


def plot_trajectories(t, X, labels):
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.4), sharex=True,
                             constrained_layout=True)
    for k, ax in enumerate(axes):
        members = np.flatnonzero(labels == k)
        traces = X[members]
        mean = traces.mean(axis=0)
        std = traces.std(axis=0)
        for trace in traces:
            ax.plot(t, trace, color=COLORS[k], alpha=0.19, lw=0.8)
        ax.fill_between(t, mean - std, mean + std, color=COLORS[k], alpha=0.20,
                        linewidth=0)
        ax.plot(t, mean, color=COLORS[k], lw=2.5)
        ax.axhline(0, color="#64748B", lw=0.6, alpha=0.45)
        if k == 0:
            ax.set_ylabel("Displacement (model units)", fontsize=9)
        ax.set_title(f"Community {k + 1}  ·  {len(members)} oscillators",
                     loc="left", fontsize=11, fontweight="bold", color=COLORS[k])
        ax.grid(axis="both", color="#CBD5E1", lw=0.55, alpha=0.65)
        ax.spines[["top", "right"]].set_visible(False)
        ax.margins(x=0.01)
        ax.set_xlabel("Time (model units)")
    handles = [
        Line2D([0], [0], color="#58677A", lw=1.0, alpha=0.55,
               label="Individual oscillator"),
        Line2D([0], [0], color="#26384A", lw=2.6, label="Community mean"),
        Patch(facecolor="#7B9AB3", alpha=0.25, edgecolor="none",
              label="Mean ± 1 standard deviation"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.08),
               ncol=3, frameon=False, fontsize=12)
    fig.suptitle("Individual and collective oscillator motion", y=1.18,
                 fontsize=22, fontweight="bold")
    fig.savefig(OUT / "oscillator_trajectories.png", dpi=450,
                bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_network(W, labels):
    # Place each detected community on a separate ring. Positions are for
    # legibility only; edge existence and weights come directly from W.
    WITHIN_COLOR = "#1B4F9C"    # strong blue
    BETWEEN_COLOR = "#7F8992"   # blue gray

    centers = [(-3.15, 0.0), (0.0, 0.0), (3.15, 0.0)]
    pos = {}
    for k in range(3):
        nodes = np.flatnonzero(labels == k)
        angles = np.linspace(0, 2 * np.pi,
                             len(nodes), endpoint=False)
        for node, angle in zip(nodes, angles):
            pos[node] = (centers[k][0] + 0.92 * np.cos(angle),
                         centers[k][1] + 0.92 * np.sin(angle))

    G = nx.from_numpy_array(W)
    internal, cross = [], []
    for u, v, d in G.edges(data=True):
        (internal if labels[u] == labels[v] else cross).append((u, v, d["weight"]))

    fig, ax = plt.subplots(figsize=(14.0, 5.8), constrained_layout=True)
    for edges, color, alpha, base_width in [
        (cross, BETWEEN_COLOR, 0.55, 0.75),
        (internal, WITHIN_COLOR, 0.35, 0.55),
    ]:
        segs, widths = [], []
        for u, v, weight in edges:
            segs.append([pos[u], pos[v]])
            widths.append(base_width + 0.24 * weight / 3.0)
        if segs:
            ax.add_collection(LineCollection(segs, colors=color, linewidths=widths,
                                             alpha=alpha, zorder=1,
                                             capstyle="round"))
    for k in range(3):
        nodes = np.flatnonzero(labels == k)
        xy = np.array([pos[n] for n in nodes])
        ax.scatter(xy[:, 0], xy[:, 1], s=115, color=COLORS[k], zorder=3,
                   edgecolors="white", linewidths=1.5)

    # Community halos aid reading without implying physical boundaries.
    from matplotlib.patches import Circle
    for k, center in enumerate(centers):
        ax.add_patch(Circle(center, 1.18, facecolor=COLORS[k], edgecolor="none",
                            alpha=0.055, zorder=0))
        ax.text(center[0], center[1] - 1.42, f"COMMUNITY {k + 1}", ha="center",
                va="center", fontsize=12, color=COLORS[k], fontweight="bold",
                bbox={"boxstyle": "round,pad=0.32", "facecolor": "white",
                      "edgecolor": "none", "alpha": 0.94}, zorder=4)

    ax.set_title("Communities in the simulated oscillator network", pad=18,
                 fontsize=29, fontweight="bold")
    ax.text(0.5, 0.95,
            "Node positions are schematic; edges and weights use the simulated network W",
            transform=ax.transAxes, ha="center", va="top", fontsize=20,
            color="#536577")

    legend = [
        Line2D([0], [0], color=WITHIN_COLOR, lw=2.0, alpha=0.9,
               label="Within-community connection"),
        Line2D([0], [0], color=BETWEEN_COLOR, lw=2.0, alpha=0.9,
               label="Between-community connection"),
    ]
    ax.legend(handles=legend,
              loc="lower center", bbox_to_anchor=(0.5, -0.015), ncol=2,
              frameon=False, fontsize=9, handletextpad=0.55, columnspacing=1.2)
    ax.set_aspect("equal")
    ax.set_xlim(-4.7, 4.7)
    ax.set_ylim(-2.1, 2.5)
    ax.axis("off")
    fig.savefig(OUT / "oscillator_network.png", dpi=450,
                bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    t, X, W, labels = simulate_data()
    plot_trajectories(t, X, labels)
    plot_network(W, labels)
    print(f"Wrote poster figures to {OUT}")
    for name in ("oscillator_trajectories.png", "oscillator_trajectories.svg",
                 "oscillator_network.png", "oscillator_network.svg"):
        print(name)


if __name__ == "__main__":
    main()
