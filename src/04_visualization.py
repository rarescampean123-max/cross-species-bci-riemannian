from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from pyriemann.geometry.base import logm
from pyriemann.geometry.distance import distance
from pyriemann.geometry.mean import mean_riemann
from sklearn.decomposition import PCA

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 8.5,
    "figure.dpi": 300,
})


def plot_fig1_tangent_alignment(syn_data, real_data, out_path):
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.5))
    datasets_info = [
        (syn_data, "Set Sintetic (Controlat)", 0),
        (real_data, "Set Real fMRI (OpenNeuro + Zenodo)", 1),
    ]

    for data, title_prefix, row in datasets_info:
        tan_h = data["tan_h"]
        tan_d_raw = data["tan_d_raw"]
        tan_d_ali = data["tan_d_aligned"]
        y_h = data["y_human"]
        y_d = data["y_canine"]

        pca_raw = PCA(n_components=2, random_state=42)
        proj_raw = pca_raw.fit_transform(np.vstack([tan_h, tan_d_raw]))
        h_raw_2d = proj_raw[: len(tan_h)]
        d_raw_2d = proj_raw[len(tan_h) :]

        ax0 = axes[row, 0]
        ax0.scatter(h_raw_2d[y_h == 0, 0], h_raw_2d[y_h == 0, 1], c="#4A90E2", alpha=0.5, marker="o", label="Om - Neutru")
        ax0.scatter(h_raw_2d[y_h == 1, 0], h_raw_2d[y_h == 1, 1], c="#003366", alpha=0.8, marker="o", label="Om - Pozitiv")
        ax0.scatter(d_raw_2d[y_d == 0, 0], d_raw_2d[y_d == 0, 1], c="#F5A623", alpha=0.5, marker="^", label="Caine - Neutru")
        ax0.scatter(d_raw_2d[y_d == 1, 0], d_raw_2d[y_d == 1, 1], c="#B85D00", alpha=0.8, marker="^", label="Caine - Pozitiv")
        ax0.set_title(f"{title_prefix}: Nealiniat (Raw)")
        ax0.set_xlabel("PC1 Spatiu Tangent")
        ax0.set_ylabel("PC2 Spatiu Tangent")
        ax0.grid(True, linestyle="--", alpha=0.3)
        if row == 0:
            ax0.legend(loc="best", frameon=True)

        pca_ali = PCA(n_components=2, random_state=42)
        proj_ali = pca_ali.fit_transform(np.vstack([tan_h, tan_d_ali]))
        h_ali_2d = proj_ali[: len(tan_h)]
        d_ali_2d = proj_ali[len(tan_h) :]

        ax1 = axes[row, 1]
        ax1.scatter(h_ali_2d[y_h == 0, 0], h_ali_2d[y_h == 0, 1], c="#4A90E2", alpha=0.5, marker="o", label="Om - Neutru")
        ax1.scatter(h_ali_2d[y_h == 1, 0], h_ali_2d[y_h == 1, 1], c="#003366", alpha=0.8, marker="o", label="Om - Pozitiv")
        ax1.scatter(d_ali_2d[y_d == 0, 0], d_ali_2d[y_d == 0, 1], c="#F5A623", alpha=0.5, marker="^", label="Caine - Neutru")
        ax1.scatter(d_ali_2d[y_d == 1, 0], d_ali_2d[y_d == 1, 1], c="#B85D00", alpha=0.8, marker="^", label="Caine - Pozitiv")
        ax1.set_title(f"{title_prefix}: Aliniat Riemannian + Procrustes")
        ax1.set_xlabel("PC1 Spatiu Tangent")
        ax1.set_ylabel("PC2 Spatiu Tangent")
        ax1.grid(True, linestyle="--", alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_fig2_connectivity_matrices(real_data, out_path):
    roi_labels = ["Caud Stg", "Caud Dr", "NAcc Stg", "NAcc Dr"]
    y_h = real_data["y_human"]
    y_d = real_data["y_canine"]

    m_h = np.real(logm(mean_riemann(real_data["cov_h_aligned"][y_h == 1])))
    m_d_raw = np.real(logm(mean_riemann(real_data["cov_d_raw"][y_d == 1])))
    m_d_ali = np.real(logm(mean_riemann(real_data["cov_d_aligned"][y_d == 1])))

    matrices = [
        (m_h, "Om (ds003548) - Pozitiv Aliniat"),
        (m_d_raw, "Caine (Zenodo) - Pozitiv Nealiniat"),
        (m_d_ali, "Caine (Zenodo) - Pozitiv Aliniat"),
    ]

    vmax = max(np.abs(m).max() for m, _ in matrices)
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.0))

    for ax, (mat, title) in zip(axes, matrices):
        im = ax.imshow(mat, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
        ax.set_xticks(range(4))
        ax.set_yticks(range(4))
        ax.set_xticklabels(roi_labels, rotation=30, ha="right")
        ax.set_yticklabels(roi_labels)
        ax.set_title(title)
        for i in range(4):
            for j in range(4):
                ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=8, color="black")

    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.82, label="Conectivitate Log-Euclidiana")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig3_geodesic_and_metrics(syn_data, real_data, metrics, out_path):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))

    def pair_dists(cov_a, cov_b):
        m = min(len(cov_a), len(cov_b))
        return [distance(cov_a[i], cov_b[i], metric="riemann") for i in range(m)]

    d_syn_pre = pair_dists(
        syn_data["cov_h_raw"][syn_data["y_human"] == 1],
        syn_data["cov_d_raw"][syn_data["y_canine"] == 1],
    )
    d_syn_post = pair_dists(
        syn_data["cov_h_aligned"][syn_data["y_human"] == 1],
        syn_data["cov_d_aligned"][syn_data["y_canine"] == 1],
    )
    d_real_pre = pair_dists(
        real_data["cov_h_raw"][real_data["y_human"] == 1],
        real_data["cov_d_raw"][real_data["y_canine"] == 1],
    )
    d_real_post = pair_dists(
        real_data["cov_h_aligned"][real_data["y_human"] == 1],
        real_data["cov_d_aligned"][real_data["y_canine"] == 1],
    )

    ax0 = axes[0]
    bp = ax0.boxplot(
        [d_syn_pre, d_syn_post, d_real_pre, d_real_post],
        tick_labels=["Sintetic\nRaw", "Sintetic\nAliniat", "Real fMRI\nRaw", "Real fMRI\nAliniat"],
        patch_artist=True,
        widths=0.5,
    )
    colors = ["#D9534F", "#5CB85C", "#D9534F", "#5CB85C"]
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.75)
    ax0.set_ylabel("Distanta Geodezica Riemanniana d_R")
    ax0.set_title(
        f"Convergenta Geodezica (CI Sintetic={metrics['synthetic']['convergence_index_CI']:.2f}, "
        f"CI Real={metrics['real_fmri']['convergence_index_CI']:.2f})"
    )
    ax0.grid(True, axis="y", linestyle="--", alpha=0.3)

    ax1 = axes[1]
    labels = [
        "Zero-Shot\nMDM Raw",
        "Zero-Shot\nLDA Unaligned",
        "Zero-Shot\nRiemann MDM",
        "Few-Shot (15%)\nRiemann-Procrustes",
    ]
    syn_vals = [
        metrics["synthetic"]["zeroshot_acc_mdm_raw"] * 100,
        metrics["synthetic"]["zeroshot_acc_lda_unaligned"] * 100,
        metrics["synthetic"]["zeroshot_acc_riemann_mdm_aligned"] * 100,
        metrics["synthetic"]["fewshot_acc_riemann_aligned"] * 100,
    ]
    real_vals = [
        metrics["real_fmri"]["zeroshot_acc_mdm_raw"] * 100,
        metrics["real_fmri"]["zeroshot_acc_lda_unaligned"] * 100,
        metrics["real_fmri"]["zeroshot_acc_riemann_mdm_aligned"] * 100,
        metrics["real_fmri"]["fewshot_acc_riemann_aligned"] * 100,
    ]

    x = np.arange(len(labels))
    w = 0.35
    ax1.bar(x - w / 2, syn_vals, width=w, color="#2B5B84", label="Set Sintetic")
    ax1.bar(x + w / 2, real_vals, width=w, color="#E67E22", label="Set Real fMRI")
    ax1.axhline(50.0, color="gray", linestyle=":", linewidth=1.2, label="Nivel sansa (50%)")
    ax1.set_ylim(0, 112)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("Acuratete Clasificare (%)")
    ax1.set_title("Performanta Transferului Cross-Species")
    ax1.legend(loc="upper right")
    ax1.grid(True, axis="y", linestyle="--", alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close(fig)


def main():
    root = Path(__file__).resolve().parents[1]
    data_dir = root / "data"
    res_dir = root / "results"
    res_dir.mkdir(parents=True, exist_ok=True)

    syn_data = np.load(data_dir / "riemannian_features_synthetic.npz")
    real_data = np.load(data_dir / "riemannian_features_real.npz")
    with open(res_dir / "h1_validation_metrics.json", "r", encoding="utf-8") as f:
        metrics = json.load(f)

    plot_fig1_tangent_alignment(syn_data, real_data, res_dir / "fig1_riemannian_alignment_pca.png")
    plot_fig2_connectivity_matrices(real_data, res_dir / "fig2_caudate_connectivity_h1.png")
    plot_fig3_geodesic_and_metrics(syn_data, real_data, metrics, res_dir / "fig3_geodesic_distances_benchmark.png")
    print("Figurile au fost generate in directorul results/.")


if __name__ == "__main__":
    main()