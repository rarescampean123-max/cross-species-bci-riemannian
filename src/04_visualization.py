
"""Figuri pentru experimentul sintetic reproductibil."""
from pathlib import Path
import json
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from riemann_alignment import tangent_features


def main():
    base = Path(__file__).resolve().parents[1]
    data = np.load(base / "data" / "riemannian_features.npz")
    with (base / "results" / "h1_validation_metrics.json").open(encoding="utf-8") as f:
        results = json.load(f)["synthetic_experiment"]

    ch0, cd0 = data["cov_human_raw"], data["cov_canine_raw"]
    ch1, cd1 = data["cov_human_ea"], data["cov_canine_ea"]
    yh, yd = data["y_human"], data["y_canine"]
    identity = np.eye(ch1.shape[1])

    raw = np.vstack([tangent_features(ch0), tangent_features(cd0)])
    aligned = np.vstack([tangent_features(ch1, identity), tangent_features(cd1, identity)])
    p_raw = PCA(n_components=2).fit_transform(raw)
    p_ea = PCA(n_components=2).fit_transform(aligned)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), dpi=220)
    for ax, points, title in [
        (axes[0], p_raw, "Inainte de aliniere (RAW)"),
        (axes[1], p_ea, "Dupa aliniere Euclidiana (EA)")
    ]:
        n = len(yh)
        ax.scatter(points[:n][yh == 0, 0], points[:n][yh == 0, 1], label="Om - clasa 0", marker="o")
        ax.scatter(points[:n][yh == 1, 0], points[:n][yh == 1, 1], label="Om - clasa 1", marker="^")
        ax.scatter(points[n:][yd == 0, 0], points[n:][yd == 0, 1], label="Caine simulat - clasa 0", marker="o")
        ax.scatter(points[n:][yd == 1, 0], points[n:][yd == 1, 1], label="Caine simulat - clasa 1", marker="^")
        ax.set_title(title)
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        ax.grid(alpha=.3)
        ax.legend(fontsize=7)
    fig.suptitle("PCA in spatiul tangent - date simulate")
    fig.tight_layout()
    fig.savefig(base / "results" / "fig1_pca_alignment.png")
    plt.close(fig)

    dh = np.mean(ch1[yh == 1], axis=0) - np.mean(ch1[yh == 0], axis=0)
    dd = np.mean(cd1[yd == 1], axis=0) - np.mean(cd1[yd == 0], axis=0)
    vmax = max(np.abs(dh).max(), np.abs(dd).max())
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), dpi=220)
    for ax, mat, title in [(axes[0], dh, "Om - simulat"), (axes[1], dd, "Caine - simulat")]:
        im = ax.imshow(mat, cmap="coolwarm", vmin=-vmax, vmax=vmax)
        ax.set_title(title)
        ax.set_xlabel("ROI")
        ax.set_ylabel("ROI")
    fig.colorbar(im, ax=axes, label="Diferenta de covarianta")
    fig.suptitle("Amprenta diferentiala de conectivitate - date simulate")
    fig.tight_layout()
    fig.savefig(base / "results" / "fig2_delta_connectivity.png")
    plt.close(fig)

    with (base / "results" / "h1_validation_metrics.json").open(encoding="utf-8") as f:
        full = json.load(f)
    null = np.asarray(full["permutation_null"])
    fig, ax = plt.subplots(figsize=(7, 4), dpi=220)
    ax.hist(null, bins=25, edgecolor="black", alpha=.75)
    ax.axvline(results["topological_correlation_r"], linestyle="--",
               label=f"r observat = {results['topological_correlation_r']:.3f}")
    ax.set_xlabel("Corelatie Pearson")
    ax.set_ylabel("Frecventa")
    ax.set_title("Distributia nula - test de permutare, date simulate")
    ax.legend()
    fig.tight_layout()
    fig.savefig(base / "results" / "fig3_permutation.png")
    plt.close(fig)
    print("Figurile au fost salvate in results/.")


if __name__ == "__main__":
    main()
