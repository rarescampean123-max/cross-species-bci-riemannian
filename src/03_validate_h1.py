
"""Validare reproductibila pe date SIMULATE; nu este validare neurobiologica reala."""
from pathlib import Path
import json
import numpy as np
from sklearn.metrics import accuracy_score
from riemann_alignment import riemannian_mean, riemannian_distance


def delta_connectivity(covs, labels):
    return np.mean(covs[labels == 1], axis=0) - np.mean(covs[labels == 0], axis=0)


def upper_vector(matrix):
    return matrix[np.triu_indices_from(matrix)]


def pearson(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def permutation_test(covs_d, labels_d, reference_delta, observed_r, n_perm=1000, seed=123):
    rng = np.random.default_rng(seed)
    null = np.empty(n_perm)
    for i in range(n_perm):
        perm_labels = rng.permutation(labels_d)
        delta = delta_connectivity(covs_d, perm_labels)
        null[i] = pearson(reference_delta, upper_vector(delta))
    p = (np.sum(np.abs(null) >= abs(observed_r)) + 1) / (n_perm + 1)
    return float(p), null


def mdm_predict(train_covs, train_y, test_covs):
    classes = np.unique(train_y)
    means = {c: riemannian_mean(train_covs[train_y == c]) for c in classes}
    predictions = []
    for cov in test_covs:
        distances = [riemannian_distance(cov, means[c]) for c in classes]
        predictions.append(classes[int(np.argmin(distances))])
    return np.asarray(predictions)


def evaluate(c_h_raw, y_h, c_d_raw, y_d, c_h_ea, c_d_ea, n_perm=1000):
    mean_hr = riemannian_mean(c_h_ea[y_h == 1])
    mean_hn = riemannian_mean(c_h_ea[y_h == 0])
    mean_dr = riemannian_mean(c_d_ea[y_d == 1])
    dist_raw = riemannian_distance(
        riemannian_mean(c_h_raw[y_h == 1]),
        riemannian_mean(c_d_raw[y_d == 1])
    )
    dist_ea = riemannian_distance(mean_hr, mean_dr)
    intra_h = riemannian_distance(mean_hr, mean_hn)
    ci = dist_ea / max(intra_h, 1e-12)

    delta_h = delta_connectivity(c_h_ea, y_h)
    delta_d = delta_connectivity(c_d_ea, y_d)
    vec_h, vec_d = upper_vector(delta_h), upper_vector(delta_d)
    r = pearson(vec_h, vec_d)
    p, null = permutation_test(c_d_ea, y_d, vec_h, r, n_perm=n_perm)

    pred_raw = mdm_predict(c_h_raw, y_h, c_d_raw)
    pred_ea = mdm_predict(c_h_ea, y_h, c_d_ea)
    return {
        "dist_inter_raw": dist_raw,
        "dist_inter_ea": dist_ea,
        "distance_reduction_pct": (1 - dist_ea / max(dist_raw, 1e-12)) * 100,
        "dist_intra_human": intra_h,
        "conservation_index": ci,
        "topological_correlation_r": r,
        "permutation_p_value": p,
        "zero_shot_mdm_raw_accuracy_pct": accuracy_score(y_d, pred_raw) * 100,
        "zero_shot_mdm_ea_accuracy_pct": accuracy_score(y_d, pred_ea) * 100,
        "n_permutations": n_perm,
        "interpretation": "Rezultate pe date simulate; nu demonstreaza conservare biologica reala."
    }, null


def main():
    base = Path(__file__).resolve().parents[1]
    d = np.load(base / "data" / "riemannian_features.npz")
    metrics, null = evaluate(
        d["cov_human_raw"], d["y_human"], d["cov_canine_raw"], d["y_canine"],
        d["cov_human_ea"], d["cov_canine_ea"]
    )
    out = base / "results" / "h1_validation_metrics.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        json.dump({"synthetic_experiment": metrics,
                   "permutation_null": null.tolist()}, f, indent=2)
    for key, value in metrics.items():
        print(f"{key}: {value}")
    print("Metricile au fost salvate in", out)


if __name__ == "__main__":
    main()
