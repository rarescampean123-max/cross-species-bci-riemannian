
"""Covarianta SPD, aliniere euclidiana si distante Riemanniene."""
from pathlib import Path
import numpy as np
from scipy.linalg import fractional_matrix_power, logm, expm
from sklearn.covariance import LedoitWolf


def _sym(a):
    return (a + a.T) / 2.0


def compute_spd_covariances(signals):
    signals = np.asarray(signals, dtype=float)
    if signals.ndim != 3:
        raise ValueError("signals trebuie sa aiba forma (trialuri, canale, esantioane).")
    covs = []
    for trial in signals:
        cov = LedoitWolf().fit(trial.T).covariance_
        cov = _sym(cov)
        min_eig = np.linalg.eigvalsh(cov).min()
        if min_eig <= 0:
            cov += (abs(min_eig) + 1e-9) * np.eye(cov.shape[0])
        covs.append(cov)
    return np.asarray(covs)


def euclidean_alignment(cov_matrices, reference_mean=None):
    covs = np.asarray(cov_matrices, dtype=float)
    mean_cov = np.mean(covs, axis=0) if reference_mean is None else np.asarray(reference_mean)
    inv_sqrt = fractional_matrix_power(mean_cov, -0.5)
    inv_sqrt = np.real_if_close(inv_sqrt).astype(float)
    aligned = np.einsum("ij,njk,kl->nil", inv_sqrt, covs, inv_sqrt)
    return np.asarray([_sym(c) for c in aligned]), mean_cov


def riemannian_distance(a, b):
    a_inv_sqrt = fractional_matrix_power(a, -0.5)
    middle = _sym(a_inv_sqrt @ b @ a_inv_sqrt)
    eig = np.linalg.eigvalsh(middle)
    eig = np.maximum(eig, 1e-12)
    return float(np.linalg.norm(np.log(eig)))


def riemannian_mean(covariances, max_iter=50, tol=1e-8):
    covs = np.asarray(covariances, dtype=float)
    mean = _sym(np.mean(covs, axis=0))
    for _ in range(max_iter):
        inv_sqrt = fractional_matrix_power(mean, -0.5)
        sqrt = fractional_matrix_power(mean, 0.5)
        tangent = np.zeros_like(mean)
        for cov in covs:
            tangent += np.real_if_close(logm(_sym(inv_sqrt @ cov @ inv_sqrt))).real
        tangent /= len(covs)
        if np.linalg.norm(tangent, "fro") < tol:
            break
        mean = _sym(np.real_if_close(sqrt @ expm(tangent) @ sqrt).real)
    return mean


def tangent_features(covariances, reference=None):
    covs = np.asarray(covariances)
    if reference is None:
        reference = riemannian_mean(covs)
    inv_sqrt = fractional_matrix_power(reference, -0.5)
    features = []
    for cov in covs:
        tangent = np.real_if_close(logm(_sym(inv_sqrt @ cov @ inv_sqrt))).real
        values = []
        for i in range(tangent.shape[0]):
            for j in range(i, tangent.shape[1]):
                values.append(tangent[i, j] if i == j else np.sqrt(2) * tangent[i, j])
        features.append(values)
    return np.asarray(features)


def save_features(path, cov_h_raw, cov_d_raw, cov_h_ea, cov_d_ea,
                  feat_h, feat_d, y_h, y_d):
    np.savez_compressed(path, cov_human_raw=cov_h_raw, cov_canine_raw=cov_d_raw,
                        cov_human_ea=cov_h_ea, cov_canine_ea=cov_d_ea,
                        features_human_ea=feat_h, features_canine_ea=feat_d,
                        y_human=y_h, y_canine=y_d)


def main():
    base = Path(__file__).resolve().parents[1]
    data = np.load(base / "data" / "synthetic_roi_data.npz")
    x_h, y_h = data["X_human"], data["y_human"]
    x_d, y_d = data["X_canine"], data["y_canine"]
    c_h, c_d = compute_spd_covariances(x_h), compute_spd_covariances(x_d)
    c_h_ea, mean_h = euclidean_alignment(c_h)
    c_d_ea, mean_d = euclidean_alignment(c_d)
    identity = np.eye(c_h.shape[1])
    err_h = np.linalg.norm(c_h_ea.mean(axis=0) - identity, ord="fro")
    err_d = np.linalg.norm(c_d_ea.mean(axis=0) - identity, ord="fro")
    f_h = tangent_features(c_h_ea, identity)
    f_d = tangent_features(c_d_ea, identity)
    save_features(base / "data" / "riemannian_features.npz",
                  c_h, c_d, c_h_ea, c_d_ea, f_h, f_d, y_h, y_d)
    print(f"Eroare centru EA human: {err_h:.3e}")
    print(f"Eroare centru EA canine: {err_d:.3e}")
    print("Trasaturi tangent:", f_h.shape, f_d.shape)


if __name__ == "__main__":
    main()
