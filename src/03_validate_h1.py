from __future__ import annotations

from dataclasses import dataclass
import importlib.util
from pathlib import Path

import numpy as np
from pyriemann.classification import MDM
from pyriemann.geometry.base import invsqrtm
from pyriemann.geometry.mean import mean_riemann
from pyriemann.tangentspace import TangentSpace
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit


def _load_alignment_module():
    mod_path = Path(__file__).resolve().parent / "02_riemannian_alignment.py"
    spec = importlib.util.spec_from_file_location("riemannian_alignment_02", mod_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load module from {mod_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_ra = _load_alignment_module()
align_unsupervised_frechet = _ra.align_unsupervised_frechet
apply_tangent_rotation_spd = _ra.apply_tangent_rotation_spd
compute_convergence_index = _ra.compute_convergence_index
compute_ledoit_wolf_spd = _ra.compute_ledoit_wolf_spd
fit_procrustes_rotation = _ra.fit_procrustes_rotation
mean_inter_species_geodesic_distance = _ra.mean_inter_species_geodesic_distance


@dataclass
class ValidationSummary:
    n_source: int
    n_target: int
    d_before: float
    d_after: float
    convergence_index: float
    fingerprint_r: float
    perm_p_value: float
    zero_shot_mdm_raw: float
    zero_shot_lda_unaligned: float
    zero_shot_riemann_mdm: float
    few_shot_acc_mean: float
    few_shot_acc_std: float
    few_shot_auc_mean: float


def log_euclidean_fingerprint(cov_matrices: np.ndarray) -> np.ndarray:
    log_matrices = []

    for cov in cov_matrices:
        cov = 0.5 * (cov + cov.T)
        eigvals, eigvecs = np.linalg.eigh(cov)
        eigvals = np.clip(eigvals, 1e-12, None)
        log_cov = (eigvecs * np.log(eigvals)) @ eigvecs.T
        log_matrices.append(log_cov)

    mean_log = np.mean(log_matrices, axis=0)
    upper_indices = np.triu_indices(mean_log.shape[0], k=1)
    return mean_log[upper_indices]


def permutation_corr_test(
    vector_a: np.ndarray,
    vector_b: np.ndarray,
    n_permutations: int = 2000,
    seed: int = 42,
) -> tuple[float, float]:
    if vector_a.shape != vector_b.shape:
        raise ValueError("Fingerprint vectors must have the same shape.")
    if vector_a.size < 2:
        raise ValueError("Fingerprint vectors must contain at least two values.")
    if np.std(vector_a) == 0.0 or np.std(vector_b) == 0.0:
        return 0.0, 1.0

    observed = float(np.corrcoef(vector_a, vector_b)[0, 1])
    rng = np.random.default_rng(seed)
    extreme = 0

    for _ in range(n_permutations):
        permuted = rng.permutation(vector_b)
        value = float(np.corrcoef(vector_a, permuted)[0, 1])
        if abs(value) >= abs(observed):
            extreme += 1

    return observed, float((extreme + 1) / (n_permutations + 1))


def _positive_class_score(
    distances: np.ndarray,
    classes: np.ndarray,
    positive_class: int = 1,
) -> np.ndarray:
    pos_idx = np.flatnonzero(classes == positive_class)
    neg_idx = np.flatnonzero(classes != positive_class)

    if len(pos_idx) != 1 or len(neg_idx) != 1:
        raise ValueError("Binary classifier with requested positive class required.")

    return distances[:, neg_idx[0]] - distances[:, pos_idx[0]]


def evaluate_cross_species_no_leakage(
    cov_source: np.ndarray,
    y_source: np.ndarray,
    cov_target: np.ndarray,
    y_target: np.ndarray,
    calib_fraction: float = 0.15,
    n_splits: int = 10,
    n_permutations: int = 2000,
    seed: int = 42,
) -> ValidationSummary:
    if len(cov_source) != len(y_source):
        raise ValueError("Source covariance and label counts do not match.")
    if len(cov_target) != len(y_target):
        raise ValueError("Target covariance and label counts do not match.")
    if not 0.0 < calib_fraction < 1.0:
        raise ValueError("calib_fraction must be between 0 and 1.")

    d_before = mean_inter_species_geodesic_distance(cov_source, cov_target)
    source_zero, target_zero, _, _ = align_unsupervised_frechet(cov_source, cov_target)
    d_after = mean_inter_species_geodesic_distance(source_zero, target_zero)
    convergence_index = compute_convergence_index(d_before, d_after)

    fingerprint_r, perm_p_value = permutation_corr_test(
        log_euclidean_fingerprint(source_zero),
        log_euclidean_fingerprint(target_zero),
        n_permutations=n_permutations,
        seed=seed,
    )

    mdm_raw = MDM(metric="riemann").fit(cov_source, y_source)
    accuracy_mdm_raw = float(accuracy_score(y_target, mdm_raw.predict(cov_target)))

    ts_raw = TangentSpace(metric="riemann")
    tangent_source_raw = ts_raw.fit_transform(cov_source)
    tangent_target_raw = ts_raw.transform(cov_target)
    lda_raw = LinearDiscriminantAnalysis().fit(tangent_source_raw, y_source)
    accuracy_lda_raw = float(
        accuracy_score(y_target, lda_raw.predict(tangent_target_raw))
    )

    mdm_zero = MDM(metric="riemann").fit(source_zero, y_source)
    accuracy_zero = float(accuracy_score(y_target, mdm_zero.predict(target_zero)))

    splitter = StratifiedShuffleSplit(
        n_splits=n_splits,
        test_size=1.0 - calib_fraction,
        random_state=seed,
    )

    few_shot_accuracies = []
    few_shot_aucs = []

    for calibration_indices, test_indices in splitter.split(cov_target, y_target):
        cov_calib_raw = cov_target[calibration_indices]
        y_calib = y_target[calibration_indices]
        cov_test_raw = cov_target[test_indices]
        y_test = y_target[test_indices]

        # Media de centrare estimata doar pe calibrare, fara test
        source_centered, calib_centered, _, _ = align_unsupervised_frechet(
            cov_source, cov_calib_raw
        )
        inv_sqrt_calib = invsqrtm(mean_riemann(cov_calib_raw))
        test_centered = np.einsum(
            "ab,nbc,cd->nad", inv_sqrt_calib, cov_test_raw, inv_sqrt_calib
        )
        test_centered = 0.5 * (test_centered + np.swapaxes(test_centered, 1, 2))

        rotation = fit_procrustes_rotation(
            source_centered, y_source, calib_centered, y_calib
        )
        test_rotated = apply_tangent_rotation_spd(test_centered, rotation)

        mdm_few_shot = MDM(metric="riemann").fit(source_centered, y_source)
        few_shot_accuracies.append(
            float(accuracy_score(y_test, mdm_few_shot.predict(test_rotated)))
        )

        if len(np.unique(y_test)) == 2:
            scores = _positive_class_score(
                mdm_few_shot.transform(test_rotated),
                mdm_few_shot.classes_,
                positive_class=1,
            )
            few_shot_aucs.append(float(roc_auc_score(y_test, scores)))

    return ValidationSummary(
        n_source=int(len(y_source)),
        n_target=int(len(y_target)),
        d_before=d_before,
        d_after=d_after,
        convergence_index=convergence_index,
        fingerprint_r=fingerprint_r,
        perm_p_value=perm_p_value,
        zero_shot_mdm_raw=accuracy_mdm_raw,
        zero_shot_lda_unaligned=accuracy_lda_raw,
        zero_shot_riemann_mdm=accuracy_zero,
        few_shot_acc_mean=float(np.mean(few_shot_accuracies)),
        few_shot_acc_std=float(np.std(few_shot_accuracies)),
        few_shot_auc_mean=float(np.mean(few_shot_aucs)) if few_shot_aucs else float("nan"),
    )


def print_summary(
    label: str,
    summary: ValidationSummary,
    pilot_note: str | None = None,
) -> None:
    print(label)
    if pilot_note:
        print(pilot_note)

    print(f"Epochs (source / target): {summary.n_source} / {summary.n_target}")
    print(
        f"Geodesic distance raw / aligned: "
        f"{summary.d_before:.4f} / {summary.d_after:.4f}"
    )
    print(f"Convergence Index: {summary.convergence_index:.4f}")
    # CI arata normalizarea distributiei globale, nu conservarea sigura a codarii de clasa
    print(
        f"Fingerprint correlation / permutation p-value: "
        f"{summary.fingerprint_r:.4f} / {summary.perm_p_value:.4f}"
    )
    print(f"Zero-Shot MDM Raw: {summary.zero_shot_mdm_raw * 100:.1f}%")
    print(f"Zero-Shot LDA Unaligned: {summary.zero_shot_lda_unaligned * 100:.1f}%")
    print(f"Zero-Shot Riemann MDM: {summary.zero_shot_riemann_mdm * 100:.1f}%")
    print(
        f"Few-Shot 15% calibration / 85% test: "
        f"{summary.few_shot_acc_mean * 100:.1f}% "
        f"(+/- {summary.few_shot_acc_std * 100:.1f}%), "
        f"AUC={summary.few_shot_auc_mean:.4f}"
    )


if __name__ == "__main__":
    rng = np.random.default_rng(123)
    n_source, n_target, n_channels, n_times = 80, 60, 4, 120

    y_source = np.array([0] * (n_source // 2) + [1] * (n_source // 2))
    y_target = np.array([0] * (n_target // 2) + [1] * (n_target // 2))

    raw_source = rng.standard_normal((n_source, n_channels, n_times))
    raw_target = rng.standard_normal((n_target, n_channels, n_times)) * 2.5

    for idx in range(n_source):
        if y_source[idx] == 1:
            raw_source[idx, 0] += 0.8 * raw_source[idx, 2]

    for idx in range(n_target):
        if y_target[idx] == 1:
            raw_target[idx, 2] += 0.8 * raw_target[idx, 0]

    result = evaluate_cross_species_no_leakage(
        compute_ledoit_wolf_spd(raw_source),
        y_source,
        compute_ledoit_wolf_spd(raw_target),
        y_target,
        seed=42,
    )
    print_summary("Synthetic control benchmark", result)