from __future__ import annotations

from typing import Tuple

import numpy as np
from pyriemann.geometry.base import invsqrtm
from pyriemann.geometry.distance import distance
from pyriemann.geometry.mean import mean_riemann
from pyriemann.tangentspace import TangentSpace
from scipy.linalg import orthogonal_procrustes
from sklearn.covariance import LedoitWolf


def compute_ledoit_wolf_spd(epochs: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    if epochs.ndim != 3:
        raise ValueError("Expected an array with shape (N, C, T).")

    n_epochs, n_channels, _ = epochs.shape
    spd_matrices = np.empty((n_epochs, n_channels, n_channels), dtype=np.float64)
    estimator = LedoitWolf(assume_centered=False)
    identity = np.eye(n_channels, dtype=np.float64)

    for idx in range(n_epochs):
        estimator.fit(epochs[idx].T)
        cov = estimator.covariance_.astype(np.float64)
        cov = 0.5 * (cov + cov.T) + eps * identity
        spd_matrices[idx] = cov

    return spd_matrices


def center_spd_domains(
    cov_source: np.ndarray,
    cov_target: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if cov_source.ndim != 3 or cov_target.ndim != 3:
        raise ValueError("Source and target must have shape (N, C, C).")
    if cov_source.shape[1:] != cov_target.shape[1:]:
        raise ValueError("Source and target must have the same matrix dimensions.")

    # Media Frechet calculata fara etichete de test
    mean_source = mean_riemann(cov_source)
    mean_target = mean_riemann(cov_target)

    inv_sqrt_source = invsqrtm(mean_source)
    inv_sqrt_target = invsqrtm(mean_target)

    source_centered = np.einsum(
        "ab,nbc,cd->nad", inv_sqrt_source, cov_source, inv_sqrt_source
    )
    target_centered = np.einsum(
        "ab,nbc,cd->nad", inv_sqrt_target, cov_target, inv_sqrt_target
    )

    source_centered = 0.5 * (source_centered + np.swapaxes(source_centered, 1, 2))
    target_centered = 0.5 * (target_centered + np.swapaxes(target_centered, 1, 2))

    return source_centered, target_centered, mean_source, mean_target


def align_unsupervised_frechet(
    cov_source: np.ndarray,
    cov_target: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    return center_spd_domains(cov_source, cov_target)


def fit_procrustes_rotation(
    cov_source_centered: np.ndarray,
    y_source: np.ndarray,
    cov_target_calib_centered: np.ndarray,
    y_target_calib: np.ndarray,
) -> np.ndarray:
    if len(cov_source_centered) != len(y_source):
        raise ValueError("Source covariance and label counts do not match.")
    if len(cov_target_calib_centered) != len(y_target_calib):
        raise ValueError("Calibration covariance and label counts do not match.")

    ts_source = TangentSpace(metric="riemann").fit_transform(cov_source_centered)
    ts_target = TangentSpace(metric="riemann").fit_transform(cov_target_calib_centered)

    classes = np.unique(y_source)
    if len(classes) < 2:
        raise ValueError("At least two source classes are required.")

    source_means = []
    target_means = []

    for cls in classes:
        source_mask = y_source == cls
        target_mask = y_target_calib == cls

        if not np.any(source_mask):
            raise ValueError(f"Class {cls} is missing from source data.")
        if not np.any(target_mask):
            raise ValueError(f"Class {cls} is missing from calibration data.")

        source_means.append(ts_source[source_mask].mean(axis=0))
        target_means.append(ts_target[target_mask].mean(axis=0))

    # Rotatia se potriveste exclusiv pe setul de calibrare
    rotation, _ = orthogonal_procrustes(
        np.vstack(target_means), np.vstack(source_means)
    )
    return rotation


def apply_tangent_rotation_spd(
    cov_target_centered: np.ndarray,
    rotation: np.ndarray,
) -> np.ndarray:
    ts_model = TangentSpace(metric="riemann")
    ts_target = ts_model.fit_transform(cov_target_centered)

    if rotation.shape != (ts_target.shape[1], ts_target.shape[1]):
        raise ValueError("Rotation matrix has an incompatible shape.")

    cov_rotated = ts_model.inverse_transform(ts_target @ rotation)
    return 0.5 * (cov_rotated + np.swapaxes(cov_rotated, 1, 2))


def mean_inter_species_geodesic_distance(
    cov_source: np.ndarray,
    cov_target: np.ndarray,
) -> float:
    return float(
        distance(mean_riemann(cov_source), mean_riemann(cov_target), metric="riemann")
    )


def compute_convergence_index(d_before: float, d_after: float) -> float:
    if d_before <= 0.0:
        raise ValueError("d_before must be strictly positive.")
    return float(1.0 - d_after / d_before)