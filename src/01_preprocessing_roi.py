
from pathlib import Path
import numpy as np
from scipy.signal import butter, sosfiltfilt


def bandpass_filter(signals, lowcut=0.02, highcut=0.25, fs=1.0, order=4):
    signals = np.asarray(signals, dtype=float)
    if signals.ndim != 3:
        raise ValueError("signals trebuie sa aiba forma (trialuri, canale, esantioane).")
    if not (0 < lowcut < highcut < fs / 2):
        raise ValueError("Frecventele trebuie sa respecte 0 < lowcut < highcut < fs/2.")
    sos = butter(order, [lowcut, highcut], btype="bandpass", fs=fs, output="sos")
    return sosfiltfilt(sos, signals, axis=-1)


def apply_roi_mask(full_signals, roi_indices):
    full_signals = np.asarray(full_signals)
    indices = np.asarray(roi_indices, dtype=int)
    if np.any(indices < 0) or np.any(indices >= full_signals.shape[1]):
        raise IndexError("Un indice ROI este in afara numarului de canale.")
    if len(np.unique(indices)) != len(indices):
        raise ValueError("Indicii ROI trebuie sa fie unici.")
    return full_signals[:, indices, :]


def zscore_normalize(signals, eps=1e-8):
    mean = np.mean(signals, axis=-1, keepdims=True)
    std = np.std(signals, axis=-1, keepdims=True)
    return (signals - mean) / np.maximum(std, eps)


def generate_synthetic_species_data(species="human", n_trials=80,
                                    n_samples=120, seed=42):
    """Genereaza semnale simulate cu o structura latenta comuna celor doua domenii."""
    if species not in {"human", "canine"}:
        raise ValueError("species trebuie sa fie 'human' sau 'canine'.")
    if n_trials < 4 or n_trials % 2:
        raise ValueError("n_trials trebuie sa fie par si cel putin 4.")
    if n_samples < 40:
        raise ValueError("Sunt necesare cel putin 40 de esantioane pentru filtrare.")

    rng = np.random.default_rng(seed)
    labels = np.tile([0, 1], n_trials // 2)
    rng.shuffle(labels)

    t = np.linspace(0, 1, n_samples, endpoint=False)
    base = np.vstack([
        np.sin(2 * np.pi * 0.08 * np.arange(n_samples)),
        np.cos(2 * np.pi * 0.11 * np.arange(n_samples)),
        np.sin(2 * np.pi * 0.16 * np.arange(n_samples) + 0.4),
        np.cos(2 * np.pi * 0.20 * np.arange(n_samples) + 0.7),
    ])
    base = base / (np.std(base, axis=1, keepdims=True) + 1e-8)

    if species == "human":
        mixing = np.array([[1.25, .18, .08, .03],
                           [.12, 1.10, .15, .05],
                           [.06, .13, 1.20, .16],
                           [.04, .07, .12, 1.05]])
        n_channels, roi_indices = 32, [4, 5, 12, 13]
    else:
        mixing = np.array([[1.75, .12, .05, .02],
                           [.08, 1.45, .11, .04],
                           [.04, .10, 1.60, .12],
                           [.03, .05, .09, 1.35]])
        n_channels, roi_indices = 16, [1, 2, 7, 8]

    full = rng.normal(0, 0.15, size=(n_trials, n_channels, n_samples))
    for i, label in enumerate(labels):
        latent = base + rng.normal(0, 0.35, size=(4, n_samples))
        if label == 1:
            reward_pattern = np.sin(2 * np.pi * 0.12 * np.arange(n_samples))
            latent[0] += 0.8 * reward_pattern
            latent[1] += 0.55 * reward_pattern
            latent[2] += 0.35 * reward_pattern
        full[i, roi_indices, :] = mixing @ latent + rng.normal(
            0, 0.08, size=(4, n_samples)
        )

    filtered = bandpass_filter(full, fs=1.0)
    roi = apply_roi_mask(filtered, roi_indices)
    roi = zscore_normalize(roi)
    return roi, labels, roi_indices


def main():
    out = Path(__file__).resolve().parents[1] / "data"
    out.mkdir(parents=True, exist_ok=True)
    x_h, y_h, idx_h = generate_synthetic_species_data("human", 80, 120, 42)
    x_d, y_d, idx_d = generate_synthetic_species_data("canine", 60, 120, 108)
    np.savez_compressed(out / "synthetic_roi_data.npz",
                        X_human=x_h, y_human=y_h, X_canine=x_d,
                        y_canine=y_d, roi_human=idx_h, roi_canine=idx_d)
    print("Set sintetic salvat. Aceste date sunt simulate, nu inregistrari biologice reale.")
    print("Human:", x_h.shape, "Canine:", x_d.shape)


if __name__ == "__main__":
    main()
