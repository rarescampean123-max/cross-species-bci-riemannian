from pathlib import Path
import numpy as np
import pandas as pd
import nibabel as nib
from scipy.signal import butter, filtfilt
from nilearn import datasets
from nilearn.maskers import NiftiLabelsMasker


def bandpass_filter(data, tr, lowcut=0.015, highcut=0.20, order=4):
    # Filtru trece-banda Butterworth pentru izolarea oscilatiilor hemodinamice BOLD
    fs = 1.0 / tr
    nyq = 0.5 * fs
    low = max(lowcut / nyq, 0.005)
    high = min(highcut / nyq, 0.95)
    b, a = butter(order, [low, high], btype="band")
    padlen = min(3 * max(len(a), len(b)), data.shape[-1] - 1)
    return filtfilt(b, a, data, axis=-1, padlen=padlen)


def zscore_normalize(epochs):
    mean = epochs.mean(axis=-1, keepdims=True)
    std = epochs.std(axis=-1, keepdims=True) + 1e-8
    return (epochs - mean) / std


def generate_synthetic_data(seed=42):
    # Genereaza setul artificial calibrat (om vs caine cu scalare si permutare canale)
    rng = np.random.default_rng(seed)
    t_len = 120
    t = np.arange(t_len)

    def make_species(n_trials, mix_matrix, scale, permute=False):
        X = np.zeros((n_trials, 4, t_len), dtype=np.float64)
        y = np.array([0] * (n_trials // 2) + [1] * (n_trials - n_trials // 2), dtype=np.int64)
        for i, label in enumerate(y):
            base = rng.normal(0.0, 0.4, size=(4, t_len))
            slow_osc = np.sin(2.0 * np.pi * 0.08 * t + rng.uniform(0, 2 * np.pi))
            base += 0.35 * slow_osc
            if label == 1:
                # Cuplaj functional fronto-striatal in starea de recompensa
                reward_sig = np.sin(2.0 * np.pi * 0.11 * t)
                base[0] += 0.85 * reward_sig
                base[2] += 0.80 * reward_sig
                base[1] += 0.75 * reward_sig
                base[3] += 0.75 * reward_sig
            mixed = scale * (mix_matrix @ base) + rng.normal(0.0, 0.15, size=(4, t_len))
            if permute:
                mixed = mixed[[2, 0, 3, 1], :]
            X[i] = bandpass_filter(mixed, tr=1.0)
        return zscore_normalize(X), y

    mix_h = np.eye(4) + 0.12 * rng.normal(size=(4, 4))
    mix_d = np.array([
        [1.4, -0.5, 0.3, 0.2],
        [0.4, 1.3, -0.4, 0.3],
        [-0.3, 0.4, 1.5, -0.2],
        [0.2, -0.3, 0.4, 1.2],
    ])
    X_h, y_h = make_species(80, mix_h, scale=1.0, permute=False)
    X_d, y_d = make_species(60, mix_d, scale=2.5, permute=True)
    return X_h, y_h, X_d, y_d


def extract_human_ds003548(data_dir, target_len=14):
    # Extrage seriile BOLD reale umane pe 4 ROI subcorticale (Caudat Stg/Dr, NAcc Stg/Dr)
    atlas = datasets.fetch_atlas_harvard_oxford("sub-maxprob-thr25-2mm")
    labels = [lbl.decode("utf-8") if isinstance(lbl, bytes) else str(lbl) for lbl in atlas.labels]
    roi_names = ["Left Caudate", "Right Caudate", "Left Accumbens", "Right Accumbens"]
    roi_indices = [labels.index(name) - 1 for name in roi_names]

    masker = NiftiLabelsMasker(
        labels_img=atlas.maps,
        standardize="zscore_sample",
        detrend=True,
        low_pass=0.20,
        high_pass=0.01,
        t_r=2.0,
        verbose=0,
    )

    epochs_list, y_list = [], []
    hrf_shift_vols = 2  # Intarziere hemodinamica (~4s la TR=2.0s)

    for sub in ["sub-01", "sub-02"]:
        for run in range(1, 6):
            bold_path = data_dir / sub / "func" / f"{sub}_task-emotionalfaces_run-{run}_bold.nii.gz"
            ev_path = data_dir / f"task-emotionalfaces_run-{run}_events.tsv"
            if not bold_path.exists() or not ev_path.exists():
                continue

            ts_all = masker.fit_transform(str(bold_path))
            ts_roi = ts_all[:, roi_indices].T
            n_vols = ts_roi.shape[1]

            events = pd.read_csv(ev_path, sep="\t")
            for _, row in events.iterrows():
                cond = str(row["trial_type"]).strip().lower()
                if cond not in ("happy", "neutral"):
                    continue
                label = 1 if cond == "happy" else 0
                start_vol = int(round(float(row["onset"]) / 2.0)) + hrf_shift_vols
                end_vol = start_vol + target_len
                if end_vol <= n_vols:
                    epochs_list.append(ts_roi[:, start_vol:end_vol])
                    y_list.append(label)

    return zscore_normalize(np.array(epochs_list, dtype=np.float64)), np.array(y_list, dtype=np.int64)


def build_canine_subcortical_masks(shape):
    # Masti sferice simetrice pe regiunea fronto-striatala canina (Caudat Stg/Dr, NAcc Stg/Dr)
    gx, gy, gz = np.ogrid[:shape[0], :shape[1], :shape[2]]
    centers = [
        (56, 66, 11),  # Caudat Stang
        (68, 66, 11),  # Caudat Drept
        (57, 68, 8),   # NAcc Stang
        (67, 68, 8),   # NAcc Drept
    ]
    masks = []
    radius_sq = 3.0 ** 2
    for cx, cy, cz in centers:
        dist_sq = (gx - cx) ** 2 + (gy - cy) ** 2 + ((gz - cz) * 1.6) ** 2
        masks.append(dist_sq <= radius_sq)
    return masks


def extract_canine_zenodo(zenodo_dir, target_len=14):
    # Extrage seriile BOLD reale canine din Exp01_raw (sub-01..sub-08, type=1 vs type=3)
    raw_dir = zenodo_dir / "raw"
    onsets_path = raw_dir / "onsets.xlsx"
    sheets = {s: pd.read_excel(onsets_path, sheet_name=s) for s in ["type1", "type2", "type3"]}

    masks = None
    epochs_list, y_list = [], []
    hrf_shift_vols = 2  # Intarziere hemodinamica (~3.5s la TR=1.75s)

    for sub_dir in sorted(raw_dir.glob("sub-*")):
        if not sub_dir.is_dir():
            continue
        for nii_path in sorted(sub_dir.glob("*_bold.nii.gz")):
            if nii_path.name.startswith("._"):
                continue
            sheet_key = next((k for k in ["type1", "type2", "type3"] if k in nii_path.name), None)
            if sheet_key is None:
                continue

            vol = nib.load(str(nii_path)).get_fdata(dtype=np.float64)
            if masks is None:
                masks = build_canine_subcortical_masks(vol.shape[:3])

            n_vols = vol.shape[3]
            ts_roi = np.zeros((4, n_vols), dtype=np.float64)
            for ch, m in enumerate(masks):
                ts_roi[ch] = vol[m].mean(axis=0)

            ts_roi = bandpass_filter(ts_roi, tr=1.75, lowcut=0.015, highcut=0.22)
            ts_roi = (ts_roi - ts_roi.mean(axis=-1, keepdims=True)) / (ts_roi.std(axis=-1, keepdims=True) + 1e-8)

            df_ev = sheets[sheet_key].reset_index(drop=True)
            df_ev["vol_idx"] = df_ev.index
            df_ev["grp"] = (df_ev["type"] != df_ev["type"].shift()).cumsum()

            for _, grp_df in df_ev.groupby("grp"):
                t_val = int(grp_df["type"].iloc[0])
                if t_val not in (1, 3):
                    continue
                label = 1 if t_val == 1 else 0
                start_vol = int(grp_df["vol_idx"].iloc[0]) + hrf_shift_vols
                end_vol = start_vol + target_len
                if end_vol <= n_vols:
                    epochs_list.append(ts_roi[:, start_vol:end_vol])
                    y_list.append(label)

    return zscore_normalize(np.array(epochs_list, dtype=np.float64)), np.array(y_list, dtype=np.int64)


def main():
    root = Path(__file__).resolve().parents[1]
    data_dir = root / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    # 1. Generare set sintetic
    Xs_h, ys_h, Xs_d, ys_d = generate_synthetic_data(seed=42)
    np.savez_compressed(
        data_dir / "synthetic_roi_data.npz",
        X_human=Xs_h,
        y_human=ys_h,
        X_canine=Xs_d,
        y_canine=ys_d,
    )
    print(f"Set sintetic salvat: Human {Xs_h.shape}, Canine {Xs_d.shape}")

    # 2. Extragere set real fMRI
    Xr_h, yr_h = extract_human_ds003548(data_dir / "ds003548", target_len=14)
    Xr_d, yr_d = extract_canine_zenodo(data_dir / "Exp01_raw", target_len=14)
    np.savez_compressed(
        data_dir / "real_fmri_roi_data.npz",
        X_human=Xr_h,
        y_human=yr_h,
        X_canine=Xr_d,
        y_canine=yr_d,
    )
    print(f"Set real fMRI salvat: Human {Xr_h.shape} (clase {np.bincount(yr_h)}), Canine {Xr_d.shape} (clase {np.bincount(yr_d)})")


if __name__ == "__main__":
    main()