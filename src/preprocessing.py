import os
import numpy as np
import mne
from mne.datasets import eegbci
from mne.io import concatenate_raws, read_raw_edf
from sklearn.model_selection import GroupKFold

# PhysioNet EEGMMIDB run definitions (excludes baseline runs 1 & 2)
FIST_REAL_RUNS = [3, 7, 11]       # T1: left fist, T2: right fist
FIST_IMAG_RUNS = [4, 8, 12]       # T1: left fist, T2: right fist
BOTH_REAL_RUNS = [5, 9, 13]       # T1: both fists, T2: both feet
BOTH_IMAG_RUNS = [6, 10, 14]      # T1: both fists, T2: both feet

CLASS_NAMES = ["rest", "left_fist", "right_fist", "both_fists", "both_feet"]


def _load_run_group(subject, runs, t1_label, t2_label, is_imagined, tmin=0.0, tmax=4.0):
    raw_fnames = eegbci.load_data(subject, runs, update_path=True, verbose=False)
    raw = concatenate_raws([read_raw_edf(f, preload=True, verbose=False) for f in raw_fnames])
    eegbci.standardize(raw)

    # Keep only the 64 EEG channels and bandpass filter 8-30 Hz (mu + beta bands)
    raw.pick("eeg")
    raw.filter(8.0, 30.0, fir_design="firwin", skip_by_annotation="edge", verbose=False)

    events, event_id = mne.events_from_annotations(raw, verbose=False)
    mapping = {}
    if "T0" in event_id:
        mapping["rest"] = event_id["T0"]
    if "T1" in event_id:
        mapping[t1_label] = event_id["T1"]
    if "T2" in event_id:
        mapping[t2_label] = event_id["T2"]

    epochs = mne.Epochs(
        raw,
        events,
        event_id=mapping,
        tmin=tmin,
        tmax=tmax,
        proj=False,
        baseline=None,
        preload=True,
        verbose=False,
    )

    X = epochs.get_data()  # (n_epochs, 64, n_times)
    inv_map = {v: k for k, v in mapping.items()}
    y = np.array([CLASS_NAMES.index(inv_map[code]) for code in epochs.events[:, 2]])
    groups = np.full(len(y), subject, dtype=int)
    imagined = np.full(len(y), is_imagined, dtype=bool)
    return X, y, groups, imagined


def load_dataset(subjects=range(1, 110), tmin=0.0, tmax=4.0, balance_rest=True):
    """Loads, filters (8-30 Hz), and epochs EEGMMIDB into 5 movement classes."""
    X_all, y_all, groups_all, imag_all = [], [], [], []

    configs = [
        (FIST_REAL_RUNS, "left_fist", "right_fist", False),
        (FIST_IMAG_RUNS, "left_fist", "right_fist", True),
        (BOTH_REAL_RUNS, "both_fists", "both_feet", False),
        (BOTH_IMAG_RUNS, "both_fists", "both_feet", True),
    ]

    for subj in subjects:
        subj_X, subj_y, subj_g, subj_i = [], [], [], []
        for runs, t1_lbl, t2_lbl, is_imag in configs:
            X, y, g, imag = _load_run_group(subj, runs, t1_lbl, t2_lbl, is_imag, tmin, tmax)
            subj_X.append(X)
            subj_y.append(y)
            subj_g.append(g)
            subj_i.append(imag)

        X_s = np.concatenate(subj_X, axis=0)
        y_s = np.concatenate(subj_y, axis=0)
        g_s = np.concatenate(subj_g, axis=0)
        i_s = np.concatenate(subj_i, axis=0)

        # Downsample 'rest' (T0) so all 5 classes have roughly equal counts per subject
        if balance_rest:
            rng = np.random.default_rng(42 + subj)
            rest_idx = np.where(y_s == 0)[0]
            non_rest_idx = np.where(y_s != 0)[0]
            target_rest = len(non_rest_idx) // 4
            if len(rest_idx) > target_rest:
                rest_idx = rng.choice(rest_idx, size=target_rest, replace=False)
            keep = np.sort(np.concatenate([rest_idx, non_rest_idx]))
            X_s, y_s, g_s, i_s = X_s[keep], y_s[keep], g_s[keep], i_s[keep]

        X_all.append(X_s)
        y_all.append(y_s)
        groups_all.append(g_s)
        imag_all.append(i_s)

    return (
        np.concatenate(X_all, axis=0),
        np.concatenate(y_all, axis=0),
        np.concatenate(groups_all, axis=0),
        np.concatenate(imag_all, axis=0),
    )


def get_group_kfold_splits(X, y, groups, n_splits=5):
    """Returns 5-fold subject-grouped train/test index splits."""
    gkf = GroupKFold(n_splits=n_splits)
    return list(gkf.split(X, y, groups))


def save_preprocessed_data(out_path="data/eeg_epochs.npz", subjects=range(1, 110)):
    """Saves preprocessed arrays locally so teammates don't have to re-download."""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    X, y, groups, is_imagined = load_dataset(subjects=subjects)
    np.savez_compressed(out_path, X=X, y=y, groups=groups, is_imagined=is_imagined)
    print(f"Saved {out_path} -> X: {X.shape}, y: {y.shape}")


if __name__ == "__main__":
    # Quick test on 3 subjects first
    X, y, groups, is_imagined = load_dataset(subjects=[1, 2, 3])
    splits = get_group_kfold_splits(X, y, groups, n_splits=3)
    print("X shape:", X.shape)
    print("Class counts:", dict(zip(CLASS_NAMES, np.bincount(y))))
    print("Physical vs Imagined:", np.bincount(is_imagined.astype(int)))
