import numpy as np
from scipy.signal import welch
from mne.decoding import CSP
from preprocessing import load_dataset

FREQUENCY_BANDS = {
    "mu": (8, 13),
    "beta": (13, 30),
}


def extract_bandpower(X, sfreq=160):
    """Extract log mu and beta bandpower from EEG trials."""
    X = np.asarray(X, dtype=np.float64)

    if X.ndim != 3:
        raise ValueError("X must have shape (trials, channels, samples)")

    if sfreq <= 0:
        raise ValueError("sfreq must be positive")

    frequencies, psd = welch(
        X, fs=sfreq, nperseg=min(256, X.shape[-1]), axis=-1
    )

    features = []

    for low_freq, high_freq in FREQUENCY_BANDS.values():
        mask = (frequencies >= low_freq) & (frequencies <= high_freq)

        if np.count_nonzero(mask) < 2:
            raise ValueError("Not enough frequency resolution for the selected band")

        band_power = np.trapezoid(
            psd[..., mask], x=frequencies[mask], axis=-1
        )

        log_power = np.log10(np.maximum(band_power, 1e-20))
        features.append(log_power)

    return np.concatenate(features, axis=1)


def fit_csp(X_train, y_train, n_components=4):
    """Fit CSP on training data only to avoid data leakage."""
    csp = CSP(
        n_components=n_components,
        reg=None,
        log=True,
        norm_trace=False,
    )

    csp.fit(X_train, y_train)
    return csp


def transform_csp(csp, X):
    """Apply fitted CSP to EEG trials."""
    return csp.transform(X)


def combine_features(bandpower_features, csp_features):
    """Combine bandpower and CSP features."""
    bandpower_features = np.asarray(bandpower_features)
    csp_features = np.asarray(csp_features)

    if bandpower_features.shape[0] != csp_features.shape[0]:
        raise ValueError("Feature arrays must contain the same number of trials")

    return np.concatenate(
        [bandpower_features, csp_features], axis=1
    )


if __name__ == "__main__":
    # Load EEG data using the updated preprocessing pipeline
    X, y, groups, is_imagined = load_dataset(
        subjects=[1, 2, 3]
    )

    print("Original EEG shape:", X.shape)
    print("Labels shape:", y.shape)
    print("Participant IDs shape:", groups.shape)
    print("Imagined movement flags shape:", is_imagined.shape)

    # Extract bandpower features
    bandpower = extract_bandpower(X)
    print("Bandpower feature shape:", bandpower.shape)

    # Use subjects 1 and 2 for training and subject 3 for testing
    train_mask = groups != 3
    test_mask = groups == 3

    # Fit CSP on training subjects only
    csp = fit_csp(X[train_mask], y[train_mask])

    # Apply the same fitted CSP to training and testing data
    csp_train = transform_csp(csp, X[train_mask])
    csp_test = transform_csp(csp, X[test_mask])

    print("Training CSP shape:", csp_train.shape)
    print("Testing CSP shape:", csp_test.shape)

    # Combine bandpower and CSP features
    X_train = combine_features(
        bandpower[train_mask], csp_train
    )

    X_test = combine_features(
        bandpower[test_mask], csp_test
    )

    y_train = y[train_mask]
    y_test = y[test_mask]

    print("Combined training feature shape:", X_train.shape)
    print("Combined testing feature shape:", X_test.shape)
    print("Training labels shape:", y_train.shape)
    print("Testing labels shape:", y_test.shape)

    print("Feature extraction test complete!")