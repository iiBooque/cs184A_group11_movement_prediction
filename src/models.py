import numpy as np
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score

from preprocessing import load_dataset
from feature_extraction import (
    extract_bandpower,
    fit_csp,
    transform_csp,
    combine_features,
)


def train_svm(X_train, y_train):
    """Train an SVM classifier on extracted EEG features."""
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("svm", SVC(
            kernel="rbf",
            C=1.0,
            gamma="scale",
        )),
    ])

    model.fit(X_train, y_train)
    return model


def train_random_forest(X_train, y_train):
    """Train a Random Forest classifier on extracted EEG features."""
    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1,
    )

    model.fit(X_train, y_train)
    return model


if __name__ == "__main__":
    # Load preprocessed EEG data from three subjects
    X, y, groups, is_imagined = load_dataset(
        subjects=[1, 2, 3]
    )

    # Split data by subject to avoid data leakage
    train_mask = groups != 3
    test_mask = groups == 3

    y_train = y[train_mask]
    y_test = y[test_mask]

    # Extract bandpower features
    bandpower = extract_bandpower(X)

    # Fit CSP on training subjects only
    csp = fit_csp(X[train_mask], y_train)

    csp_train = transform_csp(csp, X[train_mask])
    csp_test = transform_csp(csp, X[test_mask])

    # Combine bandpower and CSP features
    X_train = combine_features(
        bandpower[train_mask], csp_train
    )

    X_test = combine_features(
        bandpower[test_mask], csp_test
    )

    print("Training feature shape:", X_train.shape)
    print("Testing feature shape:", X_test.shape)

    # Train and test SVM
    print("\nTraining SVM...")
    svm_model = train_svm(X_train, y_train)
    svm_predictions = svm_model.predict(X_test)

    svm_accuracy = accuracy_score(y_test, svm_predictions)
    print(f"SVM Accuracy: {svm_accuracy:.4f}")

    # Train and test Random Forest
    print("\nTraining Random Forest...")
    rf_model = train_random_forest(X_train, y_train)
    rf_predictions = rf_model.predict(X_test)

    rf_accuracy = accuracy_score(y_test, rf_predictions)
    print(f"Random Forest Accuracy: {rf_accuracy:.4f}")

    print("\nModel testing complete!")