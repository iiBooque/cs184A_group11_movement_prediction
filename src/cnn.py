import copy
import gc
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from scipy.signal import butter, sosfiltfilt

from torch.utils.data import DataLoader, TensorDataset

from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)


# CONFIGURATION


if Path("/data/").exists():
    PROJECT_ROOT = Path("/data/")
    DATA_PATH = PROJECT_ROOT / "eeg_epochs.npz"
else:
    PROJECT_ROOT = Path(__file__).resolve().parent.parent
    DATA_PATH = PROJECT_ROOT / "data" / "eeg_epochs.npz"

MODEL_DIR = PROJECT_ROOT / "models"
RESULT_DIR = PROJECT_ROOT / "results"

CLASS_NAMES = [
    "rest",
    "left_fist",
    "right_fist",
    "both_fists",
    "both_feet"
]

N_SPLITS = 5

MAX_EPOCHS = 100
BATCH_SIZE = 64
LEARNING_RATE = 0.001
WEIGHT_DECAY = 1e-4
PATIENCE = 15
LABEL_SMOOTHING = 0.1

FS = 128
BAND = (8, 30)          # mu + beta rhythms carry most motor information

# Model size (EEGNet notation: F1 temporal filters, D spatial filters per
# temporal filter, F2 pointwise filters)
F1 = 8
D = 2
F2 = 16
DROPOUT = 0.3

# Uses the "is_imagined" array saved by the epoching script.
#   "real"     -> only executed-movement runs
#   "imagined" -> only imagined-movement runs
#   None       -> everything mixed together
# Rest epochs exist in both kinds of runs, so all 5 classes stay present.
RUN_TYPE = None

# The epoching script already band-passes the raw recordings 8-30 Hz.
# Filtering again on 4 s epochs only adds edge artifacts, so it is off.
APPLY_BANDPASS = False

# Euclidean Alignment: re-centre every subject's data on a common spatial
# covariance so different people look more alike to the model.
USE_EA = True

# Tag used in saved file names so different runs never overwrite each other
TAG = (RUN_TYPE if RUN_TYPE is not None else "mixed") + ("_ea" if USE_EA else "")

# Augmentation (training only)
CROP_LEN = 448          # random crop length out of 513 samples
NOISE_STD = 0.05
CHANNEL_DROP_P = 0.10

SEED = 42

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# REPRODUCIBILITY

def set_seed(seed=42):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# EEG PREPROCESSING

def euclidean_align(X, groups):
    """
    For each subject: R = mean spatial covariance of their trials, then
    every trial becomes R^(-1/2) @ trial, so the subject's mean covariance
    becomes the identity. The common average reference leaves one empty
    direction (rank 63), so near-zero eigenvalues are dropped instead of
    inverted.
    """

    for subject in np.unique(groups):

        idx = np.where(groups == subject)[0]

        Xs = X[idx].astype(np.float64)

        channels = Xs.shape[1]

        flat = Xs.transpose(1, 0, 2).reshape(channels, -1)

        R = (flat @ flat.T) / flat.shape[1]

        w, V = np.linalg.eigh(R)

        inv_sqrt = np.zeros_like(w)

        keep = w > 1e-6 * w.max()

        inv_sqrt[keep] = 1.0 / np.sqrt(w[keep])

        W = (V * inv_sqrt) @ V.T

        X[idx] = np.matmul(W, Xs).astype(np.float32)

    return X


def preprocess(X, groups):
    """
    In place, chunked to limit memory:
      1. Common average reference (removes shared noise / drift)
      2. Bandpass filter (optional)
      3. Euclidean Alignment per subject (optional)
      4. Per-trial, per-channel z-score (removes amplitude
         differences between trials; uses no training statistics,
         so nothing can leak across folds)
    """

    print(
        "\nPreprocessing: CAR"
        + (f" + {BAND[0]}-{BAND[1]} Hz bandpass" if APPLY_BANDPASS else "")
        + (" + Euclidean Alignment" if USE_EA else "")
        + " + per-trial z-score..."
    )

    sos = butter(
        4,
        list(BAND),
        btype="bandpass",
        fs=FS,
        output="sos"
    )

    for start in range(0, len(X), 256):

        end = min(start + 256, len(X))

        chunk = X[start:end]

        chunk = chunk - chunk.mean(axis=1, keepdims=True)

        if APPLY_BANDPASS:
            chunk = sosfiltfilt(sos, chunk, axis=-1)

        X[start:end] = chunk.astype(np.float32)

    if USE_EA:
        X = euclidean_align(X, groups)

    for start in range(0, len(X), 256):

        end = min(start + 256, len(X))

        chunk = X[start:end]

        mean = chunk.mean(axis=-1, keepdims=True)
        std = chunk.std(axis=-1, keepdims=True)

        X[start:end] = (
            (chunk - mean) / np.maximum(std, 1e-6)
        ).astype(np.float32)

    print("Preprocessing complete.")

    return X


# LOAD DATASET

def load_data():

    if not DATA_PATH.exists():

        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    print("Loading EEG dataset...")

    with np.load(DATA_PATH) as data:

        X = data["X"].astype(np.float32, copy=False)
        y = data["y"].astype(np.int64)
        groups = data["groups"].astype(np.int64)
        is_imagined = (
            data["is_imagined"].astype(bool)
            if "is_imagined" in data.files
            else None
        )

    print("\nDataset loaded.")

    if is_imagined is None:

        print(
            "NOTE: this npz has no 'is_imagined' array (it was created "
            "before that was added). Re-run the epoching script to get it."
        )

        if RUN_TYPE is not None:
            raise ValueError(
                "RUN_TYPE needs 'is_imagined'. Re-run the epoching "
                "script, or set RUN_TYPE = None."
            )

    else:

        print(
            "Real epochs:", int((~is_imagined).sum()),
            "| Imagined epochs:", int(is_imagined.sum())
        )

    if RUN_TYPE is not None:

        keep = is_imagined if RUN_TYPE == "imagined" else ~is_imagined
        X, y, groups = X[keep], y[keep], groups[keep]
        is_imagined = is_imagined[keep]
        print(f"Filtered to {RUN_TYPE} runs: {keep.sum()} epochs kept")

    print("X shape:", X.shape)
    print("y shape:", y.shape)

    print(
        "Number of subjects:",
        len(np.unique(groups))
    )

    print(
        "X memory:",
        f"{X.nbytes / (1024 ** 3):.2f} GiB"
    )

    print("\nClass distribution:")

    for i, name in enumerate(CLASS_NAMES):

        count = np.sum(y == i)

        print(
            f"{name}: {count} ({count / len(y):.1%})"
        )

    if X.ndim != 3 or X.shape[1] != 64:

        raise ValueError(
            "Expected EEG input shape (samples, 64, time). "
            f"Received {X.shape}"
        )

    if not np.array_equal(
        np.unique(y),
        np.arange(len(CLASS_NAMES))
    ):

        raise ValueError(
            "Labels must be encoded as integers 0 through 4."
        )

    if len(np.unique(groups)) < N_SPLITS:

        raise ValueError(
            "Not enough subjects for five-fold cross-validation."
        )

    X = preprocess(X, groups)

    # 0 = real movement, 1 = imagined (all 0 if the npz has no flag)
    imag = (
        is_imagined.astype(np.int64)
        if is_imagined is not None
        else np.zeros(len(y), dtype=np.int64)
    )

    return X, y, groups, imag


# AUGMENTATION (training only, done on the device)

def random_crop(x, crop_len):

    batch, channels, length = x.shape

    starts = torch.randint(
        0,
        length - crop_len + 1,
        (batch,),
        device=x.device
    )

    idx = (
        starts[:, None]
        + torch.arange(crop_len, device=x.device)[None, :]
    )

    idx = idx[:, None, :].expand(batch, channels, crop_len)

    return x.gather(2, idx)


def center_crop(x, crop_len):

    start = (x.shape[-1] - crop_len) // 2

    return x[..., start:start + crop_len]


def augment(x):

    x = random_crop(x, CROP_LEN)

    x = x + NOISE_STD * torch.randn_like(x)

    keep = (
        torch.rand(x.shape[0], x.shape[1], 1, device=x.device)
        > CHANNEL_DROP_P
    ).float()

    return x * keep


# EEGNET IMPLEMENTED WITH 1D CONVOLUTIONS
#
# EEGNet works on a (1, channels, time) image with 2D kernels.
# Here the electrodes are the channel axis of Conv1d, and the
# same three EEGNet stages are reproduced with grouped 1D convs:
#
#   Stage 1  temporal filtering, each electrode on its own
#            (groups = n_channels)  -> F1 filters per electrode
#   Stage 2  depthwise spatial filtering, each temporal filter
#            mixes all electrodes into D spatial filters
#            (groups = F1, kernel size 1)
#   Stage 3  separable temporal conv: depthwise (groups = F1*D)
#            then pointwise 1x1 mixing into F2 feature maps
#
# This is mathematically the same factorisation as EEGNet,
# just expressed without a 2D kernel.

class EEGNet1D(nn.Module):

    def __init__(
        self,
        n_channels=64,
        num_classes=5,
        f1=F1,
        depth=D,
        f2=F2,
        temporal_kernel=64,
        separable_kernel=16,
        dropout=DROPOUT
    ):

        super().__init__()

        self.n_channels = n_channels
        self.f1 = f1

        # STAGE 1: PER-ELECTRODE TEMPORAL FILTER BANK
        # Output channel index = electrode * f1 + filter

        self.temporal_conv = nn.Conv1d(
            in_channels=n_channels,
            out_channels=n_channels * f1,
            kernel_size=temporal_kernel,
            padding="same",
            groups=n_channels,
            bias=False
        )

        self.temporal_bn = nn.BatchNorm1d(n_channels * f1)

        # STAGE 2: DEPTHWISE SPATIAL FILTER
        # Input is reordered to (filter, electrode) so each
        # group sees all electrodes of one temporal filter.

        self.spatial_conv = nn.Conv1d(
            in_channels=f1 * n_channels,
            out_channels=f1 * depth,
            kernel_size=1,
            groups=f1,
            bias=False
        )

        self.spatial_bn = nn.BatchNorm1d(f1 * depth)
        self.elu1 = nn.ELU()
        self.pool1 = nn.AvgPool1d(4)
        self.dropout1 = nn.Dropout(dropout)

        # STAGE 3: SEPARABLE TEMPORAL CONVOLUTION

        self.depthwise_conv = nn.Conv1d(
            in_channels=f1 * depth,
            out_channels=f1 * depth,
            kernel_size=separable_kernel,
            padding="same",
            groups=f1 * depth,
            bias=False
        )

        self.pointwise_conv = nn.Conv1d(
            in_channels=f1 * depth,
            out_channels=f2,
            kernel_size=1,
            bias=False
        )

        self.separable_bn = nn.BatchNorm1d(f2)
        self.elu2 = nn.ELU()
        self.pool2 = nn.AvgPool1d(8)
        self.dropout2 = nn.Dropout(dropout)

        # CLASSIFIER (works for any input length)

        self.global_pool = nn.AdaptiveAvgPool1d(4)

        # One output head per trial type (0 = real, 1 = imagined), so the
        # network can learn a separate decision rule for each.
        self.num_classes = num_classes
        self.classifier = nn.Linear(f2 * 4, num_classes * 2)

    def forward(self, x, flag):

        # x: (batch, electrodes, time)
        batch, _, time = x.shape

        x = self.temporal_conv(x)
        x = self.temporal_bn(x)

        # (batch, electrodes*f1, T) -> (batch, f1*electrodes, T)
        x = (
            x.view(batch, self.n_channels, self.f1, time)
            .transpose(1, 2)
            .reshape(batch, self.f1 * self.n_channels, time)
        )

        x = self.spatial_conv(x)
        x = self.spatial_bn(x)
        x = self.elu1(x)
        x = self.pool1(x)
        x = self.dropout1(x)

        x = self.depthwise_conv(x)
        x = self.pointwise_conv(x)
        x = self.separable_bn(x)
        x = self.elu2(x)
        x = self.pool2(x)
        x = self.dropout2(x)

        x = self.global_pool(x)

        logits = self.classifier(x.flatten(1)).view(
            batch, 2, self.num_classes
        )

        idx = flag.long().view(batch, 1, 1).expand(
            batch, 1, self.num_classes
        )

        return logits.gather(1, idx).squeeze(1)

    @torch.no_grad()
    def apply_max_norm(self):
        """EEGNet weight constraints: spatial <= 1.0, classifier <= 0.25."""

        self.spatial_conv.weight.copy_(
            torch.renorm(
                self.spatial_conv.weight, p=2, dim=0, maxnorm=1.0
            )
        )

        self.classifier.weight.copy_(
            torch.renorm(
                self.classifier.weight, p=2, dim=0, maxnorm=0.25
            )
        )


# TRAINING

def train_model(
    model,
    train_loader,
    val_loader,
    device,
    class_weights=None
):

    criterion = nn.CrossEntropyLoss(
        weight=class_weights,
        label_smoothing=LABEL_SMOOTHING
    )

    # Validation uses plain loss so it is comparable across epochs
    val_criterion = nn.CrossEntropyLoss(weight=class_weights)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=6,
        min_lr=1e-5
    )

    best_val_loss = float("inf")
    best_state = None
    patience_counter = 0

    for epoch in range(MAX_EPOCHS):

        # ----------------------------------------------------
        # TRAINING
        # ----------------------------------------------------

        model.train()

        train_loss = 0.0
        train_correct = 0
        train_total = 0

        for inputs, flags, labels in train_loader:

            inputs = inputs.to(device)
            flags = flags.to(device)
            labels = labels.to(device)

            inputs = augment(inputs)

            optimizer.zero_grad()

            outputs = model(inputs, flags)

            loss = criterion(outputs, labels)

            loss.backward()

            optimizer.step()

            model.apply_max_norm()

            train_loss += loss.item() * labels.size(0)

            train_correct += (
                outputs.argmax(dim=1) == labels
            ).sum().item()

            train_total += labels.size(0)

        train_loss /= train_total
        train_accuracy = train_correct / train_total

        # ----------------------------------------------------
        # VALIDATION
        # ----------------------------------------------------

        model.eval()

        val_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():

            for inputs, flags, labels in val_loader:

                inputs = center_crop(
                    inputs.to(device), CROP_LEN
                )
                flags = flags.to(device)
                labels = labels.to(device)

                outputs = model(inputs, flags)

                loss = val_criterion(outputs, labels)

                val_loss += loss.item() * labels.size(0)

                val_correct += (
                    outputs.argmax(dim=1) == labels
                ).sum().item()

                val_total += labels.size(0)

        val_loss /= val_total
        val_accuracy = val_correct / val_total

        scheduler.step(val_loss)

        current_lr = optimizer.param_groups[0]["lr"]

        print(
            f"Epoch {epoch + 1:02d}/{MAX_EPOCHS} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_accuracy:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_accuracy:.4f} | "
            f"LR: {current_lr:.6f}"
        )

        # ----------------------------------------------------
        # EARLY STOPPING
        # ----------------------------------------------------

        if val_loss < best_val_loss:

            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            patience_counter = 0

        else:

            patience_counter += 1

        if patience_counter >= PATIENCE:

            print("\nEarly stopping.")

            break

    if best_state is not None:

        model.load_state_dict(best_state)

    return model


# PREDICTION

def predict(model, loader, device):

    model.eval()

    predictions = []

    with torch.no_grad():

        for inputs, flags, _ in loader:

            inputs = center_crop(
                inputs.to(device), CROP_LEN
            )

            outputs = model(inputs, flags.to(device))

            predictions.extend(
                outputs.argmax(dim=1).cpu().numpy()
            )

    return np.array(predictions)


# CROSS VALIDATION

def make_loader(X, imag, y, shuffle):

    dataset = TensorDataset(
        torch.from_numpy(np.ascontiguousarray(X)),
        torch.from_numpy(imag),
        torch.from_numpy(y)
    )

    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        num_workers=0
    )


def run_cross_validation(X, y, groups, imag):

    print("\nUsing device:", DEVICE)

    if DEVICE.type == "cuda":

        print("GPU:", torch.cuda.get_device_name(0))

    gkf = GroupKFold(n_splits=N_SPLITS)

    all_predictions = np.full(len(y), -1, dtype=np.int64)

    fold_accuracies = []
    fold_f1_scores = []

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    for fold, (train_val_idx, test_idx) in enumerate(
        gkf.split(X, y, groups),
        start=1
    ):

        print("\n" + "=" * 55)
        print(f"FOLD {fold}/{N_SPLITS}")
        print("=" * 55)

        splitter = GroupShuffleSplit(
            n_splits=1,
            test_size=0.15,
            random_state=SEED
        )

        train_rel, val_rel = next(
            splitter.split(
                X[train_val_idx],
                y[train_val_idx],
                groups[train_val_idx]
            )
        )

        train_idx = train_val_idx[train_rel]
        val_idx = train_val_idx[val_rel]

        print("Training subjects:", len(np.unique(groups[train_idx])))
        print("Validation subjects:", len(np.unique(groups[val_idx])))
        print("Testing subjects:", len(np.unique(groups[test_idx])))

        counts = np.bincount(
            y[train_idx],
            minlength=len(CLASS_NAMES)
        ).astype(np.float64)

        weights = counts.sum() / (len(CLASS_NAMES) * counts)

        class_weights = torch.tensor(
            weights,
            dtype=torch.float32,
            device=DEVICE
        )

        train_loader = make_loader(X[train_idx], imag[train_idx], y[train_idx], True)
        val_loader = make_loader(X[val_idx], imag[val_idx], y[val_idx], False)
        test_loader = make_loader(X[test_idx], imag[test_idx], y[test_idx], False)

        model = EEGNet1D(
            n_channels=X.shape[1],
            num_classes=len(CLASS_NAMES)
        ).to(DEVICE)

        if fold == 1:

            n_params = sum(
                p.numel() for p in model.parameters()
            )

            print(f"Model parameters: {n_params:,}")

        model = train_model(
            model,
            train_loader,
            val_loader,
            DEVICE,
            class_weights
        )

        # Test on unseen subjects
        y_pred = predict(model, test_loader, DEVICE)

        all_predictions[test_idx] = y_pred

        accuracy = accuracy_score(y[test_idx], y_pred)

        macro_f1 = f1_score(
            y[test_idx],
            y_pred,
            average="macro"
        )

        fold_accuracies.append(accuracy)
        fold_f1_scores.append(macro_f1)

        print(f"\nFold {fold} Test Accuracy: {accuracy:.4f}")
        print(f"Fold {fold} Test Macro F1: {macro_f1:.4f}")

        for name, flag in (("real", 0), ("imagined", 1)):
            sel = imag[test_idx] == flag
            if sel.any():
                print(
                    f"Fold {fold} {name} accuracy: "
                    f"{accuracy_score(y[test_idx][sel], y_pred[sel]):.4f}"
                )

        torch.save(
            model.state_dict(),
            MODEL_DIR / f"eegnet1d_{TAG}_fold_{fold}.pt"
        )

        del model, train_loader, val_loader, test_loader
        del train_idx, val_idx, train_rel, val_rel, y_pred
        gc.collect()

        if torch.cuda.is_available():

            torch.cuda.empty_cache()

    # FINAL RESULTS

    print("\n" + "=" * 55)
    print("FINAL EEGNET-1D RESULTS")
    print("=" * 55)

    print("Mean Fold Accuracy:", f"{np.mean(fold_accuracies):.4f}")

    print(
        "Accuracy Standard Deviation:",
        f"{np.std(fold_accuracies):.4f}"
    )

    print("Mean Fold Macro F1:", f"{np.mean(fold_f1_scores):.4f}")

    print("\nOverall Out-of-Fold Classification Report:\n")

    print(
        classification_report(
            y,
            all_predictions,
            labels=np.arange(len(CLASS_NAMES)),
            target_names=CLASS_NAMES,
            zero_division=0
        )
    )

    print("\nOut-of-fold accuracy by trial type:")

    for name, flag in (("real", 0), ("imagined", 1)):
        sel = imag == flag
        if sel.any():
            print(
                f"  {name}: "
                f"{accuracy_score(y[sel], all_predictions[sel]):.4f} "
                f"({int(sel.sum())} epochs)"
            )

    matrix = confusion_matrix(
        y,
        all_predictions,
        labels=np.arange(len(CLASS_NAMES))
    )

    print("\nConfusion Matrix:")
    print(matrix)

    np.savez_compressed(
        RESULT_DIR / f"eegnet1d_{TAG}_results.npz",
        predictions=all_predictions,
        true_labels=y,
        is_imagined=imag,
        fold_accuracies=np.array(fold_accuracies),
        fold_f1_scores=np.array(fold_f1_scores),
        confusion_matrix=matrix
    )

    print("\nSaved models to:", MODEL_DIR)
    print("Saved results to:", RESULT_DIR)



if __name__ == "__main__":

    set_seed(SEED)

    print("=" * 55)
    print("EEGNET-1D MOTOR MOVEMENT CLASSIFICATION")
    print("=" * 55)

    X, y, groups, imag = load_data()

    run_cross_validation(X, y, groups, imag)

    print("\nExperiment completed successfully!")
