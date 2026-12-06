"""HR Fang LeNet-5 — Gallbladder Disease Classification (FROM SCRATCH)

- 9-class classification
- HR Fang architecture and default PyTorch Conv2d/Linear initialization
- Only architectural difference from HR Fang's 10-class model: fc3 outputs 9 classes
- No pretrained weights, no custom initialization, no freezing, no Stage 1/Stage 2
- SGD: lr=0.01, momentum=0.9, weight_decay=5e-4
- SELU, MaxPool2d(2), dropout=0, CrossEntropyLoss
- Saves a full checkpoint after every epoch
- Logs train/validation/test metrics after every epoch to Excel
- Selects best checkpoint using validation macro-F1 only
- Generates overall curves, per-class curves, confusion matrices,
  classification reports, ROC and precision-recall curves where possible

Install dependencies:
    pip install torch torchvision pandas openpyxl pillow scikit-learn matplotlib seaborn tqdm

Before running:
    1. Edit METADATA_PATH, OUTPUT_DIR and (if necessary) IMAGE_ROOT below.
    2. Make sure metadata contains:
       filename, disease, patient, path, group_id, split
    3. Metadata split values must be train, val/validation, or test.
"""

from __future__ import annotations

import json
import os
import random
import time
import argparse
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
from PIL import Image, ImageFile
from tqdm.auto import tqdm

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

import matplotlib

matplotlib.use("Agg")  # Safe for scripts/headless servers
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report,
    roc_curve,
    auc,
    precision_recall_curve,
    average_precision_score,
)
from sklearn.preprocessing import label_binarize


# =============================================================================
# 1. USER CONFIGURATION — EDIT THESE PATHS
# =============================================================================

METADATA_PATH = Path("Major Dataset /metadata_72_8_20 Hindu.xlsx")

# Optional root directory for relative image paths in the metadata.
# Leave as None to try the current working directory and metadata-file directory.
IMAGE_ROOT: Optional[Path] = None

OUTPUT_DIR = Path("Hindu_HRFang_LeNet5_Gallbladder_FromScratch")

IMAGE_SIZE = 32
NUM_CLASSES = 9
BATCH_SIZE = 256
NUM_WORKERS = 2

# HR Fang repository training defaults
NUM_EPOCHS = 50
LEARNING_RATE = 0.01
MOMENTUM = 0.9
WEIGHT_DECAY = 5e-4

SEED = 42

# Optional: set to a checkpoint path to resume training.
# Example: RESUME_CHECKPOINT = OUTPUT_DIR / "checkpoints" / "epoch_020.pth"
RESUME_CHECKPOINT: Optional[Path] = None

# Set True only if you want to allow loading images that PIL considers truncated.
ImageFile.LOAD_TRUNCATED_IMAGES = False


# =============================================================================
# 2. REPRODUCIBILITY AND DEVICE
# =============================================================================


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # Reproducibility-oriented settings. These may reduce performance slightly.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


set_seed(SEED)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# =============================================================================
# 3. OUTPUT DIRECTORIES
# =============================================================================

CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints"
METRICS_DIR = OUTPUT_DIR / "metrics"
PLOTS_DIR = OUTPUT_DIR / "plots"
REPORTS_DIR = OUTPUT_DIR / "reports"

for directory in (OUTPUT_DIR, CHECKPOINT_DIR, METRICS_DIR, PLOTS_DIR, REPORTS_DIR):
    directory.mkdir(parents=True, exist_ok=True)

EXCEL_PATH = METRICS_DIR / "training_metrics.xlsx"
BEST_MODEL_PATH = CHECKPOINT_DIR / "best_model.pth"


# =============================================================================
# 4. LOAD AND VALIDATE METADATA
# =============================================================================


def resolve_image_path(raw_path: str, metadata_path: Path) -> Path:
    """Resolve absolute paths or try common bases for relative paths."""
    p = Path(str(raw_path)).expanduser()

    if p.is_absolute() and p.is_file():
        return p.resolve()

    candidates = []
    if IMAGE_ROOT is not None:
        candidates.append(IMAGE_ROOT / p)

    candidates.extend(
        [
            Path.cwd() / p,
            metadata_path.parent / p,
            metadata_path.parent.parent / p,
        ]
    )

    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()

    tried = "\n".join(str(x) for x in candidates)
    raise FileNotFoundError(
        f"Image path could not be resolved: {raw_path}\nTried:\n{tried}"
    )


def load_and_validate_metadata(metadata_path: Path):
    if not metadata_path.is_file():
        raise FileNotFoundError(
            f"Metadata file not found: {metadata_path.resolve()}\n"
            "Edit METADATA_PATH near the top of this script."
        )

    frame = pd.read_excel(metadata_path)

    required_columns = ["filename", "disease", "patient", "path", "group_id", "split"]
    missing = [col for col in required_columns if col not in frame.columns]
    if missing:
        raise ValueError(f"Metadata is missing required columns: {missing}")

    if frame[required_columns].isnull().any().any():
        counts = frame[required_columns].isnull().sum()
        raise ValueError(
            "Missing values in required metadata columns:\n"
            f"{counts[counts > 0].to_string()}"
        )

    frame["disease"] = frame["disease"].astype(str).str.strip()
    frame["patient"] = frame["patient"].astype(str).str.strip()
    frame["group_id"] = frame["group_id"].astype(str).str.strip()
    frame["split"] = frame["split"].astype(str).str.strip().str.lower()
    frame["split"] = frame["split"].replace(
        {
            "validation": "val",
            "valid": "val",
        }
    )

    allowed_splits = {"train", "val", "test"}
    unexpected = set(frame["split"].unique()) - allowed_splits
    if unexpected:
        raise ValueError(
            f"Unexpected split labels: {unexpected}. "
            "Expected train, val/validation, or test."
        )

    classes = sorted(frame["disease"].unique().tolist())
    if len(classes) != NUM_CLASSES:
        raise ValueError(
            f"Expected exactly {NUM_CLASSES} disease classes, "
            f"but found {len(classes)}:\n{classes}"
        )

    class_to_idx = {name: index for index, name in enumerate(classes)}
    idx_to_class = {index: name for name, index in class_to_idx.items()}

    # Verify patient-wise and group-wise split separation.
    for identity_col in ("patient", "group_id"):
        split_counts = frame.groupby(identity_col)["split"].nunique()
        leaking = split_counts[split_counts > 1]
        if not leaking.empty:
            examples = leaking.index.astype(str).tolist()[:10]
            raise ValueError(
                f"Data leakage: {identity_col} values appear in multiple splits. "
                f"Examples: {examples}"
            )

    frame["path"] = (
        frame["path"]
        .astype(str)
        .map(lambda value: str(resolve_image_path(value, metadata_path)))
    )

    split_counts = (
        frame["split"].value_counts().reindex(["train", "val", "test"], fill_value=0)
    )
    if (split_counts == 0).any():
        raise ValueError("At least one split is empty:\n" + split_counts.to_string())

    split_class_counts = pd.crosstab(frame["split"], frame["disease"]).reindex(
        index=["train", "val", "test"], columns=classes, fill_value=0
    )

    print("\nImages per split:")
    print(split_counts.to_string())
    print("\nUnique patients per split:")
    print(frame.groupby("split")["patient"].nunique().to_string())
    print("\nUnique group IDs per split:")
    print(frame.groupby("split")["group_id"].nunique().to_string())
    print("\nClass counts per split:")
    print(split_class_counts.to_string())

    for split_name in ("train", "val", "test"):
        absent = split_class_counts.loc[split_name]
        absent = absent[absent == 0].index.tolist()
        if absent:
            print(f"WARNING: {split_name} has no images for: {absent}")

    return frame, classes, class_to_idx, idx_to_class


# =============================================================================
# 5. DATASET AND DATALOADERS
# =============================================================================


class GallbladderDataset(Dataset):
    def __init__(
        self,
        dataframe: pd.DataFrame,
        class_to_idx: Dict[str, int],
        transform=None,
    ):
        self.data = dataframe.reset_index(drop=True).copy()
        self.class_to_idx = class_to_idx
        self.transform = transform

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, index: int):
        row = self.data.iloc[index]
        image_path = str(row["path"])

        with Image.open(image_path) as image_file:
            image = image_file.convert("L")

        label = self.class_to_idx[str(row["disease"])]

        if self.transform is not None:
            image = self.transform(image)

        return image, label


def create_dataloaders(frame, class_to_idx):
    # Keep the raw-image preprocessing specified for this experiment.
    image_transform = transforms.Compose(
        [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.Grayscale(num_output_channels=1),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5]),
        ]
    )

    train_frame = frame[frame["split"] == "train"].copy()
    val_frame = frame[frame["split"] == "val"].copy()
    test_frame = frame[frame["split"] == "test"].copy()

    train_dataset = GallbladderDataset(train_frame, class_to_idx, image_transform)
    val_dataset = GallbladderDataset(val_frame, class_to_idx, image_transform)
    test_dataset = GallbladderDataset(test_frame, class_to_idx, image_transform)

    generator = torch.Generator()
    generator.manual_seed(SEED)

    loader_options = {
        "batch_size": BATCH_SIZE,
        "num_workers": NUM_WORKERS,
        "pin_memory": DEVICE.type == "cuda",
        "worker_init_fn": seed_worker,
    }

    train_loader = DataLoader(
        train_dataset,
        shuffle=True,
        generator=generator,
        **loader_options,
    )
    train_eval_loader = DataLoader(train_dataset, shuffle=False, **loader_options)
    val_loader = DataLoader(val_dataset, shuffle=False, **loader_options)
    test_loader = DataLoader(test_dataset, shuffle=False, **loader_options)

    print("\nDataset sizes:")
    print(f"Train:      {len(train_dataset):,}")
    print(f"Validation: {len(val_dataset):,}")
    print(f"Test:       {len(test_dataset):,}")

    return train_loader, train_eval_loader, val_loader, test_loader


# =============================================================================
# 6. HR FANG LENET-5 — 9 OUTPUTS
# =============================================================================


class LeNet5(nn.Module):
    """
    HR Fang LeNet-5 structure.

    The only architecture change from the 10-output version is:
        fc3: Linear(84, 10) -> Linear(84, 9)

    No custom initialization is applied. PyTorch's default Conv2d and Linear
    initialization is retained.
    """

    def __init__(
        self,
        num_input_channel: int = 1,
        num_classes: int = NUM_CLASSES,
        activation=nn.SELU,
        dropout_rate: float = 0.0,
    ):
        super().__init__()

        self.conv1 = nn.Conv2d(num_input_channel, 6, 5)
        self.activation1 = activation()
        self.pool1 = nn.MaxPool2d(2)

        self.conv2 = nn.Conv2d(6, 16, 5)
        self.activation2 = activation()
        self.pool2 = nn.MaxPool2d(2)

        self.fc1 = nn.Linear(400, 120)
        self.activation3 = activation()
        self.dropout1 = nn.Dropout(p=dropout_rate) if dropout_rate > 0 else None

        self.fc2 = nn.Linear(120, 84)
        self.activation4 = activation()
        self.dropout2 = nn.Dropout(p=dropout_rate) if dropout_rate > 0 else None

        self.fc3 = nn.Linear(84, num_classes)

    def forward(self, x):
        x = self.pool1(self.activation1(self.conv1(x)))
        x = self.pool2(self.activation2(self.conv2(x)))
        x = torch.flatten(x, 1)

        x = self.activation3(self.fc1(x))
        if self.dropout1 is not None:
            x = self.dropout1(x)

        x = self.activation4(self.fc2(x))
        if self.dropout2 is not None:
            x = self.dropout2(x)

        return self.fc3(x)


def verify_model(model: nn.Module) -> None:
    assert tuple(model.conv1.weight.shape) == (6, 1, 5, 5)
    assert tuple(model.conv2.weight.shape) == (16, 6, 5, 5)
    assert tuple(model.fc1.weight.shape) == (120, 400)
    assert tuple(model.fc2.weight.shape) == (84, 120)
    assert tuple(model.fc3.weight.shape) == (9, 84)

    assert isinstance(model.activation1, nn.SELU)
    assert isinstance(model.activation2, nn.SELU)
    assert model.dropout1 is None
    assert model.dropout2 is None
    assert all(parameter.requires_grad for parameter in model.parameters())

    model.eval()
    with torch.inference_mode():
        sample = torch.zeros(2, 1, IMAGE_SIZE, IMAGE_SIZE, device=DEVICE)
        output = model(sample)

    assert tuple(output.shape) == (2, NUM_CLASSES)
    print("\nModel verification passed.")
    print("Output shape:", tuple(output.shape))
    print(
        "Trainable parameters:",
        sum(
            parameter.numel()
            for parameter in model.parameters()
            if parameter.requires_grad
        ),
    )


# =============================================================================
# 7. METRICS
# =============================================================================

ALL_LABELS = list(range(NUM_CLASSES))


def calculate_metrics(
    y_true: List[int],
    y_pred: List[int],
    y_prob: Optional[np.ndarray] = None,
) -> Tuple[dict, List[dict]]:
    y_true_array = np.asarray(y_true, dtype=int)
    y_pred_array = np.asarray(y_pred, dtype=int)

    precision, recall, f1, support = precision_recall_fscore_support(
        y_true_array,
        y_pred_array,
        labels=ALL_LABELS,
        average=None,
        zero_division=0,
    )

    # Fixed-nine-class macro recall. This is useful when a split has no
    # examples for one of the classes; the absent class contributes zero.
    fixed_macro_recall = float(np.mean(recall))

    overall = {
        "accuracy": float(accuracy_score(y_true_array, y_pred_array)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true_array, y_pred_array)),
        "precision_macro": float(
            precision_score(
                y_true_array,
                y_pred_array,
                labels=ALL_LABELS,
                average="macro",
                zero_division=0,
            )
        ),
        "recall_macro": fixed_macro_recall,
        "sensitivity_macro": fixed_macro_recall,
        "f1_macro": float(
            f1_score(
                y_true_array,
                y_pred_array,
                labels=ALL_LABELS,
                average="macro",
                zero_division=0,
            )
        ),
    }

    per_class = []
    for class_index, class_name in enumerate(CLASSES):
        per_class.append(
            {
                "class_index": class_index,
                "disease": class_name,
                "precision": float(precision[class_index]),
                "recall": float(recall[class_index]),
                "sensitivity": float(recall[class_index]),
                "f1_score": float(f1[class_index]),
                "support": int(support[class_index]),
            }
        )

    return overall, per_class


@torch.inference_mode()
def evaluate_loader(model, loader, criterion):
    model.eval()

    y_true: List[int] = []
    y_pred: List[int] = []
    probability_batches = []
    total_loss = 0.0
    total_samples = 0

    for images, labels in loader:
        images = images.to(DEVICE, non_blocking=True)
        labels_device = labels.to(DEVICE, non_blocking=True)

        logits = model(images)
        loss = criterion(logits, labels_device)

        probabilities = torch.softmax(logits, dim=1)
        predictions = logits.argmax(dim=1)

        batch_size = labels_device.size(0)
        total_loss += loss.item() * batch_size
        total_samples += batch_size

        y_true.extend(labels.numpy().tolist())
        y_pred.extend(predictions.cpu().numpy().tolist())
        probability_batches.append(probabilities.cpu().numpy())

    if total_samples == 0:
        raise ValueError("Cannot evaluate an empty DataLoader.")

    y_prob = np.concatenate(probability_batches, axis=0)
    overall, per_class = calculate_metrics(y_true, y_pred, y_prob)
    overall["loss"] = float(total_loss / total_samples)

    return overall, per_class, y_true, y_pred, y_prob


# =============================================================================
# 8. CONFIGURATION, METRICS EXPORT AND CHECKPOINTS
# =============================================================================


def make_experiment_config(classes: List[str]) -> dict:
    return {
        "experiment": "HR Fang LeNet-5 Gallbladder From Scratch",
        "architecture": "HR Fang LeNet5",
        "architecture_change": "Final output layer changed from 10 to 9",
        "number_of_classes": NUM_CLASSES,
        "classes": json.dumps(classes),
        "input_data": "Raw grayscale images",
        "image_size": IMAGE_SIZE,
        "input_channels": 1,
        "activation": "SELU",
        "pooling": "MaxPool2d(2)",
        "dropout_rate": 0,
        "initialization": "Default PyTorch Conv2d and Linear initialization",
        "pretrained_weights": "None",
        "optimizer": "SGD",
        "learning_rate": LEARNING_RATE,
        "momentum": MOMENTUM,
        "weight_decay": WEIGHT_DECAY,
        "loss": "CrossEntropyLoss",
        "batch_size": BATCH_SIZE,
        "epochs": NUM_EPOCHS,
        "seed": SEED,
        "selection_metric": "Validation macro-F1",
        "metadata_path": str(METADATA_PATH),
        "pytorch_version": torch.__version__,
        "device": str(DEVICE),
    }


def write_metrics_excel(
    overall_records: List[dict],
    class_records: List[dict],
    experiment_config: dict,
) -> None:
    overall_df = pd.DataFrame(overall_records)
    class_df = pd.DataFrame(class_records)
    config_df = pd.DataFrame(
        [{"parameter": key, "value": value} for key, value in experiment_config.items()]
    )

    temp_path = EXCEL_PATH.with_name(EXCEL_PATH.stem + "_tmp.xlsx")
    with pd.ExcelWriter(temp_path, engine="openpyxl") as writer:
        overall_df.to_excel(writer, sheet_name="Overall Metrics", index=False)
        class_df.to_excel(writer, sheet_name="Class-wise Metrics", index=False)
        config_df.to_excel(writer, sheet_name="Configuration", index=False)

    os.replace(temp_path, EXCEL_PATH)


def save_checkpoint(
    model,
    optimizer,
    epoch: int,
    split_metrics: dict,
    class_to_idx: dict,
    idx_to_class: dict,
    classes: list,
    experiment_config: dict,
    best_validation_macro_f1: float,
    filename: str,
) -> Path:
    checkpoint_path = CHECKPOINT_DIR / filename

    checkpoint = {
        "experiment": "HR Fang LeNet-5 Gallbladder From Scratch",
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "split_metrics": split_metrics,
        "class_to_idx": class_to_idx,
        "idx_to_class": idx_to_class,
        "classes": classes,
        "experiment_config": experiment_config,
        "seed": SEED,
        "best_validation_macro_f1": best_validation_macro_f1,
    }

    temporary_path = checkpoint_path.with_suffix(".tmp")
    torch.save(checkpoint, temporary_path)
    os.replace(temporary_path, checkpoint_path)
    return checkpoint_path


def load_checkpoint_for_resume(
    checkpoint_path: Path,
    model,
    optimizer,
):
    # This checkpoint is generated by this script and contains Python objects
    # such as dictionaries and lists, in addition to tensors.
    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=False,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    start_epoch = int(checkpoint["epoch"]) + 1
    best_f1 = float(checkpoint.get("best_validation_macro_f1", -1.0))

    print(f"Resuming from {checkpoint_path}")
    print(f"Next epoch: {start_epoch}")
    return start_epoch, best_f1


# =============================================================================
# 9. TRAINING
# =============================================================================


def train_one_epoch(model, loader, criterion, optimizer) -> float:
    model.train()
    total_loss = 0.0
    total_samples = 0

    progress = tqdm(loader, desc="Training", leave=False)
    for images, labels in progress:
        images = images.to(DEVICE, non_blocking=True)
        labels = labels.to(DEVICE, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        total_samples += batch_size
        progress.set_postfix(loss=f"{loss.item():.4f}")

    if total_samples == 0:
        raise ValueError("Training DataLoader is empty.")

    return total_loss / total_samples


def run_training(
    model,
    optimizer,
    criterion,
    train_loader,
    train_eval_loader,
    val_loader,
    test_loader,
    class_to_idx,
    idx_to_class,
    classes,
    experiment_config,
):
    overall_records: List[dict] = []
    class_records: List[dict] = []

    best_val_f1 = -1.0
    start_epoch = 1

    if RESUME_CHECKPOINT is not None:
        if not RESUME_CHECKPOINT.is_file():
            raise FileNotFoundError(f"Resume checkpoint not found: {RESUME_CHECKPOINT}")
        start_epoch, best_val_f1 = load_checkpoint_for_resume(
            RESUME_CHECKPOINT, model, optimizer
        )

    if start_epoch > NUM_EPOCHS:
        print("Checkpoint already reached the configured epoch count.")
        return overall_records, class_records, best_val_f1

    loaders = {
        "train": train_eval_loader,
        "val": val_loader,
        "test": test_loader,
    }

    for epoch in range(start_epoch, NUM_EPOCHS + 1):
        epoch_start = time.time()

        train_optimization_loss = train_one_epoch(
            model, train_loader, criterion, optimizer
        )

        split_metrics = {}
        for split_name, loader in loaders.items():
            overall, per_class, _, _, _ = evaluate_loader(model, loader, criterion)
            split_metrics[split_name] = overall

            overall_records.append(
                {
                    "epoch": epoch,
                    "split": split_name,
                    **overall,
                    "training_optimization_loss": (
                        train_optimization_loss if split_name == "train" else np.nan
                    ),
                }
            )

            for row in per_class:
                class_records.append(
                    {
                        "epoch": epoch,
                        "split": split_name,
                        **row,
                    }
                )

        epoch_duration = time.time() - epoch_start
        for row in overall_records[-3:]:
            row["epoch_duration_seconds"] = epoch_duration
            row["learning_rate"] = optimizer.param_groups[0]["lr"]

        # Validation macro-F1 is the only checkpoint-selection criterion.
        val_f1 = split_metrics["val"]["f1_macro"]
        is_best = val_f1 > best_val_f1
        if is_best:
            best_val_f1 = val_f1

        # Save a complete checkpoint after EVERY epoch.
        checkpoint_path = save_checkpoint(
            model=model,
            optimizer=optimizer,
            epoch=epoch,
            split_metrics=split_metrics,
            class_to_idx=class_to_idx,
            idx_to_class=idx_to_class,
            classes=classes,
            experiment_config=experiment_config,
            best_validation_macro_f1=best_val_f1,
            filename=f"epoch_{epoch:03d}.pth",
        )

        # Maintain a separate best-model checkpoint.
        if is_best:
            save_checkpoint(
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                split_metrics=split_metrics,
                class_to_idx=class_to_idx,
                idx_to_class=idx_to_class,
                classes=classes,
                experiment_config=experiment_config,
                best_validation_macro_f1=best_val_f1,
                filename="best_model.pth",
            )

        # Persist the workbook after every epoch.
        write_metrics_excel(overall_records, class_records, experiment_config)

        print(
            f"\nEpoch {epoch}/{NUM_EPOCHS} | "
            f"Train loss={train_optimization_loss:.4f} | "
            f"Train acc={split_metrics['train']['accuracy']:.4f} | "
            f"Val acc={split_metrics['val']['accuracy']:.4f} | "
            f"Val balanced acc={split_metrics['val']['balanced_accuracy']:.4f} | "
            f"Val macro-F1={val_f1:.4f} | "
            f"Test acc={split_metrics['test']['accuracy']:.4f} | "
            f"Duration={epoch_duration:.1f}s | "
            f"Saved={checkpoint_path.name}"
        )

    return overall_records, class_records, best_val_f1


# =============================================================================
# 10. PLOTTING
# =============================================================================


def save_overall_metric_curves(overall_df: pd.DataFrame) -> None:
    metrics = [
        "loss",
        "accuracy",
        "balanced_accuracy",
        "precision_macro",
        "recall_macro",
        "sensitivity_macro",
        "f1_macro",
    ]

    for metric in metrics:
        if metric not in overall_df.columns:
            continue

        fig, ax = plt.subplots(figsize=(10, 6))
        for split in ("train", "val", "test"):
            subset = overall_df[overall_df["split"] == split].sort_values("epoch")
            if not subset.empty:
                ax.plot(
                    subset["epoch"],
                    subset[metric],
                    marker="o",
                    markersize=3,
                    label=split.capitalize(),
                )

        ax.set_title(f"{metric.replace('_', ' ').title()} Across Epochs")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(metric.replace("_", " ").title())
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(PLOTS_DIR / f"{metric}_curves.png", dpi=300)
        plt.close(fig)


def save_per_class_curves(class_df: pd.DataFrame) -> None:
    metrics = ["precision", "recall", "sensitivity", "f1_score"]

    for metric in metrics:
        fig, ax = plt.subplots(figsize=(13, 7))

        # Validation curves are used for readable class-wise learning plots.
        subset = class_df[class_df["split"] == "val"]
        for disease in CLASSES:
            disease_rows = subset[subset["disease"] == disease].sort_values("epoch")
            if not disease_rows.empty:
                ax.plot(
                    disease_rows["epoch"],
                    disease_rows[metric],
                    marker=".",
                    markersize=3,
                    label=disease,
                )

        ax.set_title(f"Validation Per-Class {metric.replace('_', ' ').title()}")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(metric.replace("_", " ").title())
        ax.set_ylim(0, 1.05)
        ax.grid(True, alpha=0.3)
        ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
        fig.tight_layout()
        fig.savefig(PLOTS_DIR / f"validation_per_class_{metric}.png", dpi=300)
        plt.close(fig)


def save_confusion_matrix_plots(y_true, y_pred, split_name: str) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=ALL_LABELS)

    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=CLASSES,
        yticklabels=CLASSES,
        ax=ax,
    )
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title(f"Best Model — {split_name.capitalize()} Confusion Matrix")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    plt.setp(ax.get_yticklabels(), rotation=0)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / f"{split_name}_confusion_matrix.png", dpi=300)
    plt.close(fig)

    row_sums = cm.sum(axis=1, keepdims=True)
    cm_normalized = np.divide(
        cm,
        row_sums,
        out=np.zeros_like(cm, dtype=float),
        where=row_sums != 0,
    )

    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(
        cm_normalized,
        annot=True,
        fmt=".2f",
        cmap="Blues",
        vmin=0,
        vmax=1,
        xticklabels=CLASSES,
        yticklabels=CLASSES,
        ax=ax,
    )
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title(f"Best Model — {split_name.capitalize()} Normalized Confusion Matrix")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    plt.setp(ax.get_yticklabels(), rotation=0)
    fig.tight_layout()
    fig.savefig(
        PLOTS_DIR / f"{split_name}_normalized_confusion_matrix.png",
        dpi=300,
    )
    plt.close(fig)


def save_roc_and_pr_curves(y_true, y_prob, split_name: str) -> None:
    """
    One-vs-rest multiclass ROC and precision-recall plots.
    Classes with no positive or no negative examples in this split are skipped.
    """
    y_true_array = np.asarray(y_true, dtype=int)
    y_prob_array = np.asarray(y_prob, dtype=float)
    y_binary = label_binarize(y_true_array, classes=ALL_LABELS)

    # ROC
    fig, ax = plt.subplots(figsize=(10, 8))
    plotted = 0
    for class_index, class_name in enumerate(CLASSES):
        binary_target = y_binary[:, class_index]
        if len(np.unique(binary_target)) < 2:
            continue
        fpr, tpr, _ = roc_curve(binary_target, y_prob_array[:, class_index])
        class_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, label=f"{class_name} (AUC={class_auc:.3f})")
        plotted += 1

    ax.plot([0, 1], [0, 1], linestyle="--", label="Chance")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"{split_name.capitalize()} One-vs-Rest ROC Curves")
    ax.grid(True, alpha=0.3)
    if plotted:
        ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / f"{split_name}_roc_curves.png", dpi=300)
    plt.close(fig)

    # Precision-recall
    fig, ax = plt.subplots(figsize=(10, 8))
    plotted = 0
    for class_index, class_name in enumerate(CLASSES):
        binary_target = y_binary[:, class_index]
        if binary_target.sum() == 0:
            continue
        precision, recall, _ = precision_recall_curve(
            binary_target, y_prob_array[:, class_index]
        )
        ap = average_precision_score(binary_target, y_prob_array[:, class_index])
        ax.plot(recall, precision, label=f"{class_name} (AP={ap:.3f})")
        plotted += 1

    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(f"{split_name.capitalize()} One-vs-Rest Precision-Recall Curves")
    ax.grid(True, alpha=0.3)
    if plotted:
        ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / f"{split_name}_precision_recall_curves.png", dpi=300)
    plt.close(fig)


def save_best_model_reports(model, criterion, val_loader, test_loader) -> None:
    for split_name, loader in (("validation", val_loader), ("test", test_loader)):
        overall, per_class, y_true, y_pred, y_prob = evaluate_loader(
            model, loader, criterion
        )

        print(f"\nBest checkpoint — {split_name.upper()} metrics")
        for key, value in overall.items():
            print(f"{key}: {value:.6f}")

        report_dict = classification_report(
            y_true,
            y_pred,
            labels=ALL_LABELS,
            target_names=CLASSES,
            output_dict=True,
            zero_division=0,
        )
        pd.DataFrame(report_dict).transpose().to_csv(
            REPORTS_DIR / f"{split_name}_classification_report.csv"
        )
        pd.DataFrame(per_class).to_csv(
            REPORTS_DIR / f"{split_name}_per_class_metrics.csv",
            index=False,
        )

        save_confusion_matrix_plots(y_true, y_pred, split_name)
        save_roc_and_pr_curves(y_true, y_prob, split_name)


# =============================================================================
# 11. MAIN
# =============================================================================


def main():
    global CLASSES

    print("=" * 78)
    print("HR FANG LENET-5 — GALLBLADDER CLASSIFICATION FROM SCRATCH")
    print("=" * 78)
    print("PyTorch:", torch.__version__)
    print("CUDA available:", torch.cuda.is_available())
    print("Device:", DEVICE)
    if DEVICE.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))
    print("Metadata:", METADATA_PATH.resolve())
    print("Output directory:", OUTPUT_DIR.resolve())

    frame, classes, class_to_idx, idx_to_class = load_and_validate_metadata(
        METADATA_PATH
    )
    CLASSES = classes

    train_loader, train_eval_loader, val_loader, test_loader = create_dataloaders(
        frame, class_to_idx
    )

    # Set seed immediately before construction so initialization is reproducible.
    set_seed(SEED)
    model = LeNet5(
        num_input_channel=1,
        num_classes=NUM_CLASSES,
        activation=nn.SELU,
        dropout_rate=0,
    ).to(DEVICE)

    verify_model(model)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(
        model.parameters(),
        lr=LEARNING_RATE,
        momentum=MOMENTUM,
        weight_decay=WEIGHT_DECAY,
    )

    experiment_config = make_experiment_config(classes)

    print("\nOptimizer:")
    print(optimizer)
    print("\nLoss:")
    print(criterion)

    overall_records, class_records, best_val_f1 = run_training(
        model=model,
        optimizer=optimizer,
        criterion=criterion,
        train_loader=train_loader,
        train_eval_loader=train_eval_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        class_to_idx=class_to_idx,
        idx_to_class=idx_to_class,
        classes=classes,
        experiment_config=experiment_config,
    )

    # Reload the validation-selected best checkpoint for final reporting.
    if not BEST_MODEL_PATH.is_file():
        raise FileNotFoundError(
            "Best checkpoint was not created. Check that training completed "
            "at least one epoch and validation metrics were calculated."
        )

    best_checkpoint = torch.load(
        BEST_MODEL_PATH,
        map_location=DEVICE,
        weights_only=False,
    )
    best_model = LeNet5(
        num_input_channel=1,
        num_classes=NUM_CLASSES,
        activation=nn.SELU,
        dropout_rate=0,
    ).to(DEVICE)
    best_model.load_state_dict(best_checkpoint["model_state_dict"])
    best_model.eval()

    print("\n" + "=" * 78)
    print("TRAINING FINISHED")
    print("=" * 78)
    print("Best epoch:", best_checkpoint["epoch"])
    print("Best validation macro-F1:", best_checkpoint["validation_macro_f1"])
    print("Best checkpoint:", BEST_MODEL_PATH)

    # Re-read the workbook so plots also work when training was resumed.
    overall_df = pd.read_excel(EXCEL_PATH, sheet_name="Overall Metrics")
    class_df = pd.read_excel(EXCEL_PATH, sheet_name="Class-wise Metrics")

    save_overall_metric_curves(overall_df)
    save_per_class_curves(class_df)
    save_best_model_reports(best_model, criterion, val_loader, test_loader)

    print("\nAll outputs saved:")
    print("Checkpoints:", CHECKPOINT_DIR.resolve())
    print("Metrics workbook:", EXCEL_PATH.resolve())
    print("Plots:", PLOTS_DIR.resolve())
    print("Reports:", REPORTS_DIR.resolve())


if __name__ == "__main__":
    CLASSES: List[str] = []
    main()
