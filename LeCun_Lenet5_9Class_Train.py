"""
LeCun et al. (1998) LeNet-5 for 9 gallbladder MRI classes.

Architecture:
  32x32 grayscale -> C1(6, 5x5) -> S2(trainable subsampling)
  -> C3(16 maps, original sparse connectivity) -> S4(trainable subsampling)
  -> C5(120, 5x5) -> F6(84) -> 9 fixed-centre Euclidean RBF outputs.

Training:
  Stochastic Diagonal Levenberg-Marquardt (SDLM), Appendix C:
  * one pattern per parameter update
  * one diagonal Gauss-Newton estimate per parameter, recomputed from
    500 patterns before each pass
  * epsilon_k = eta / (mu + h_kk)
  * fixed randomized training order repeated for 20 passes

Important fidelity notes:
  * LeCun et al. describe a training set and a disjoint test set; they do
    not describe a separate validation-driven checkpoint-selection protocol
    for the original LeNet-5 MNIST experiment. This script uses your
    pre-existing validation split for monitoring and checkpoint selection.
  * The paper does not prescribe universal numerical values for eta, mu,
    or the rubbish-class penalty J. The defaults below are explicit
    starting values and must be reported as implementation choices.
  * The 9 fixed bipolar class codes are an adaptation to your nine classes.
  * The diagonal GGN estimate is calculated for the actual shared
    convolutional parameters by differentiating each output distance with
    respect to each parameter tensor. The diagonal of J^T H_loss J is
    accumulated, including cross-output terms. This is computationally
    expensive but follows the stated diagonal Gauss-Newton construction.
"""

import os
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, precision_score,
    recall_score, f1_score, confusion_matrix, classification_report
)

# ----------------------------- CONFIG ---------------------------------

METADATA_PATH = "metadata_72_8_20 Hindu.xlsx"  # CHANGE if needed
IMAGE_ROOT = None  # e.g. r"D:\GallbladderMRI"; None uses metadata 'path'
OUTPUT_DIR = "LeCun_LeNet5_9class_SDLM"

CLASS_NAMES = [
    "1Gallstones",
    "2Abdomen and retroperitoneum",
    "3cholecystitis",
    "4Membranous and gangrenous cholecystitis",
    "5Perforation",
    "6Polyps and cholesterol crystals",
    "7Adenomyomatosis",
    "8Carcinoma",
    "9Various causes of gallbladder wall thickening",
]
NUM_CLASSES = 9

IMAGE_SIZE = 32
PASSES = 50                         # paper: typically 20 repetitions
CURVATURE_PATTERNS = 500            # paper: re-estimate on 500 patterns
ETA = 1.0                           # paper leaves eta hand-tuned
MU = 1.0                            # positive damping; tune/record explicitly
RUBBISH_PENALTY_J = 10.0            # positive; paper does not give universal value
SEED = 42
NUM_WORKERS = 0                     # safe default for Windows; increase if desired
CURVATURE_EVERY_PASS = True

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def seed_everything(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# -------------------------- CLASS CODES --------------------------------

def generate_class_codes(num_classes=9, code_size=84, seed=42,
                         candidates=20000):
    """
    Deterministic bipolar (+1/-1) codebook. Greedy best-of-random search
    maximizes minimum pairwise Hamming distance. Codes are fixed buffers.
    """
    rng = np.random.default_rng(seed)
    best_codes, best_min_distance = None, -1
    for _ in range(candidates):
        codes = rng.choice([-1.0, 1.0], size=(num_classes, code_size)).astype(np.float32)
        d = (codes[:, None, :] != codes[None, :, :]).sum(axis=2)
        d += np.eye(num_classes, dtype=np.int64) * (code_size + 1)
        min_d = int(d.min())
        if min_d > best_min_distance:
            best_codes, best_min_distance = codes.copy(), min_d
    return torch.tensor(best_codes, dtype=torch.float32), best_min_distance


# ----------------------- ORIGINAL LENET-5 -------------------------------

class ScaledTanh(nn.Module):
    def forward(self, x):
        return 1.7159 * torch.tanh((2.0 / 3.0) * x)


class TrainableSubsampling(nn.Module):
    """2x2 average subsampling, trainable map-wise coefficient and bias."""
    def __init__(self, channels):
        super().__init__()
        self.a = nn.Parameter(torch.ones(1, channels, 1, 1))
        self.b = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.act = ScaledTanh()

    def forward(self, x):
        return self.act(self.a * F.avg_pool2d(x, 2, 2) * 4.0 + self.b)


# Original C3 partial-connectivity table (input S2 maps for each C3 map).
C3_CONNECTIONS = [
    [0, 1, 2], [1, 2, 3], [2, 3, 4], [3, 4, 5],
    [0, 4, 5], [0, 1, 5],
    [0, 1, 2, 3], [1, 2, 3, 4], [2, 3, 4, 5],
    [0, 3, 4, 5], [0, 1, 4, 5], [0, 1, 2, 5],
    [0, 1, 3, 4], [1, 2, 4, 5], [0, 2, 3, 5],
    [0, 1, 2, 3, 4, 5],
]


class SparseC3(nn.Module):
    def __init__(self):
        super().__init__()
        self.maps = nn.ModuleList([
            nn.Conv2d(len(channels), 1, kernel_size=5, bias=True)
            for channels in C3_CONNECTIONS
        ])
        self.act = ScaledTanh()

    def forward(self, x):
        z = [conv(x[:, channels, :, :])
             for channels, conv in zip(C3_CONNECTIONS, self.maps)]
        return self.act(torch.cat(z, dim=1))


class FixedRBFOutput(nn.Module):
    def __init__(self, centres):
        super().__init__()
        self.register_buffer("centres", centres.clone())

    def forward(self, x):
        # Squared Euclidean distances; smallest distance is predicted class.
        return ((x[:, None, :] - self.centres[None, :, :]) ** 2).sum(dim=2)


class LeNet5LeCun(nn.Module):
    def __init__(self, class_codes):
        super().__init__()
        self.c1 = nn.Conv2d(1, 6, 5, bias=True)
        self.c1_act = ScaledTanh()
        self.s2 = TrainableSubsampling(6)
        self.c3 = SparseC3()
        self.s4 = TrainableSubsampling(16)
        self.c5 = nn.Conv2d(16, 120, 5, bias=True)
        self.c5_act = ScaledTanh()
        self.f6 = nn.Linear(120, 84)
        self.f6_act = ScaledTanh()
        self.output = FixedRBFOutput(class_codes)

        self.apply(self._lecun_initialize)

    @staticmethod
    def _lecun_initialize(module):
        # Appendix A initialization: uniform in [-2.4 / fan_in, +2.4 / fan_in], biases = 0
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            fan_in = nn.init._calculate_correct_fan(module.weight, "fan_in")
            bound = 2.4 / fan_in
            nn.init.uniform_(module.weight, -bound, bound)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

        elif isinstance(module, TrainableSubsampling):
            # Fan-in for a 2x2 subsampling window is 4 -> bound = +/- 0.6
            bound = 2.4 / 4.0
            for attr in ("a", "weight", "coeff", "scale"):
                param = getattr(module, attr, None)
                if isinstance(param, nn.Parameter):
                    nn.init.uniform_(param, -bound, bound)
            for attr in ("b", "bias"):
                param = getattr(module, attr, None)
                if isinstance(param, nn.Parameter):
                    nn.init.zeros_(param)

    def forward(self, x):
        x = self.c1_act(self.c1(x))  # [B, 6, 28, 28]
        x = self.s2(x)  # [B, 6, 14, 14]
        x = self.c3(x)  # [B, 16, 10, 10]
        x = self.s4(x)  # [B, 16, 5, 5]
        x = self.c5_act(self.c5(x))  # [B, 120, 1, 1]
        x = self.f6_act(self.f6(x.flatten(1)))  # [B, 84]
        return self.output(x)  # [B, len(class_codes)] distances


# -------------------------- ORIGINAL LOSS -------------------------------

def lecun_discriminative_loss(distances, targets, rubbish_penalty=10.0):
    """
    E^p = y_D + log(exp(-J) + sum_i exp(-y_i)).
    Stable implementation using logsumexp.
    """
    correct = distances.gather(1, targets.view(-1, 1)).squeeze(1)
    rubbish = torch.full(
        (distances.shape[0], 1), -float(rubbish_penalty),
        dtype=distances.dtype, device=distances.device
    )
    log_partition = torch.logsumexp(
        torch.cat([-distances, rubbish], dim=1), dim=1
    )
    return correct + log_partition


# ------------------- PARAMETER INITIALIZATION AUDIT --------------------

def count_trainable_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def print_parameter_count(model):
    print("\nTrainable parameter counts:")
    total = 0
    for name, module in [
        ("C1", model.c1), ("S2", model.s2), ("C3", model.c3),
        ("S4", model.s4), ("C5", model.c5), ("F6", model.f6)
    ]:
        n = sum(p.numel() for p in module.parameters() if p.requires_grad)
        total += n
        print(f"{name:>3}: {n:,}")
    print(f"Total trainable: {total:,}")
    print("RBF class centres: fixed buffers (not trainable)")
    print(f"Model total: {count_trainable_parameters(model):,}")


# ------------------------------ DATA ------------------------------------

class GallbladderDataset(Dataset):
    def __init__(self, frame, class_to_idx, transform):
        self.frame = frame.reset_index(drop=True)
        self.class_to_idx = class_to_idx
        self.transform = transform

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index):
        row = self.frame.iloc[index]
        p = Path(str(row["path"]))
        if not p.is_file() and IMAGE_ROOT:
            p = Path(IMAGE_ROOT) / p.name
        if not p.is_file():
            raise FileNotFoundError(
                f"Image not found: {row['path']}. Fix metadata path or IMAGE_ROOT."
            )
        image = Image.open(p).convert("L")
        return self.transform(image), self.class_to_idx[str(row["disease"])]


# LeCun's MNIST preprocessing maps white background to -0.1, black to 1.175.
transform = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor(),
    transforms.Lambda(lambda x: 1.175 - 1.275 * x),
])


# ---------------------- SDLM CURVATURE ESTIMATE -------------------------

def flatten_grads(grads):
    return torch.cat([g.reshape(-1) for g in grads])


@torch.enable_grad()
def estimate_diagonal_ggn(model, loader, params, max_patterns=500):
    """
    Estimate diag(J^T H_loss J) over up to max_patterns training examples.

    For the LeCun discriminative RBF loss, the output-space Hessian is
      H = diag(p) - p p^T,
    where p_i = exp(-y_i)/(exp(-J)+sum_j exp(-y_j)).
    Thus diag(J^T H J) = sum_i p_i*g_i^2 - (sum_i p_i*g_i)^2,
    with g_i = d y_i / d theta. This correctly accumulates shared
    convolutional parameter gradients because autograd returns gradients
    with respect to the shared parameter tensors.

    This is deliberately pattern-wise and can take time: 500 patterns x
    9 output Jacobian rows per pass.
    """
    model.eval()
    h_sum = torch.zeros(
        sum(p.numel() for p in params), device=DEVICE, dtype=torch.float32
    )
    seen = 0

    for images, _ in loader:
        for n in range(images.shape[0]):
            if seen >= max_patterns:
                break
            x = images[n:n+1].to(DEVICE)
            distances = model(x)[0]  # [9]
            # p over nine classes plus the rubbish class.
            logits = torch.cat([
                -distances,
                torch.tensor([-RUBBISH_PENALTY_J], device=DEVICE)
            ])
            probs = torch.softmax(logits, dim=0)[:NUM_CLASSES]

            jac_rows = []
            for class_index in range(NUM_CLASSES):
                grads = torch.autograd.grad(
                    distances[class_index], params,
                    retain_graph=(class_index < NUM_CLASSES - 1),
                    create_graph=False, allow_unused=False
                )
                jac_rows.append(flatten_grads(grads).detach())

            jac = torch.stack(jac_rows, dim=0)  # [9, parameter_count]
            weighted_sum = (probs[:, None] * jac).sum(dim=0)
            diagonal = (probs[:, None] * jac.square()).sum(dim=0) \
                       - weighted_sum.square()
            h_sum += diagonal.clamp_min(0)
            seen += 1

        if seen >= max_patterns:
            break

    if seen == 0:
        raise RuntimeError("No patterns available for curvature estimation.")
    return h_sum / seen


# --------------------------- SDLM TRAINING ------------------------------

def sdlm_update_one_pattern(model, image, target, params, step_sizes):
    model.train()
    model.zero_grad(set_to_none=True)
    distances = model(image.unsqueeze(0))
    loss = lecun_discriminative_loss(
        distances, target.view(1), RUBBISH_PENALTY_J
    ).mean()
    grads = torch.autograd.grad(loss, params, allow_unused=False)

    offset = 0
    with torch.no_grad():
        for parameter, gradient in zip(params, grads):
            count = parameter.numel()
            local_step = step_sizes[offset:offset + count].view_as(parameter)
            parameter.add_(-local_step * gradient)
            offset += count
    return float(loss.detach().item())


def train_one_pass(model, train_dataset, fixed_order, step_sizes, params):
    model.train()
    total_loss = 0.0
    for index in fixed_order:
        image, target = train_dataset[index]
        image = image.to(DEVICE)
        target = torch.tensor(target, dtype=torch.long, device=DEVICE)
        total_loss += sdlm_update_one_pattern(
            model, image, target, params, step_sizes
        )
    return total_loss / len(fixed_order)


# ------------------------- VALIDATION / TEST ----------------------------

@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    total_loss, targets_all, preds_all = 0.0, [], []
    for images, targets in loader:
        images, targets = images.to(DEVICE), targets.to(DEVICE)
        distances = model(images)
        loss = lecun_discriminative_loss(
            distances, targets, RUBBISH_PENALTY_J
        )
        total_loss += loss.sum().item()
        targets_all.extend(targets.cpu().tolist())
        preds_all.extend(distances.argmin(dim=1).cpu().tolist())

    y_true, y_pred = np.asarray(targets_all), np.asarray(preds_all)
    metrics = {
        "loss": total_loss / len(loader.dataset),
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "macro_precision": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "macro_recall": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "macro_sensitivity": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
    }
    return metrics, y_true, y_pred


# -------------------------------- MAIN ----------------------------------

def main():
    seed_everything()
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    if not Path(METADATA_PATH).is_file():
        raise FileNotFoundError(f"Metadata not found: {Path(METADATA_PATH).resolve()}")

    df = pd.read_excel(METADATA_PATH)
    required = {"filename", "disease", "patient", "path", "split"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Metadata missing columns: {sorted(missing)}")

    df["disease"] = df["disease"].astype(str)
    unknown = sorted(set(df["disease"]) - set(CLASS_NAMES))
    absent = sorted(set(CLASS_NAMES) - set(df["disease"]))
    if unknown or absent:
        raise ValueError(
            f"Class labels mismatch. Unexpected={unknown}; missing={absent}. "
            "Edit CLASS_NAMES to exactly match metadata."
        )

    class_to_idx = {name: i for i, name in enumerate(CLASS_NAMES)}
    split_col = df["split"].astype(str).str.strip().str.lower()
    train_df = df[split_col == "train"].copy()
    val_df = df[split_col.isin(["val", "valid", "validation"])].copy()
    test_df = df[split_col == "test"].copy()
    if min(len(train_df), len(val_df), len(test_df)) == 0:
        raise ValueError("Train, validation, or test split is empty.")

    # Verify patient-wise disjointness using patient IDs.
    patient_sets = {
        "train": set(train_df["patient"].astype(str)),
        "val": set(val_df["patient"].astype(str)),
        "test": set(test_df["patient"].astype(str)),
    }
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        overlap = patient_sets[a] & patient_sets[b]
        if overlap:
            raise ValueError(
                f"Patient leakage between {a} and {b}: {len(overlap)} IDs. "
                "If patient IDs are only unique within disease, use a globally "
                "unique patient/group_id column for this check."
            )

    class_codes, min_hamming = generate_class_codes(
        NUM_CLASSES, 84, seed=SEED
    )
    torch.save(
        {"class_names": CLASS_NAMES, "class_codes": class_codes,
         "minimum_pairwise_hamming_distance": min_hamming},
        Path(OUTPUT_DIR) / "fixed_class_codes.pth"
    )
    with open(Path(OUTPUT_DIR) / "class_mapping.json", "w", encoding="utf-8") as f:
        json.dump({name: idx for name, idx in class_to_idx.items()}, f, indent=2)

    print("Class mapping:", class_to_idx)
    print(f"Images: train={len(train_df)}, val={len(val_df)}, test={len(test_df)}")
    print(f"Minimum class-code Hamming distance: {min_hamming}/84")
    print(f"Device: {DEVICE}")
    print(f"SDLM: eta={ETA}, mu={MU}, J={RUBBISH_PENALTY_J}")
    print("Note: eta, mu and J are explicit configurable values, not universal "
          "numerical values prescribed by the paper.")

    train_ds = GallbladderDataset(train_df, class_to_idx, transform)
    val_ds = GallbladderDataset(val_df, class_to_idx, transform)
    test_ds = GallbladderDataset(test_df, class_to_idx, transform)
    val_loader = DataLoader(
        val_ds, batch_size=128, shuffle=False, num_workers=NUM_WORKERS
    )
    test_loader = DataLoader(
        test_ds, batch_size=128, shuffle=False, num_workers=NUM_WORKERS
    )
    # Sequential dataset access is used; fixed_order determines the random order.
    curvature_loader = DataLoader(
        train_ds, batch_size=1, shuffle=False, num_workers=NUM_WORKERS
    )

    model = LeNet5LeCun(class_codes).to(DEVICE)
    print_parameter_count(model)
    params = [p for p in model.parameters() if p.requires_grad]
    param_count = sum(p.numel() for p in params)

    # One fixed random permutation, reused for each of the 20 training passes.
    order_rng = np.random.default_rng(SEED)
    fixed_order = order_rng.permutation(len(train_ds)).tolist()

    history = []
    best_val_f1, best_epoch = -1.0, -1
    step_sizes = None

    for epoch in range(1, PASSES + 1):
        print(f"\nPass {epoch}/{PASSES}: estimating diagonal GGN...")
        h_diag = estimate_diagonal_ggn(
            model, curvature_loader, params, CURVATURE_PATTERNS
        )
        step_sizes = ETA / (MU + h_diag)
        step_sizes = step_sizes.clamp(max=1.0e3)

        print(
            f"Curvature estimate: min={h_diag.min().item():.6e}, "
            f"median={h_diag.median().item():.6e}, "
            f"max={h_diag.max().item():.6e}; "
            f"step median={step_sizes.median().item():.6e}"
        )

        train_loss = train_one_pass(
            model, train_ds, fixed_order, step_sizes, params
        )
        val_metrics, val_true, val_pred = evaluate(model, val_loader)

        row = {"epoch": epoch, "train_loss": train_loss}
        row.update({f"val_{k}": v for k, v in val_metrics.items()})
        row.update({
            "eta": ETA, "mu": MU, "rubbish_penalty_J": RUBBISH_PENALTY_J,
            "curvature_patterns": CURVATURE_PATTERNS,
            "curvature_min": float(h_diag.min().item()),
            "curvature_median": float(h_diag.median().item()),
            "curvature_max": float(h_diag.max().item()),
        })
        history.append(row)

        print(
            f"Pass {epoch:02d} | train loss={train_loss:.6f} | "
            f"val loss={val_metrics['loss']:.6f} | "
            f"val acc={val_metrics['accuracy']:.4f} | "
            f"val balanced acc={val_metrics['balanced_accuracy']:.4f} | "
            f"val macro-F1={val_metrics['macro_f1']:.4f}"
        )

        checkpoint = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "class_names": CLASS_NAMES,
            "class_to_idx": class_to_idx,
            "class_codes": class_codes,
            "c3_connections": C3_CONNECTIONS,
            "optimizer": "Stochastic Diagonal Levenberg-Marquardt",
            "eta": ETA, "mu": MU, "rubbish_penalty_J": RUBBISH_PENALTY_J,
            "curvature_patterns": CURVATURE_PATTERNS,
            "diagonal_ggn": h_diag.detach().cpu(),
            "step_sizes": step_sizes.detach().cpu(),
            "train_loss": train_loss,
            "val_metrics": val_metrics,
            "seed": SEED,
        }
        torch.save(
            checkpoint,
            Path(OUTPUT_DIR) / f"checkpoint_epoch_{epoch:02d}.pth"
        )
        pd.DataFrame(history).to_excel(
            Path(OUTPUT_DIR) / "epoch_metrics.xlsx", index=False
        )

        # Validation is used for checkpoint selection; test remains untouched.
        if val_metrics["macro_f1"] > best_val_f1:
            best_val_f1, best_epoch = val_metrics["macro_f1"], epoch
            torch.save(checkpoint, Path(OUTPUT_DIR) / "best_validation_macro_f1.pth")
            cm = confusion_matrix(
                val_true, val_pred, labels=list(range(NUM_CLASSES))
            )
            pd.DataFrame(cm, index=CLASS_NAMES, columns=CLASS_NAMES).to_excel(
                Path(OUTPUT_DIR) / "best_validation_confusion_matrix.xlsx"
            )

    # Final test evaluation exactly once, using best validation checkpoint.
    best = torch.load(
        Path(OUTPUT_DIR) / "best_validation_macro_f1.pth",
        map_location=DEVICE, weights_only=False
    )
    model.load_state_dict(best["model_state_dict"])
    test_metrics, y_true, y_pred = evaluate(model, test_loader)

    cm = confusion_matrix(y_true, y_pred, labels=list(range(NUM_CLASSES)))
    pd.DataFrame(cm, index=CLASS_NAMES, columns=CLASS_NAMES).to_excel(
        Path(OUTPUT_DIR) / "best_checkpoint_test_confusion_matrix.xlsx"
    )
    report = classification_report(
        y_true, y_pred, labels=list(range(NUM_CLASSES)),
        target_names=CLASS_NAMES, output_dict=True, zero_division=0
    )
    pd.DataFrame(report).transpose().to_excel(
        Path(OUTPUT_DIR) / "best_checkpoint_test_classification_report.xlsx"
    )

    with open(Path(OUTPUT_DIR) / "run_summary.json", "w", encoding="utf-8") as f:
        json.dump({
            "best_epoch_by_validation_macro_f1": best_epoch,
            "best_validation_macro_f1": best_val_f1,
            "test_metrics_from_best_validation_checkpoint": test_metrics,
            "trainable_parameters": count_trainable_parameters(model),
            "class_names": CLASS_NAMES,
            "class_code_minimum_hamming_distance": min_hamming,
            "optimizer": "Stochastic Diagonal Levenberg-Marquardt",
            "eta": ETA, "mu": MU, "rubbish_penalty_J": RUBBISH_PENALTY_J,
            "curvature_patterns": CURVATURE_PATTERNS,
            "passes": PASSES,
        }, f, indent=2)

    print("\nTraining finished.")
    print(f"Best validation macro-F1: {best_val_f1:.4f} at pass {best_epoch}")
    print("Test metrics (best validation checkpoint):", test_metrics)
    print("Results:", Path(OUTPUT_DIR).resolve())


if __name__ == "__main__":
    main()
