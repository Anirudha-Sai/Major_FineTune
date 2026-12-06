from pathlib import Path
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


parser = argparse.ArgumentParser(description="Plot metrics from a LeNet-5 from-scratch training workbook.")
parser.add_argument(
    "experiment",
    nargs="?",
    default="Hindu_LeNet5_Gallbladder_FromScratch",
    help="Experiment folder name",
)
args = parser.parse_args()

OUTPUT_DIR = Path(args.experiment)
EXCEL_PATH = OUTPUT_DIR / "metrics" / "training_metrics.xlsx"
PLOTS_DIR = OUTPUT_DIR / "plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

if not EXCEL_PATH.is_file():
    raise FileNotFoundError(f"Metrics workbook not found: {EXCEL_PATH.resolve()}")

overall_df = pd.read_excel(EXCEL_PATH, sheet_name="Overall Metrics")
class_df = pd.read_excel(EXCEL_PATH, sheet_name="Class-wise Metrics")

# Overall train/validation/test curves
metric_names = [
    "loss",
    "accuracy",
    "balanced_accuracy",
    "precision_macro",
    "recall_macro",
    "sensitivity_macro",
    "f1_macro",
]

for metric_name in metric_names:
    if metric_name not in overall_df.columns:
        continue

    fig, ax = plt.subplots(figsize=(9, 5))
    for split_name in ("train", "val", "test"):
        subset = overall_df[overall_df["split"] == split_name].sort_values("epoch")
        subset = subset.dropna(subset=[metric_name])
        if not subset.empty:
            ax.plot(
                subset["epoch"],
                subset[metric_name],
                marker="o",
                markersize=3,
                label=split_name.capitalize(),
            )

    ax.set_title(metric_name.replace("_", " ").title() + " Across Epochs")
    ax.set_xlabel("Epoch")
    ax.set_ylabel(metric_name.replace("_", " ").title())
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / f"{metric_name}.png", dpi=300)
    plt.close(fig)

# Validation per-class curves
for metric_name in ("precision", "recall", "sensitivity", "f1_score"):
    fig, ax = plt.subplots(figsize=(13, 7))
    subset = class_df[class_df["split"] == "val"]

    for disease in subset["disease"].drop_duplicates():
        disease_rows = subset[subset["disease"] == disease].sort_values("epoch")
        if not disease_rows.empty:
            ax.plot(
                disease_rows["epoch"],
                disease_rows[metric_name],
                marker=".",
                markersize=3,
                label=disease,
            )

    ax.set_title("Validation Per-Class " + metric_name.replace("_", " ").title())
    ax.set_xlabel("Epoch")
    ax.set_ylabel(metric_name.replace("_", " ").title())
    ax.set_ylim(0, 1.05)
    ax.grid(True, alpha=0.3)
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / f"validation_per_class_{metric_name}.png", dpi=300)
    plt.close(fig)

print("Workbook:", EXCEL_PATH.resolve())
print("Plots:", PLOTS_DIR.resolve())
