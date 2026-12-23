"""Regenerate Figures 1-3 directly from the open-source results/ directory."""
from pathlib import Path
import csv
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Rectangle
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "results/figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Liberation Sans", "DejaVu Sans", "Arial"],
    "axes.unicode_minus": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

DIMENSIONS = {
    "dass42": {"D": "Depression", "A": "Anxiety", "S": "Stress"},
    "ipip50_100k": {
        "EXT": "Extraversion",
        "EST": "Emotional Stability",
        "AGR": "Agreeableness",
        "CSN": "Conscientiousness",
        "OPN": "Intellect/Imagination",
    },
}


def load_csv_errors(path: Path, dims: list[str]) -> np.ndarray:
    errs = []
    with path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            errs.append([float(row[f"pred_{d}"]) - float(row[f"gold_{d}"]) for d in dims])
    return np.asarray(errs, dtype=float)


def mse_of(path: Path, dims: list[str]) -> float:
    return float(np.mean(load_csv_errors(path, dims) ** 2))


def mean_seed_mse(folder: Path, prefix: str, dims: list[str]) -> float:
    return float(np.mean([mse_of(folder / f"{prefix}_seed{s}.csv", dims) for s in (11, 22, 33)]))


def build_figures2_and_3():
    runs = {
        "dass42": "DASS-42 (N = 1,000)",
        "ipip50_100k": "IPIP-50 (N = 1,000)",
    }
    methods = [
        ("random_ridge", "Random + Ridge", True),
        ("irt", "Unidim. PCM (end-to-end)", False),
        ("random_ridge_prorate", "Random + Mean extrapolation", True),
        ("random_ridge_train_mean_impute", "Random + Train-mean imputation", True),
        ("random_mirt", "Random + Multidim. PCM", True),
        ("mirt", "Multidim. PCM (end-to-end)", False),
        ("random9_random_scoring", "Random + SFT-R", True),
        ("teacher9_random9", "SFT-T selection + SFT-R scoring", False),
        ("teacher9", "SFT-T (end-to-end)", False),
        ("grpo_step100", "GRPO (end-to-end)", False),
    ]
    colors = ["#949da5"] * 4 + ["#cc9e72", "#ac6b39", "#4c78a8", "#59a14f", "#986b93", "#167c78"]

    fig2, axes = plt.subplots(1, 2, figsize=(10.6, 4.9), sharey=True, constrained_layout=True)
    fig3 = plt.figure(figsize=(12.4, 6.6), constrained_layout=True)
    panels = fig3.subfigures(2, 1)

    for index, (ds, panel_title) in enumerate(runs.items()):
        folder = ROOT / "results/anonymized_test1000_predictions" / ds
        dims = list(DIMENSIONS[ds].keys())
        values = [
            mean_seed_mse(folder, key, dims) if is_multi else mse_of(folder / f"{key}.csv", dims)
            for key, _, is_multi in methods
        ]
        ax = axes[index]
        bars = ax.barh(range(len(values)), values, color=colors, height=0.72)
        ax.set(
            yticks=range(len(values)),
            yticklabels=[label for _, label, _ in methods],
            ylim=(len(values) - 0.4, -0.6),
            xlim=(0, max(values) * 1.19),
            xlabel="Mean squared error (squared scale points)",
        )
        ax.set_title(panel_title, fontsize=11.5, fontweight="bold")
        ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)

        errors = load_csv_errors(folder / "grpo_step100.csv", dims)
        panel = panels[index]
        panel.suptitle(panel_title, fontsize=12.5, fontweight="bold")
        dim_axes = panel.subplots(1, len(dims), sharey=True)
        bound = int(np.ceil(np.abs(errors).max() / 5) * 5)
        edges = np.arange(-bound - 0.5, bound + 1, 1)
        for j, (axis, dim_name) in enumerate(zip(dim_axes, DIMENSIONS[ds].values())):
            counts, _ = np.histogram(errors[:, j], bins=edges)
            axis.bar(edges[:-1] + 0.5, counts / len(errors), width=0.90, color="#467faa")
            axis.axvline(0, color="#b05a20", lw=1.4, ls="--")
            axis.set_title(dim_name, fontsize=10.5)
            axis.set_xlim(edges[0], edges[-1])
            axis.set_xlabel("Signed error (points)", fontsize=9.2)
            axis.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            axis.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
            axis.spines[["top", "right"]].set_visible(False)
        dim_axes[0].set_ylabel("Respondents", fontsize=9.8)

    fig2.savefig(OUT_DIR / "brm_fig2_mse_comparison.pdf")
    fig2.savefig(OUT_DIR / "brm_fig2_mse_comparison.png", dpi=300)
    fig3.savefig(OUT_DIR / "brm_fig3_signed_errors.pdf")
    fig3.savefig(OUT_DIR / "brm_fig3_signed_errors.png", dpi=300)
    plt.close("all")
    print("Regenerated Figures 2 & 3 into", OUT_DIR)


if __name__ == "__main__":
    build_figures2_and_3()
