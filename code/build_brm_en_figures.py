"""Generate publication-ready English vector figures (Figures 1-3) for Behavior Research Methods."""
from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Rectangle
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np

OUT_DIR = Path(__file__).resolve().parent / "brm_en"
OUT_DIR.mkdir(parents=True, exist_ok=True)
ROOT = Path(__file__).resolve().parent.parent.parent

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Liberation Sans", "DejaVu Sans", "Arial"],
    "axes.unicode_minus": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

DIMENSIONS = {
    "dass42": {
        "D": "Depression",
        "A": "Anxiety",
        "S": "Stress",
    },
    "ipip50_100k": {
        "EXT": "Extraversion",
        "EST": "Emotional Stability",
        "AGR": "Agreeableness",
        "CSN": "Conscientiousness",
        "OPN": "Intellect/Imagination",
    },
}


def draw_rbox(ax, cx, cy, w, h, fc, ec, lw=1.6, radius=0.18, zorder=2, ls="-"):
    patch = FancyBboxPatch(
        (cx - w / 2, cy - h / 2),
        w,
        h,
        boxstyle=f"round,pad=0.04,rounding_size={radius}",
        fc=fc,
        ec=ec,
        lw=lw,
        ls=ls,
        zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def draw_arrow(ax, pts, color="#24445B", lw=1.8, rad=0.0, scale=14, zorder=4):
    if len(pts) == 2:
        conn = f"arc3,rad={rad}"
        ax.add_patch(
            FancyArrowPatch(
                pts[0],
                pts[1],
                connectionstyle=conn,
                arrowstyle="-|>",
                mutation_scale=scale,
                color=color,
                lw=lw,
                zorder=zorder,
            )
        )
    else:
        for p1, p2 in zip(pts[:-2], pts[1:-1]):
            ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color=color, lw=lw, zorder=zorder, solid_capstyle="round")
        ax.add_patch(
            FancyArrowPatch(
                pts[-2],
                pts[-1],
                arrowstyle="-|>",
                mutation_scale=scale,
                color=color,
                lw=lw,
                zorder=zorder,
            )
        )


def build_figure1():
    """Programmatic vector diagram of (a) Adaptive Offline-Replay Administration and (b) GRPO Training."""
    fig, ax = plt.subplots(figsize=(12.6, 6.4))
    fig.patch.set_facecolor("white")
    ax.set_xlim(0, 20)
    ax.set_ylim(0, 10.2)
    ax.axis("off")

    navy = "#1E354D"
    blue = "#2864A5"
    teal = "#167C78"
    amber = "#C05E22"
    slate = "#556472"

    # Outer Panel a container
    draw_rbox(ax, 10.0, 6.85, 19.3, 6.05, "#FCFDFE", "#2C4A67", lw=1.5, radius=0.22, zorder=1)
    ax.text(0.68, 9.52, "a   Adaptive Administration (Offline Replay)", fontsize=12.5, fontweight="bold", color=navy, va="center")

    # Item Bank (left)
    draw_rbox(ax, 2.05, 6.72, 2.45, 2.45, "#EEF4FA", "#8CA8C8", lw=1.3, radius=0.14, zorder=2)
    draw_rbox(ax, 2.22, 6.56, 2.45, 2.45, "#F6FAFE", blue, lw=1.5, radius=0.14, zorder=3)
    ax.text(2.22, 7.36, "Item Bank", fontsize=11.5, fontweight="bold", color=blue, ha="center", va="center", zorder=5)
    ax.text(2.22, 6.72, "Item IDs & texts\nSubscale keys\nReverse flags\nScoring rules", fontsize=8.8, color=slate, ha="center", va="center", linespacing=1.32, zorder=5)

    # Central LLM Model Box
    draw_rbox(ax, 6.55, 6.65, 3.85, 2.95, "#EDF4FC", blue, lw=2.2, radius=0.22, zorder=3)
    # Subtle neural network motif inside top of central box
    nodes = [(5.95, 7.62), (6.55, 7.82), (7.15, 7.62), (6.25, 7.32), (6.85, 7.32)]
    edges = [(0, 1), (1, 2), (0, 3), (1, 3), (1, 4), (2, 4), (3, 4)]
    for i, j in edges:
        ax.plot([nodes[i][0], nodes[j][0]], [nodes[i][1], nodes[j][1]], color="#6E99C8", lw=1.2, zorder=4)
    for nx, ny in nodes:
        ax.add_patch(Circle((nx, ny), 0.085, fc="white", ec=blue, lw=1.4, zorder=5))

    ax.text(6.55, 6.72, "Qwen3.5-9B", fontsize=13.5, fontweight="bold", color=navy, ha="center", va="center", zorder=5)
    draw_rbox(ax, 6.55, 5.88, 3.55, 0.58, "#FFF6EE", amber, lw=1.4, radius=0.14, zorder=4)
    ax.text(6.55, 5.88, "Shared selection & scoring policy", fontsize=8.4, fontweight="bold", color=amber, ha="center", va="center", zorder=5)

    # Arrow Item Bank -> Qwen
    draw_arrow(ax, [(3.52, 6.65), (4.54, 6.65)], color=blue, lw=1.8)

    # Top loop: Select Next Item (ASK)
    draw_rbox(ax, 9.75, 8.62, 2.55, 1.18, "#F0F7F7", teal, lw=1.5, radius=0.15, zorder=3)
    ax.text(9.75, 8.86, "Select Next Item", fontsize=10.2, fontweight="bold", color=teal, ha="center", va="center", zorder=5)
    ax.text(9.75, 8.35, '{"action": "ASK"}', fontsize=8.6, family="monospace", color=navy, ha="center", va="center", zorder=5)
    draw_arrow(ax, [(7.55, 8.16), (8.40, 8.62)], color=teal, lw=1.8, rad=-0.16)

    # Top-right of loop: Replay Real Response
    draw_rbox(ax, 13.12, 8.62, 2.98, 1.18, "#F5F8FA", "#647B8F", lw=1.5, radius=0.15, zorder=3)
    ax.text(13.12, 8.86, "Replay Real Response", fontsize=9.6, fontweight="bold", color=navy, ha="center", va="center", zorder=5)
    ax.text(13.12, 8.35, "Extract $x_{it}$ from archival record", fontsize=8.1, color=slate, ha="center", va="center", zorder=5)
    draw_arrow(ax, [(11.08, 8.62), (11.56, 8.62)], color=teal, lw=1.8)

    # Bottom of loop: Observed History
    draw_rbox(ax, 11.40, 4.92, 3.25, 1.15, "#F0F7F7", teal, lw=1.5, radius=0.15, zorder=3)
    ax.text(11.40, 5.16, "Observed History $h_{it}$", fontsize=10.0, fontweight="bold", color=teal, ha="center", va="center", zorder=5)
    ax.text(11.40, 4.66, "Accumulated $(q_{i1}, x_{i1}), \\ldots, (q_{it}, x_{it})$", fontsize=8.4, color=slate, ha="center", va="center", zorder=5)

    # Curved arrows completing the sequential loop
    draw_arrow(ax, [(13.45, 7.98), (13.08, 4.95)], color=teal, lw=1.8, rad=-0.28)
    draw_arrow(ax, [(9.72, 4.92), (7.65, 5.14)], color=teal, lw=1.8, rad=-0.18)

    # Center horizontal STOP arrow -> Score Estimation
    draw_arrow(ax, [(8.54, 6.65), (14.65, 6.65)], color=navy, lw=2.0)
    draw_rbox(ax, 11.55, 7.05, 2.75, 0.48, "#E8F2F1", "#7AAFA8", lw=1.0, radius=0.12, zorder=4)
    ax.text(11.55, 7.05, 'Terminate ("STOP")', fontsize=9.2, fontweight="bold", color=teal, ha="center", va="center", zorder=5)
    ax.text(11.55, 6.28, "Fixed budget: $B = 10$ items", fontsize=8.9, color=slate, ha="center", va="center", zorder=5)

    # Right Box: Multidimensional Score Estimation
    draw_rbox(ax, 17.10, 6.72, 4.72, 3.25, "#F4F8FC", navy, lw=1.7, radius=0.20, zorder=3)
    ax.text(17.10, 7.95, "Original-Scale Score Estimation", fontsize=10.6, fontweight="bold", color=navy, ha="center", va="center", zorder=5)

    ax.text(15.00, 7.36, "DASS-42 (0-42): D, A, S", fontsize=9.2, fontweight="bold", color="#7A3156", ha="left", va="center", zorder=5)
    for k in range(3):
        fc_sq = "#913D67"
        ax.add_patch(Rectangle((15.35 + k * 0.56, 6.80), 0.36, 0.34, fc=fc_sq, ec=fc_sq, lw=1.0, zorder=5))
    for k in range(3, 5):
        ax.add_patch(Rectangle((15.35 + k * 0.56, 6.80), 0.36, 0.34, fc="white", ec="#9AA5B1", lw=1.0, ls="--", zorder=5))

    ax.plot([15.00, 19.20], [6.56, 6.56], color="#CBD5E0", lw=1.0, zorder=4)

    ax.text(15.00, 6.18, "IPIP-50 (0-40): EXT, EST, AGR, CSN, OPN", fontsize=8.6, fontweight="bold", color="#24578E", ha="left", va="center", zorder=5)
    for k in range(5):
        ax.add_patch(Rectangle((15.35 + k * 0.56, 5.56), 0.36, 0.34, fc="#2F6FAD", ec="#2F6FAD", lw=1.0, zorder=5))

    # Outer Panel b container
    draw_rbox(ax, 10.0, 1.92, 19.3, 3.42, "#FFFDFB", "#9C5221", lw=1.5, radius=0.22, zorder=1)
    ax.text(0.68, 3.32, "b   Trajectory-Level Reinforcement Learning (100-Step GRPO)", fontsize=12.2, fontweight="bold", color=navy, va="center")

    # Step b1: Group Trajectory Rollout
    draw_rbox(ax, 3.80, 1.42, 5.65, 1.94, "#FFF8F2", amber, lw=1.5, radius=0.18, zorder=3)
    ax.text(3.80, 2.08, "Sample 16 Trajectories per Respondent", fontsize=9.8, fontweight="bold", color=navy, ha="center", va="center", zorder=5)
    # Mini branching diagram
    ax.add_patch(Circle((1.85, 1.24), 0.11, fc="white", ec=navy, lw=1.6, zorder=5))
    for dy in (1.58, 1.24, 0.90):
        ax.plot([1.96, 2.55, 4.15], [1.24, dy, dy], color=navy, lw=1.3, zorder=4)
        for dx in (2.85, 3.45, 4.05):
            ax.add_patch(Circle((dx, dy), 0.075, fc="#EBF3FA", ec=blue, lw=1.3, zorder=5))
    ax.text(5.35, 1.24, "$G = 16$\nrollouts\n($T = 0.7$)", fontsize=8.5, color=slate, ha="center", va="center", zorder=5)

    # Step b2: Terminal Reward Computation
    draw_rbox(ax, 10.25, 1.42, 5.65, 1.94, "#FFF8F2", amber, lw=1.5, radius=0.18, zorder=3)
    ax.text(10.25, 2.08, "Compute Terminal Trajectory Reward", fontsize=9.8, fontweight="bold", color=navy, ha="center", va="center", zorder=5)
    ax.text(
        10.25,
        1.26,
        "Standardized Huber score-recovery error\n+ Cross-respondent Jaccard similarity penalty\n+ Invalid JSON action penalty",
        fontsize=8.6,
        color=slate,
        ha="center",
        va="center",
        linespacing=1.32,
        zorder=5,
    )

    # Step b3: Group-Relative Policy Update
    draw_rbox(ax, 16.55, 1.42, 5.35, 1.94, "#FFF8F2", amber, lw=1.5, radius=0.18, zorder=3)
    ax.text(16.55, 2.08, "Within-Group Advantage & Update", fontsize=9.8, fontweight="bold", color=navy, ha="center", va="center", zorder=5)
    ax.text(
        16.55,
        1.26,
        "Normalize $\\widehat{A}_g = (R_g - \\bar{R}) / (\\mathrm{sd}(R)+\\varepsilon)$\nClipped token ratio ($\\epsilon = 0.2$, no critic)\n+ KL divergence penalty ($\\beta = 0.001$)",
        fontsize=8.6,
        color=slate,
        ha="center",
        va="center",
        linespacing=1.32,
        zorder=5,
    )

    # Arrows between b1 -> b2 -> b3
    draw_arrow(ax, [(6.70, 1.42), (7.35, 1.42)], color=amber, lw=2.0)
    draw_arrow(ax, [(13.15, 1.42), (13.80, 1.42)], color=amber, lw=2.0)

    # Feedback routing from Panel b3 & Qwen <-> Rollouts
    ax.plot([16.55, 16.55, 6.55], [2.42, 2.82, 2.82], color=amber, lw=2.1, zorder=4)
    draw_arrow(ax, [(6.55, 2.82), (6.55, 5.14)], color=amber, lw=2.1)
    draw_arrow(ax, [(6.55, 2.82), (3.80, 2.82), (3.80, 2.43)], color=amber, lw=1.8)
    draw_rbox(ax, 13.45, 2.82, 3.65, 0.44, amber, amber, lw=1.0, radius=0.14, zorder=5)
    ax.text(13.45, 2.82, "End-to-end parameter update", fontsize=8.8, fontweight="bold", color="white", ha="center", va="center", zorder=6)

    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.01, top=0.99)
    fig.savefig(OUT_DIR / "brm_fig1_method_overview.pdf", bbox_inches="tight", pad_inches=0.08)
    fig.savefig(OUT_DIR / "brm_fig1_method_overview.png", dpi=300, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print("Saved Figure 1:", OUT_DIR / "brm_fig1_method_overview.pdf")


def build_figures2_and_3():
    """Reproduce Figure 2 (MSE comparison) and Figure 3 (Subscale signed error histograms) in English from Test1000 outputs."""
    test_grpo_root = ROOT / "outputs/test1000_grpo_steps100_20261121"
    test_paper_root = ROOT / "outputs/test1000_paper_20261120"
    test_mirt_root = ROOT / "outputs/test1000_mirt_20261123"

    runs = {
        "dass42": ("DASS-42 (N = 1,000)", 42),
        "ipip50_100k": ("IPIP-50 (N = 1,000)", 40),
    }
    methods = [
        ("random_ridge", "Random + Ridge"),
        ("irt", "Unidim. PCM (end-to-end)"),
        ("random_ridge_prorate", "Random + Mean extrapolation"),
        ("random_ridge_train_mean_impute", "Random + Train-mean imputation"),
        ("random_mirt", "Random + Multidim. PCM"),
        ("mirt", "Multidim. PCM (end-to-end)"),
        ("random9_random_scoring", "Random + SFT-R"),
        ("teacher9_random9", "SFT-T selection + SFT-R scoring"),
        ("teacher9", "SFT-T (end-to-end)"),
        ("grpo", "GRPO (end-to-end)"),
    ]
    colors = ["#949da5"] * 4 + ["#cc9e72", "#ac6b39", "#4c78a8", "#59a14f", "#986b93", "#167c78"]

    fig2, axes = plt.subplots(1, 2, figsize=(10.6, 4.9), sharey=True, constrained_layout=True)
    fig3 = plt.figure(figsize=(12.4, 6.6), constrained_layout=True)
    panels = fig3.subfigures(2, 1)

    for index, (dataset, (panel_title, maximum)) in enumerate(runs.items()):
        grpo_folder = test_grpo_root / dataset
        source = grpo_folder / "grpo/rows_seed11_budget10_private.json"
        report = json.loads((grpo_folder / "comparison.json").read_text())
        assert report["split"] == "test" and report["n"] == 1000 and report["checkpoint_step"] == 100
        expected = report["candidate"]

        baseline = json.loads((test_paper_root / dataset / "paper_metrics.json").read_text())
        assert baseline["test_ids_sha256"] == report["test_ids_sha256"]
        results = {**baseline["results"], **report["table5"]}
        scores = {cond: row["MSE"] for cond, row in results.items()}

        mirt_folder = test_mirt_root / dataset
        mirt = json.loads((mirt_folder / "summary.json").read_text())
        calibration = json.loads((mirt_folder / "calibration.json").read_text())
        assert mirt["split"] == "test" and mirt["n"] == 1000 and mirt["budget"] == 10
        assert calibration["test_ids_sha256"] == report["test_ids_sha256"]
        np.testing.assert_allclose(mirt["results"]["grpo"]["MSE"], expected["MSE"], rtol=0, atol=1e-10)
        scores.update({key: mirt["results"][key]["MSE"] for key in ("random_mirt", "mirt")})

        rows = json.loads(source.read_text())
        dims = DIMENSIONS[dataset]
        errors = np.array([
            [r["prediction_normalized"][d] * maximum - r["gold_raw_private"][d] for d in dims]
            for r in rows
        ])
        mse = float(np.mean(errors ** 2))
        np.testing.assert_allclose(mse, expected["MSE"], rtol=0, atol=1e-10)
        scores["grpo"] = mse
        print(f"{dataset}: verified GRPO MSE = {mse:.3f}, mean signed errors = {errors.mean(axis=0).round(3)}")

        # Figure 2 subplot
        ax = axes[index]
        values = [scores[key] for key, _ in methods]
        bars = ax.barh(range(len(values)), values, color=colors, height=0.72)
        ax.set(
            yticks=range(len(values)),
            yticklabels=[label for _, label in methods],
            ylim=(len(values) - 0.4, -0.6),
            xlim=(0, max(values) * 1.19),
            xlabel="Mean squared error (squared scale points)",
        )
        ax.set_title(panel_title, fontsize=11.5, fontweight="bold")
        ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)

        # Figure 3 subfigure
        panel = panels[index]
        panel.suptitle(panel_title, fontsize=12.5, fontweight="bold")
        dim_axes = panel.subplots(1, len(dims), sharey=True)
        bound = int(np.ceil(np.abs(errors).max() / 5) * 5)
        edges = np.arange(-bound - 0.5, bound + 1, 1)
        for j, (axis, dim_name) in enumerate(zip(dim_axes, dims.values())):
            counts, _ = np.histogram(errors[:, j], bins=edges)
            assert counts.sum() == len(rows)
            axis.bar(edges[:-1] + 0.5, counts / len(rows), width=0.90, color="#467faa")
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
    print("Saved Figure 2:", OUT_DIR / "brm_fig2_mse_comparison.pdf")
    print("Saved Figure 3:", OUT_DIR / "brm_fig3_signed_errors.pdf")


if __name__ == "__main__":
    build_figure1()
    build_figures2_and_3()
