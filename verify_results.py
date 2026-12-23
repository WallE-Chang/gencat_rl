"""Zero-dependency Python standard-library verification script reproducing Tables 3, 4, 5, and 6.

Run from the repository root:
    python3 verify_results.py
"""
from pathlib import Path
import csv
import math
import random

BASE = Path(__file__).resolve().parent / "results/anonymized_test1000_predictions"
SPECS = {
    "dass42": ["D", "A", "S"],
    "ipip50_100k": ["EXT", "EST", "AGR", "CSN", "OPN"],
}


def load_csv(path: Path, dims: list[str]):
    gold, pred = [], []
    with path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            gold.append([float(row[f"gold_{d}"]) for d in dims])
            pred.append([float(row[f"pred_{d}"]) for d in dims])
    return gold, pred


def compute_metrics(gold, pred, dims):
    n, d_cnt = len(gold), len(dims)
    sq_sum = abs_sum = 0.0
    rmses, rs, cccs = [], [], []
    for j in range(d_cnt):
        y = [gold[i][j] for i in range(n)]
        x = [pred[i][j] for i in range(n)]
        mse_j = sum((x[i] - y[i]) ** 2 for i in range(n)) / n
        mae_j = sum(abs(x[i] - y[i]) for i in range(n)) / n
        sq_sum += mse_j
        abs_sum += mae_j
        rmses.append(math.sqrt(mse_j))
        mx, my = sum(x) / n, sum(y) / n
        vx = sum((v - mx) ** 2 for v in x) / n
        vy = sum((v - my) ** 2 for v in y) / n
        cov = sum((x[i] - mx) * (y[i] - my) for i in range(n)) / n
        r_j = cov / math.sqrt(vx * vy) if vx > 0 and vy > 0 else float("nan")
        ccc_j = (2 * cov) / (vx + vy + (mx - my) ** 2)
        rs.append(r_j)
        cccs.append(ccc_j)
    macro_r = float("nan") if any(math.isnan(v) for v in rs) else sum(rs) / d_cnt
    return {
        "MSE": sq_sum / d_cnt,
        "macro_RMSE": sum(rmses) / d_cnt,
        "MAE": abs_sum / d_cnt,
        "macro_r": macro_r,
        "macro_CCC": sum(cccs) / d_cnt,
        "dim_r": dict(zip(dims, rs)),
        "dim_CCC": dict(zip(dims, cccs)),
    }


def eval_condition(ds: str, name: str, dims: list[str], multi_seed: bool):
    folder = BASE / ds
    if not multi_seed:
        g, p = load_csv(folder / f"{name}.csv", dims)
        return compute_metrics(g, p, dims)
    runs = [compute_metrics(*load_csv(folder / f"{name}_seed{s}.csv", dims), dims) for s in (11, 22, 33)]
    out = {}
    for k in ("MSE", "macro_RMSE", "MAE", "macro_r", "macro_CCC"):
        vals = [r[k] for r in runs]
        out[k] = float("nan") if any(math.isnan(v) for v in vals) else sum(vals) / len(vals)
    return out


def fmt(v: float) -> str:
    return "  --- " if math.isnan(v) else f"{v:6.3f}"


def main():
    table3 = [
        ("original9_random_scoring", "Base 9B (zero-shot)", True),
        ("random_ridge", "Ridge regression", True),
        ("random_irt", "Unidimensional PCM", True),
        ("random_mirt", "Multidimensional PCM", True),
        ("random_ridge_prorate", "Answered-mean extrapolation", True),
        ("random_ridge_train_mean_impute", "Training-mean imputation", True),
        ("random9_random_scoring", "SFT-R", True),
    ]
    table5 = [
        ("random_ridge", "Random + Ridge", True),
        ("irt", "Unidimensional PCM (end-to-end)", False),
        ("mirt", "Multidimensional PCM (end-to-end)", False),
        ("random_ridge_prorate", "Random + Mean extrapolation", True),
        ("random_ridge_train_mean_impute", "Random + Train-mean imputation", True),
        ("original9", "Base 9B (end-to-end)", False),
        ("original27", "Base 27B (end-to-end)", False),
        ("teacher9_random9", "SFT-T selection + SFT-R scoring", False),
        ("teacher9", "SFT-T (end-to-end)", False),
        ("grpo_step100", "GRPO (end-to-end, step 100)", False),
    ]

    for ds, dims in SPECS.items():
        print(f"\n================ {ds.upper()} (Held-out Test N = 1,000) ================")
        print("\n--- Table 3: Identical Random 10-Item Histories ---")
        print(f"{'Method':35s} | {'MSE':>7s} {'mRMSE':>7s} {'MAE':>7s} {'macro_r':>7s} {'macro_CCC':>9s}")
        for key, label, multi in table3:
            m = eval_condition(ds, key, dims, multi)
            print(f"{label:35s} | {m['MSE']:7.3f} {m['macro_RMSE']:7.3f} {m['MAE']:7.3f} {fmt(m['macro_r']):>7s} {m['macro_CCC']:9.3f}")

        m_rand = eval_condition(ds, "random9_random_scoring", dims, True)
        m_sel = eval_condition(ds, "teacher9_random9", dims, False)
        rel = (m_rand["MSE"] - m_sel["MSE"]) / m_rand["MSE"] * 100.0
        print(f"\n--- Table 4: Fixed SFT-R Scorer (Random -> SFT-T Selection) ---")
        print(f"  MSE: {m_rand['MSE']:.3f} -> {m_sel['MSE']:.3f} ({rel:.1f}% reduction) | macro_CCC: {m_rand['macro_CCC']:.3f} -> {m_sel['macro_CCC']:.3f}")

        print("\n--- Table 5: End-to-End 10-Item Adaptive Systems ---")
        print(f"{'System':35s} | {'MSE':>7s} {'mRMSE':>7s} {'MAE':>7s} {'macro_r':>7s} {'macro_CCC':>9s}")
        for key, label, multi in table5:
            m = eval_condition(ds, key, dims, multi)
            print(f"{label:35s} | {m['MSE']:7.3f} {m['macro_RMSE']:7.3f} {m['MAE']:7.3f} {fmt(m['macro_r']):>7s} {m['macro_CCC']:9.3f}")

        m_grpo = eval_condition(ds, "grpo_step100", dims, False)
        print("\n--- Table 6: Subscale-Level Agreement (10-Item GRPO) ---")
        for d in dims:
            print(f"  {d:4s} | Pearson r = {m_grpo['dim_r'][d]:.3f} | Lin's CCC = {m_grpo['dim_CCC'][d]:.3f}")


if __name__ == "__main__":
    main()
