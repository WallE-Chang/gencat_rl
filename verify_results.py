"""Zero-dependency Python standard-library verification script reproducing key Table 5 & Table 6 metrics."""
import csv
import math
from pathlib import Path

BASE = Path(__file__).resolve().parent / "anonymized_test1000_predictions"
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
    return {
        "MSE": sq_sum / d_cnt,
        "macro_RMSE": sum(rmses) / d_cnt,
        "MAE": abs_sum / d_cnt,
        "macro_r": sum(rs) / d_cnt,
        "macro_CCC": sum(cccs) / d_cnt,
        "dim_r": dict(zip(dims, rs)),
        "dim_CCC": dict(zip(dims, cccs)),
    }

def main():
    for ds, dims in SPECS.items():
        print(f"=== {ds.upper()} (N = 1,000) ===")
        for model in ["grpo_end2end", "mpcm_end2end", "sft_t_end2end"]:
            p = BASE / f"{ds}_{model}.csv"
            if not p.exists():
                continue
            g, pr = load_csv(p, dims)
            m = compute_metrics(g, pr, dims)
            print(
                f"  {model:15s} | MSE={m['MSE']:.3f}  macro_RMSE={m['macro_RMSE']:.3f}  "
                f"MAE={m['MAE']:.3f}  macro_r={m['macro_r']:.3f}  macro_CCC={m['macro_CCC']:.3f}"
            )
            if model == "grpo_end2end":
                for d in dims:
                    print(f"    - {d:3s}: r={m['dim_r'][d]:.3f}, CCC={m['dim_CCC'][d]:.3f}")

if __name__ == "__main__":
    main()
