"""Recompute the dimension-level statistics in Table 6 from saved predictions."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DIMENSIONS = {
    "dass42": {"D": "抑郁", "A": "焦虑", "S": "压力"},
    "ipip50_100k": {"EXT": "外向性", "EST": "情绪稳定性", "AGR": "宜人性",
                     "CSN": "尽责性", "OPN": "开放性"},
}


def agreement(reference, prediction):
    centered_ref = reference - reference.mean(axis=-1, keepdims=True)
    centered_pred = prediction - prediction.mean(axis=-1, keepdims=True)
    covariance = (centered_ref * centered_pred).mean(axis=-1)
    pearson = covariance / (prediction.std(axis=-1) * reference.std(axis=-1))
    bias = (prediction - reference).mean(axis=-1)
    ccc = 2 * covariance / (prediction.var(axis=-1) + reference.var(axis=-1) + bias**2)
    return np.stack([pearson, ccc], axis=-1)


def table_rows(dataset, dimensions, source=None, expected_mse=None, *, split="val"):
    folder = ROOT / "data/processed" / dataset
    items = json.loads((folder / "items_public.json").read_text())
    responses = json.loads((folder / "responses_private.json").read_text())
    expected_ids = json.loads((folder / "splits.json").read_text())[split][:1000]
    if source is None:
        source = ROOT / "outputs/val1000_20261116" / dataset / "teacher9/rows_seed11_budget10_private.json"
    rows = json.loads(source.read_text())
    ids = [row["respondent_hash"] for row in rows]
    assert len(rows) == len(set(ids)) == 1000 and set(ids) == set(expected_ids)
    assert all(not row["failed"] and row["questions_asked"] == 10 for row in rows)
    scale = "DASS-42" if dataset == "dass42" else "IPIP-50"
    errors = []
    for dim, name in dimensions.items():
        columns = []
        maximum = 0
        for item in items:
            if item["dimension"] != dim:
                continue
            raw = np.array([responses[rid][item["item_id"]] for rid in ids])
            lo, hi = min(item["valid_responses"]), max(item["valid_responses"])
            assert np.all((lo <= raw) & (raw <= hi))
            columns.append(hi - raw if item["reverse"] else raw - lo)
            maximum += hi - lo
        scores = np.column_stack(columns)
        reference = scores.sum(axis=1)
        np.testing.assert_array_equal(reference, [row["gold_raw_private"][dim] for row in rows])
        prediction = maximum * np.array([row["prediction_normalized"][dim] for row in rows])
        errors.append(prediction - reference)
        k = scores.shape[1]
        alpha = k / (k - 1) * (1 - scores.var(axis=0).sum() / reference.var())
        estimate = agreement(reference, prediction)
        rng = np.random.default_rng(2026)
        samples = []
        for _ in range(50):
            indices = rng.integers(len(rows), size=(100, len(rows)))
            samples.append(agreement(reference[indices], prediction[indices]))
        lower, upper = np.quantile(np.concatenate(samples), [.025, .975], axis=0)
        intervals = [f"{v:.3f} [{l:.3f}, {u:.3f}]" for v, l, u in zip(estimate, lower, upper)]
        print(" | ".join(["| " + scale, name, f"{alpha:.3f}", *intervals]) + " |")
    if expected_mse is None:
        summary = ROOT / "reports/aligned_random10_20261117" / dataset / "summary.json"
        expected_mse = next(row["MSE"] for row in json.loads(summary.read_text())["results"]
                    if row["condition"] == "teacher9")
    np.testing.assert_allclose(np.mean(np.square(errors)), expected_mse, atol=1e-10, rtol=0)


if __name__ == "__main__":
    for dataset, dimensions in DIMENSIONS.items():
        table_rows(dataset, dimensions)
