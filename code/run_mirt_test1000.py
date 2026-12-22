"""Evaluate correlated PCM on the paper's fixed and adaptive Test1000 comparisons."""

import argparse
from collections import Counter
import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from run_test1000 import CACHED_TABLES, METRIC_KEYS, ROOT, SEEDS, metrics, read, rows_path, test_ids, write


PAPER_RESULTS = ROOT / "outputs/test1000_paper_20261120"
CURRENT_GRPO = ROOT / "outputs/test1000_grpo_steps100_20261121"
ALIGNED_TRAIN = ROOT / "outputs/aligned_random10_20261117"
BUDGET = 10
FIXED = "random_mirt"
ADAPTIVE = "mirt"
TABLES = {"3": (*CACHED_TABLES["3"], FIXED), "5": (*CACHED_TABLES["5"], ADAPTIVE)}
LABELS = {
    "original9_random_scoring": "原始9B", "random_ridge": "Random＋Ridge",
    "random_irt": "分维度单维PCM评分", "random_ridge_prorate": "Random＋已答均分外推",
    "random_ridge_train_mean_impute": "Random＋训练均值补齐",
    "random9_random_scoring": "SFT-R评分", "irt": "分维度单维PCM自主选题并评分",
    "original9": "原始9B自主选题并评分", "original27": "原始27B自主选题并评分",
    "teacher9_random9": "SFT-T选题＋SFT-R评分", "teacher9": "SFT-T自主选题并评分",
    "grpo": "GRPO自主选题并评分（100步）",
    FIXED: "多维PCM评分", ADAPTIVE: "多维PCM自主选题并评分",
}


def ordered_rows(path, ids, ds):
    records = read(path)
    by_id = {row["respondent_hash"]: row for row in records}
    assert len(by_id) == len(records) == len(ids) and by_id.keys() == set(ids), path
    ordered = [by_id[rid] for rid in ids]
    assert all(row["gold_raw_private"] == ds.scores_private[rid] for row, rid in zip(ordered, ids)), path
    return ordered


def training_matrix(path, ds, item_index, item_value):
    train = set(ds.splits["train"])
    used, observed = set(), []
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for line in stream:
            digest.update(line)
            record = json.loads(line)
            rid, history = record["id"], record["history"]
            assert rid in train and rid not in used and len(history) == BUDGET
            row = np.full(len(item_index), -1, dtype=np.int8)
            for answer in history:
                item, value = answer["item_id"], answer["response"]
                j = item_index[item]
                assert row[j] == -1 and value == ds.responses_private[rid][item]
                row[j] = item_value(item, value)
            used.add(rid)
            observed.append(row)
    return np.stack(observed), digest.hexdigest()


def replay(model, ds, ids, item_ids, item_value, batch_size, fixed=None):
    """Only reveal the response after recording the item selected for this turn."""
    estimates, asked = [], []
    for start in range(0, len(ids), batch_size):
        chunk = ids[start:start+batch_size]
        people = np.arange(len(chunk))
        seen = np.full((len(chunk), len(item_ids)), -1, dtype=np.int8)
        log_weights = np.zeros((len(chunk), len(model.mean)))
        choices = []
        for turn in range(BUDGET):
            if fixed is None:
                gains = model.selection_gains(seen, model.normalize(log_weights))
                selected = gains.argmax(axis=1)
            else:
                selected = fixed[start:start+len(chunk), turn]
            assert (seen[people, selected] < 0).all()
            items = [item_ids[j] for j in selected]
            values = np.array([item_value(item, ds.responses_private[rid][item])
                               for item, rid in zip(items, chunk)])
            seen[people, selected] = values
            log_weights += model.log_likelihood[selected, values]
            choices.append(selected)
        estimates.append(model.score(seen, model.normalize(log_weights)))
        asked.append(np.stack(choices, axis=1))
    return np.concatenate(estimates), np.concatenate(asked)


def summarize(out, preds, gold, coverage, paper):
    points = {name: metrics(gold, prediction) for name, prediction in preds.items()}
    results = {name: dict(zip(METRIC_KEYS, (float(v) if np.isfinite(v) else None for v in point)))
               for name, point in points.items()}
    for name, expected in paper.items():
        np.testing.assert_allclose(points[name], [np.nan if expected[k] is None else expected[k] for k in METRIC_KEYS],
                                   rtol=0, atol=1e-9, err_msg=name)

    pairs = [(table, methods[-1], base) for table, methods in TABLES.items() for base in methods[:-1]]
    replicates = {(table, base): [] for table, _, base in pairs}
    rng = np.random.default_rng(2026)
    for _ in range(50):
        indices = rng.integers(gold.shape[-1], size=(100, gold.shape[-1]))
        gold_batch = gold[:, indices].transpose(1, 0, 2)
        boot = {name: metrics(gold_batch, np.take(values, indices, axis=2).transpose(0, 2, 1, 3))
                for name, values in preds.items()}
        for table, new, base in pairs:
            replicates[table, base].append(boot[new]-boot[base])
    comparisons = {table: {} for table in TABLES}
    for table, new, base in pairs:
        samples = np.concatenate(replicates[table, base])
        comparisons[table][base] = {
            key: dict(delta=float(points[new][j]-points[base][j]),
                      CI95=np.quantile(samples[:, j], [0.025, 0.975]).tolist())
            for j, key in enumerate(METRIC_KEYS) if np.isfinite(points[base][j])
        }
    write(out / "summary.json", dict(split="test", n=gold.shape[-1], budget=BUDGET, seeds=SEEDS,
                                    tables=TABLES, results=results, coverage=coverage,
                                    bootstrap=dict(seed=2026, replicates=5000, unit="paired respondent"),
                                    mirt_minus_baseline=comparisons))
    with (out / "table_comparison.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=["table", "condition", "method", *METRIC_KEYS])
        writer.writeheader()
        for table, names in TABLES.items():
            for name in names:
                writer.writerow(dict(table=table, condition=name, method=LABELS[name], **results[name]))
    for name in (FIXED, ADAPTIVE):
        print(name, results[name], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("dass42", "ipip50_100k"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--points", type=int, default=16384)
    parser.add_argument("--batch-size", type=int, default=80)
    args = parser.parse_args()
    if args.points < 1 or args.batch_size < 1:
        parser.error("positive --points and --batch-size required")
    os.environ["GENCAT_DATASET"] = "ipip50" if args.dataset == "ipip50_100k" else "dass42"
    from gencat.data import Dataset, DIMS, GROUPS, ITEM_IDS, SCORE_MAX, item_value
    from gencat.multidimensional_irt import CorrelatedPCM, fit_correlated_prior

    out = args.out / args.dataset
    base = PAPER_RESULTS / args.dataset
    grpo = CURRENT_GRPO / args.dataset
    aligned = ALIGNED_TRAIN / args.dataset
    ds = Dataset(ROOT / "data/processed" / args.dataset)
    ids = test_ids(ds)
    cohort_hash = hashlib.sha256("\n".join(ids).encode()).hexdigest()
    paper = read(base / "paper_metrics.json")
    checkpoint = read(grpo / "comparison.json")
    assert paper["budget"] == BUDGET and tuple(paper["seeds"]) == SEEDS
    assert checkpoint["checkpoint_step"] == 100
    for report in (paper, checkpoint):
        assert report["split"] == "test" and report["test_ids_sha256"] == cohort_hash

    dimension_by_item = {f"Q{i:03}": j for j, dim in enumerate(DIMS) for i in GROUPS[dim]}
    item_dimensions = np.array([dimension_by_item[q] for q in ITEM_IDS])
    item_index = {q: j for j, q in enumerate(ITEM_IDS)}
    print("Calibrating latent correlations on aligned training responses", flush=True)
    train, train_hash = training_matrix(aligned / "shared_training_records_private.jsonl", ds, item_index, item_value)
    audit = read(ROOT / "reports/aligned_random10_20261117" / args.dataset / "training_alignment.json")
    assert train_hash == audit["shared_records_sha256"] and len(train) == audit["effective_train_n"]
    pcm = dict(np.load(aligned / "irt_model.npz"))
    correlation, pairs, shrinkage = fit_correlated_prior(train, item_dimensions, pcm)
    write(out / "calibration.json", dict(dimensions=DIMS, training_records=len(train), training_sha256=train_hash,
                                        test_ids_sha256=cohort_hash, pairwise=pairs, shrinkage=shrinkage,
                                        latent_correlation=correlation.tolist(), integration_points=args.points,
                                        integration_seed=2026, integration_rule="shifted Halton; Gaussian prior",
                                        selection="maximize expected reduction in mean squared raw total score error",
                                        thresholds_source=str(aligned / "irt_model.npz")))
    np.savez(out / "mirt_model.npz", intercepts=pcm["intercepts"], correlation=correlation,
             item_dimensions=item_dimensions, points=args.points, seed=2026)
    model = CorrelatedPCM(pcm["intercepts"], item_dimensions, correlation, args.points, 2026)
    gold = np.array([[ds.scores_private[rid][d] for rid in ids] for d in DIMS])
    preds, coverage, matched_histories = {}, {}, {}

    for seed in SEEDS:
        rows = ordered_rows(rows_path(base / "random_irt", seed), ids, ds)
        matched_histories[seed] = [row["selected_items"] for row in rows]
    for name, seeds in ((FIXED, SEEDS), (ADAPTIVE, (11,))):
        estimate_by_run, coverage_by_run = [], []
        for seed in seeds:
            fixed = None
            if name == FIXED:
                fixed = np.array([[item_index[q] for q in items] for items in matched_histories[seed]])
            print(f"Evaluating {name} seed {seed}", flush=True)
            scores, selected = replay(model, ds, ids, ITEM_IDS, item_value, args.batch_size, fixed=fixed)
            raw_rows, counts = [], []
            for rid, scores_row, item_rows in zip(ids, scores, selected):
                items = [ITEM_IDS[j] for j in item_rows]
                counts.append(Counter(item_dimensions[item_rows]))
                raw_rows.append(dict(respondent_hash=rid, gold_raw_private=ds.scores_private[rid],
                                     prediction_normalized=dict(zip(DIMS, (scores_row/SCORE_MAX).tolist())),
                                     selected_items=items, questions_asked=len(items), failed=False))
            score_matrix = np.array([[row["prediction_normalized"][dim]*SCORE_MAX for row in raw_rows]
                                     for dim in DIMS])
            assert np.isfinite(score_matrix).all() and ((score_matrix >= 0) & (score_matrix <= SCORE_MAX)).all()
            write(rows_path(out / name, seed), raw_rows)
            estimate_by_run.append(score_matrix)
            per_dim = np.array([[row[j] for j in range(len(DIMS))] for row in counts])
            coverage_by_run.append(dict(seed=seed, missing_any_dimension=float((per_dim == 0).any(axis=1).mean()),
                                        mean_selected_by_dimension=dict(zip(DIMS, per_dim.mean(axis=0).tolist()))))
        preds[name] = np.array(estimate_by_run)
        coverage[name] = coverage_by_run

    print("Auditing cached paper comparators and estimating paired intervals", flush=True)
    for name in dict.fromkeys((*CACHED_TABLES["3"], *CACHED_TABLES["5"])):
        paths = [rows_path(base / name, seed) for seed in (SEEDS if name in CACHED_TABLES["3"] else (11,))]
        if name == "teacher9_random9":
            paths = [base / name / "rows_private.json"]
        elif name == "grpo":
            paths = [rows_path(grpo / "grpo")]
        values = []
        for path in paths:
            rows = ordered_rows(path, ids, ds)
            if name == "random_ridge":
                seed = SEEDS[len(values)]
                for row, items in zip(rows, matched_histories[seed]):
                    history = row["trajectory"][-1]["model_observation"]["history"]
                    assert [entry["item_id"] for entry in history] == items
                    assert all(entry["response"] == ds.responses_private[row["respondent_hash"]][entry["item_id"]]
                               for entry in history)
            values.append([[row["prediction_normalized"][dim]*SCORE_MAX for row in rows] for dim in DIMS])
        preds[name] = np.array(values)
    summarize(out, preds, gold, coverage, {**paper["results"], "grpo": checkpoint["candidate"]})


if __name__ == "__main__":
    main()
