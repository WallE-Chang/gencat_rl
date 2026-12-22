"""Recompute the manuscript's Test1000 results with frozen models and baselines."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from datetime import datetime
import resource

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (11, 22, 33)
DATASETS = ('dass42', 'ipip50_100k')
TEST_SIZE = 1000
METRIC_KEYS = ('MSE', 'macro_RMSE', 'MAE', 'macro_r', 'macro_CCC')
CACHED_TABLES = {
    '3': ('original9_random_scoring', 'random_ridge', 'random_irt', 'random_ridge_prorate',
          'random_ridge_train_mean_impute', 'random9_random_scoring'),
    '4': ('random9_random_scoring', 'teacher9_random9'),
    '5': ('random_ridge', 'irt', 'random_ridge_prorate', 'random_ridge_train_mean_impute',
          'original9', 'original27', 'teacher9_random9', 'teacher9', 'grpo'),
}


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')


def rows_path(folder, seed=11):
    return folder / f'rows_seed{seed}_budget10_private.json'


def test_ids(ds):
    ids = ds.splits['test'][:TEST_SIZE]
    assert len(ids) == len(set(ids)) == TEST_SIZE
    assert set(ids).isdisjoint(ds.splits['train'])
    assert set(ids).isdisjoint(ds.splits['val'])
    return ids


def metrics(ref, estimates):
    from manuscript.psychometric_scores import agreement

    delta = estimates - ref
    with np.errstate(invalid='ignore', divide='ignore'):
        coefficients = agreement(ref, estimates)
    # Each seed has equal weight after computing its metrics separately.
    return np.stack([
        (delta**2).mean(axis=(-2, -1)).mean(axis=0),
        np.sqrt((delta**2).mean(axis=-1)).mean(axis=(0, -1)),
        np.abs(delta).mean(axis=(-2, -1)).mean(axis=0),
        coefficients[..., 0].mean(axis=(0, -1)),
        coefficients[..., 1].mean(axis=(0, -1)),
    ], axis=-1)


def frozen_baselines(ds, ds_key, out):
    from gencat.agents import RandomPredictor
    from gencat.evaluation import collect
    from gencat.irt import IRTPolicy
    from gencat.irt_scoring import score_history
    from gencat.rule_scoring import estimate_scores

    models = ROOT/'outputs/aligned_random10_20261117'/ds_key
    ids = test_ids(ds)
    weights = np.load(models/'ridge.npz')['weights']
    means = read(models/'item_means.json')
    pcm = dict(np.load(models/'irt_model.npz'))
    names = ('random_irt', 'random_ridge_prorate', 'random_ridge_train_mean_impute')
    for seed in SEEDS:
        path = rows_path(out/'random_ridge', seed)
        if all(rows_path(out/name, seed).is_file() for name in ('random_ridge', *names)):
            continue
        random = RandomPredictor(weights, seed, 10)
        # Keep the public states in the cached history for the matched LLM scorers.
        random_rows = [collect(ds, rid, random) for rid in ids]
        write(path, random_rows)
        derived = {name: [] for name in names}
        for row in random_rows:
            history = row['trajectory'][-1]['model_observation']['history']
            assert len(history) == 10 and not row['failed']
            answers = {h['item_id']: h['response'] for h in history}
            predictions = (score_history(pcm, history, 'posterior_mean')[0],
                           estimate_scores(answers, means, 'prorate')[0],
                           estimate_scores(answers, means, 'train_mean_impute')[0])
            for name, prediction in zip(names, predictions):
                derived[name].append(dict(
                    respondent_hash=row['respondent_hash'], gold_raw_private=row['gold_raw_private'],
                    prediction_normalized=prediction, questions_asked=10,
                    selected_items=list(answers), failed=False))
        for name, records in derived.items():
            write(rows_path(out/name, seed), records)
    path = rows_path(out/'irt')
    if not path.is_file():
        policy = IRTPolicy(pcm, 10)
        write(path, [collect(ds, rid, policy) for rid in ids])


def summarize(ds, out):
    from gencat.data import DIMS, GROUPS, SCORE_MAX, item_value
    from manuscript.psychometric_scores import agreement

    ids = test_ids(ds)
    gold = np.array([[ds.scores_private[rid][dim] for rid in ids] for dim in DIMS])
    preds, overview = {}, {}
    random_based = set(CACHED_TABLES['3'])

    keys = METRIC_KEYS
    for condition in dict.fromkeys(sum(CACHED_TABLES.values(), ())):
        paths = [rows_path(out/condition, seed) for seed in (SEEDS if condition in random_based else (11,))]
        if condition == 'teacher9_random9':
            paths = [out/condition/'rows_private.json']
        values, lengths, failed = [], [], []
        for path in paths:
            records = read(path)
            by_id = {row['respondent_hash']: row for row in records}
            assert len(by_id) == len(records) == len(ids) and by_id.keys() == set(ids), path
            ordered = [by_id[rid] for rid in ids]
            assert all(r['gold_raw_private'] == ds.scores_private[rid] for r, rid in zip(ordered, ids))
            values.append([[r['prediction_normalized'][dim]*SCORE_MAX for r in ordered] for dim in DIMS])
            lengths.extend(r['questions_asked'] for r in ordered)
            failed.extend(r['failed'] for r in ordered)
        preds[condition] = np.array(values)
        score = metrics(gold, preds[condition])
        overview[condition] = dict(zip(keys, (float(x) if np.isfinite(x) else None for x in score)),
                                   n=len(ids), runs=len(paths), ATL=float(np.mean(lengths)),
                                   failed_rate=float(np.mean(failed)))

    pairs = [
        *(('random9_random_scoring', name) for name in CACHED_TABLES['3'] if name != 'random9_random_scoring'),
        ('teacher9_random9', 'random9_random_scoring'),
        *(('teacher9', name) for name in CACHED_TABLES['5'] if name not in ('teacher9', 'grpo')),
        *(('grpo', name) for name in CACHED_TABLES['5'] if name != 'grpo'),
    ]
    rng = np.random.default_rng(2026)
    paired = {f'{left}_minus_{right}': [] for left, right in pairs}
    dimensional = []
    for _ in range(50):
        indices = rng.integers(len(ids), size=(100, len(ids)))
        batch = {name: metrics(gold[:, indices].transpose(1, 0, 2),
                                np.take(values, indices, axis=2).transpose(0, 2, 1, 3))
                 for name, values in preds.items()}
        for left, right in pairs:
            paired[f'{left}_minus_{right}'].append(batch[left]-batch[right])
        dimensional.append(agreement(gold[:, indices], preds['grpo'][0][:, indices]))
    comparisons = {}
    for left, right in pairs:
        name = f'{left}_minus_{right}'
        ci = np.quantile(np.concatenate(paired[name]), [.025, .975], axis=0)
        comparisons[name] = {
            k: dict(delta=overview[left][k]-overview[right][k], CI95=ci[:, i].tolist())
            for i, k in enumerate(keys) if overview[left][k] is not None and overview[right][k] is not None
        }

    ci = np.quantile(np.concatenate(dimensional, axis=1), [.025, .975], axis=1)
    grpo = preds['grpo'][0]
    coefficients = agreement(gold, grpo)
    dimensions = {}
    for i, dim in enumerate(DIMS):
        items = [f'Q{j:03}' for j in GROUPS[dim]]
        response = np.array([[item_value(q, ds.responses_private[rid][q]) for q in items] for rid in ids])
        np.testing.assert_array_equal(response.sum(axis=1), gold[i])
        alpha = len(items)/(len(items)-1)*(1-response.var(axis=0).sum()/gold[i].var())
        dimensions[dim] = dict(alpha=float(alpha), r=float(coefficients[i, 0]), r_CI95=ci[:, i, 0].tolist(),
                               CCC=float(coefficients[i, 1]), CCC_CI95=ci[:, i, 1].tolist(),
                               mean_signed_error=float((grpo[i]-gold[i]).mean()))
    group = {f'Q{q:03}': dim for dim, items in GROUPS.items() for q in items}
    coverage = []
    for seed in SEEDS:
        counts = []
        for row in read(rows_path(out/'random_ridge', seed)):
            history = row['trajectory'][-1]['model_observation']['history']
            count = Counter(group[item['item_id']] for item in history)
            counts.append([count[dim] for dim in DIMS])
        counts = np.array(counts)
        coverage.append(dict(seed=seed, missing_any_dimension=float((counts == 0).any(axis=1).mean()),
                             missing_by_dimension=dict(zip(DIMS, (counts == 0).mean(axis=0).tolist()))))
    write(out/'paper_metrics.json', dict(
        split='test', n=len(ids), budget=10, seeds=list(SEEDS), dataset_sha256=ds.manifest['sha256'],
        test_ids_sha256=hashlib.sha256('\n'.join(ids).encode()).hexdigest(),
        bootstrap=dict(replicates=5000, seed=2026, unit='paired respondent'), results=overview,
        paired_comparisons=comparisons, random_coverage=coverage,
        table6_grpo_by_dimension=dimensions, paper_tables=CACHED_TABLES))
    with (out/'paper_tables.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=['table', 'condition', *overview['grpo']])
        writer.writeheader()
        for table, conditions in CACHED_TABLES.items():
            writer.writerows(dict(table=table, condition=name, **overview[name]) for name in conditions)


def lane(dataset, out):
    from gencat.data import Dataset

    ds_path = ROOT/'data/processed'/dataset
    ds = Dataset(ds_path)
    ids = test_ids(ds)
    write(out/'cohort.json', dict(split='test', n=len(ids), dataset=dataset,
          ordered_ids_sha256=hashlib.sha256('\n'.join(ids).encode()).hexdigest(),
          zero_overlap_with_train_and_val=True))
    ref = ROOT/'outputs/val1000_20261116'/dataset
    status = out/'status.jsonl'

    def stage(name, cmd=None, done=None, cpu=False):
        if done is not None and done.is_file():
            return
        with status.open('a') as stream:
            stream.write(json.dumps(dict(stage=name, status='running', time=datetime.now().astimezone().isoformat()))+'\n')
        try:
            if cmd is not None:
                env = dict(os.environ, CUDA_VISIBLE_DEVICES='') if cpu else os.environ
                with (out/'logs'/f'{name}.log').open('a') as log:
                    subprocess.run([sys.executable, *map(str, cmd)], stdout=log, stderr=subprocess.STDOUT,
                                   check=True, env=env, cwd=ROOT)
            elif name == 'frozen_baselines':
                frozen_baselines(ds, dataset, out)
            else:
                summarize(ds, out)
        except Exception as error:
            with status.open('a') as stream:
                stream.write(json.dumps(dict(stage=name, status='failed', error=str(error)))+'\n')
            raise
        with status.open('a') as stream:
            stream.write(json.dumps(dict(stage=name, status='complete', time=datetime.now().astimezone().isoformat()))+'\n')

    (out/'logs').mkdir(parents=True, exist_ok=True)
    stage('frozen_baselines')
    for name in ('teacher9', 'original9', 'original27'):
        cfg = read(ref/name/'config.json')
        cfg.pop('config', None)
        cfg.pop('data_parallel_replicas', None)
        cfg.update(data=str(ds_path), split='test', limit=TEST_SIZE, out=str(out/name), budgets=[10],
                   tensor_parallel_size=4, resume=False)
        config_path = out/'configs'/f'{name}.json'
        write(config_path, cfg)
        cmd = ['scripts/evaluate.py', '--config', config_path]
        if (out/name/'config.json').is_file():
            cmd.append('--resume')
        stage(name, cmd, out/name/'runtime.json')
    for name, checkpoint in [('random9_random_scoring', 'random9'), ('original9_random_scoring', 'original9')]:
        model = read(ref/checkpoint/'config.json')['model']
        stage(name, ['scripts/evaluate_random_histories.py', '--split', 'test', '--limit', TEST_SIZE,
                     '--data', ds_path, '--model', model, '--source', out/'random_ridge',
                     '--out', out/name, '--tensor-parallel-size', 4], out/name/'runtime.json')
    model = read(ref/'random9/config.json')['model']
    stage('teacher9_random9', ['scripts/evaluate_score_replay.py', '--split', 'test', '--limit', TEST_SIZE,
                              '--data', ds_path, '--model', model, '--source', out/'teacher9',
                              '--out', out/'teacher9_random9', '--tensor-parallel-size', 4],
          out/'teacher9_random9/runtime.json')
    prefix = 'grpo_k16' if dataset == 'dass42' else 'grpo_ipip50_100k_k16'
    actor = ROOT/'outputs/m3'/f'{prefix}_kl_steps50_b32_accum16_gc_concentration_v2_t05_val1000/global_step_50/actor'
    assert len(list(actor.glob('model_world_size_8_rank_*.pt'))) == 8
    merged = out/'grpo_export'
    stage('export_grpo', ['-m', 'verl.model_merger', 'merge', '--backend', 'fsdp', '--local_dir', actor,
                          '--target_dir', merged, '--use_cpu_initialization'],
          merged/'model.safetensors.index.json', cpu=True)
    assert (merged/'chat_template.jinja').read_bytes() == (actor/'huggingface/chat_template.jinja').read_bytes()
    stage('grpo', ['scripts/evaluate_grpo_test.py', '--model', merged, '--data', ds_path,
                   '--out', out/'grpo'], rows_path(out/'grpo'))
    stage('paper_summary')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--dataset', choices=DATASETS)
    args = parser.parse_args()
    out = args.out.resolve()
    if args.dataset:
        lane(args.dataset, out/args.dataset)
        return
    # Run two independent inference lanes. No training process or optimizer is launched.
    soft, hard = resource.getrlimit(resource.RLIMIT_NPROC)
    if 0 <= soft < 32768:
        resource.setrlimit(resource.RLIMIT_NPROC, (32768 if hard < 0 else min(32768,hard),hard))
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '0,1,2,3,4,5,6,7').split(',')
    if len(visible) != 8:
        raise ValueError(f'Expected eight allocated GPUs, got {visible}')
    out.mkdir(parents=True, exist_ok=True)

    def launch(dataset, devices):
        env = dict(os.environ, GENCAT_DATASET='dass42' if dataset == 'dass42' else 'ipip50',
                   CUDA_VISIBLE_DEVICES=','.join(devices), PYTHONPATH=f'{ROOT}/src:{ROOT}',
                   OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', TOKENIZERS_PARALLELISM='false',
                   VLLM_WORKER_MULTIPROC_METHOD='spawn')
        with (out/f'{dataset}.log').open('a') as log:
            p = subprocess.run([sys.executable, '-u', __file__, '--out', str(out), '--dataset', dataset],
                               cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        return dataset, p.returncode

    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(launch, d, visible[i*4:(i+1)*4]) for i, d in enumerate(DATASETS)]
        results = dict(job.result() for job in jobs)
    write(out/'exit_codes.json', results)
    if any(results.values()):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
