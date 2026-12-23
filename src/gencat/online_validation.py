"""Fixed-cohort validation summaries for native verl multi-turn rollouts."""
from collections import Counter, defaultdict
import json
import os
from pathlib import Path

import numpy as np

from gencat.data import DIMS, dump
from gencat.evaluation import summarize
from gencat.multiturn import FORMAT, INFO_PROMPT


def validation_summary(audits, ds, output, mode, k, step, limit=100):
    expected = set(ds.splits['val'][:limit])
    if limit < 1 or len(expected) != limit:
        raise ValueError('Invalid validation cohort size')
    by_seed = defaultdict(list)
    pairs = set()
    for audit in audits:
        rid = audit['respondent_hash']
        repeat = audit['validation_repeat']
        if audit['split'] != 'val' or rid not in expected or not 0 <= repeat < k:
            raise ValueError('Validation cohort or sample index mismatch')
        if audit['validation_mode'] != mode or audit['validation_step'] != step:
            raise ValueError('Validation mode or step mismatch')
        if audit['gold_raw_private'] != ds.scores_private[rid] or (rid, repeat) in pairs:
            raise ValueError('Validation gold mismatch or duplicate trajectory')
        pairs.add((rid, repeat))
        latency = audit['generation_seconds'] / max(len(audit['steps']), 1)
        steps = [{**s, 'usage':dict(prompt_tokens=s['prompt_tokens'],
                  completion_tokens=s['generated_tokens'],reasoning_tokens=None,
                  latency_s=latency,thinking_mode='off')} for s in audit['steps']]
        by_seed[audit['run_seed']].append(dict(respondent_hash=rid,
            prediction_normalized=audit['prediction_normalized'],gold_raw_private=audit['gold_raw_private'],
            questions_asked=audit['questions'],failed=audit['failed'],trajectory=steps,
            reward_private=audit['reward_components']))
    if len(pairs) != limit*k or len(by_seed) != k:
        raise ValueError(f'Expected exactly {limit} validation respondents with K complete trajectories each')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    per_seed = []
    for seed, rows in sorted(by_seed.items()):
        if {r['respondent_hash'] for r in rows} != expected:
            raise ValueError('Validation seed cohort differs')
        order = {rid:i for i,rid in enumerate(ds.splits['val'][:limit])}
        rows.sort(key=lambda row:order[row['respondent_hash']])
        summary = summarize(rows, ds)
        summary.update(seed=seed,split='val',budget=10,method='qwen',
                       conversation_format=FORMAT,prompt_version=INFO_PROMPT,
                       dataset_sha256=ds.manifest['sha256'],
                       score_reward=float(np.mean([r['reward_private']['score_reward'] for r in rows])))
        per_seed.append(summary)
        dump(output/f'rows_seed{seed}_budget10_private.json', rows)
    dump(output/'summary.json', per_seed)
    fields = ['macro_MAE_raw','macro_RMSE_raw','ATL','failed_rate','invalid_output_rate','score_reward',
              'zero_question_rate','early_stop_rate','valid_early_stop_rate','cap_rate']
    aggregate = {key:float(np.mean([s[key] for s in per_seed])) for key in fields}
    aggregate.update(n=limit,K=k,trajectories=limit*k,global_step=step,mode=mode,
        prompt_tokens=sum(s['prompt_tokens'] for s in per_seed),
        completion_tokens=sum(s['completion_tokens'] for s in per_seed),
        aggregation='mean of per-seed metrics, no best-of-K or prediction ensemble')
    for field in ['MAE_raw','RMSE_raw','MAE_standardized','RMSE_standardized']:
        aggregate[field] = {d:float(np.mean([s[field][d] for s in per_seed])) for d in DIMS}
    itemsets = Counter(tuple(sorted(a['selected_items'])) for a in audits)
    aggregate.update(unique_itemsets=len(itemsets),top_itemset_fraction=max(itemsets.values())/len(audits))
    dump(output/'aggregate.json', aggregate)
    dump(output/'config.json', dict(method='qwen',data=os.environ.get('GENCAT_DATA','data/processed/dass42'),split='val',limit=limit,seeds=sorted(by_seed),
        conversation_format=FORMAT,prompt_version=INFO_PROMPT,thinking_mode='off',
        generation_temperature=0 if mode=='greedy' else .7,global_step=step,
        checkpoint='live native verl rollout weights after update',
        concentration_penalty_applied=False,validation_only=True))
    metrics = {f'val/{mode}/{key}':aggregate[key] for key in fields + ['n','K','trajectories',
               'prompt_tokens','completion_tokens','unique_itemsets','top_itemset_fraction']}
    for field in ['MAE_raw','RMSE_raw','MAE_standardized','RMSE_standardized']:
        metrics.update({f'val/{mode}/{field}/{d}':v for d,v in aggregate[field].items()})
    return metrics
