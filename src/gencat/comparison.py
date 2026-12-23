"""Paired respondent bootstrap with fixed Random selection seeds.

The same respondent indices are resampled for Qwen and every Random seed.
Random seed metrics are averaged, never predictions (no predictor ensemble).
"""
import numpy as np
from .data import SCORE_MAX, N_ITEMS, RESPONSE_MAX, DATASET_NAME, DIMS


def aligned_errors(qwen, random_runs):
    def indexed(rows):
        result={r['respondent_hash']:r for r in rows}
        if len(result)!=len(rows): raise ValueError('duplicate respondent')
        return result
    q=indexed(qwen)
    if not q or not random_runs: raise ValueError('empty comparison')
    ids=sorted(q)
    def errors(run):
        r=indexed(run)
        if set(r)!=set(q): raise ValueError('respondent cohorts differ')
        for rid in ids:
            if r[rid]['gold_raw_private']!=q[rid]['gold_raw_private']:
                raise ValueError('gold labels differ')
        return np.array([[r[rid]['prediction_normalized'][d]*SCORE_MAX-q[rid]['gold_raw_private'][d] for d in DIMS] for rid in ids])
    return ids,errors(qwen),np.stack([errors(run) for run in random_runs])


def paired_comparison(qwen,random_runs,seed=2026,n_bootstrap=5000):
    ids,q,r=aligned_errors(qwen,random_runs)
    def metrics(qe,re):
        return np.array([
            np.abs(qe).mean()-np.abs(re).mean(),
            np.sqrt((qe**2).mean(axis=0)).mean()-np.sqrt((re**2).mean(axis=1)).mean(),
        ])
    actual=metrics(q,r)
    rng=np.random.default_rng(seed)
    bootstrap=[]
    for _ in range(n_bootstrap):
        idx=rng.integers(0,len(ids),len(ids))
        bootstrap.append(metrics(q[idx],r[:,idx]))
    interval=np.quantile(bootstrap,[.025,.975],axis=0)
    return {'n':len(ids),'random_runs':len(random_runs),'difference_direction':'Qwen minus mean Random seed metric; negative favors Qwen',
            'bootstrap_unit':'respondent, paired across methods and fixed Random seeds; not seed uncertainty',
            'bootstrap_seed':seed,'bootstrap_replicates':n_bootstrap,
            'delta_macro_MAE_raw':float(actual[0]),'delta_macro_MAE_raw_CI95':interval[:,0].tolist(),
            'delta_macro_RMSE_raw':float(actual[1]),'delta_macro_RMSE_raw_CI95':interval[:,1].tolist()}
