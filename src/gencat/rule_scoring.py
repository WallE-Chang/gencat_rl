"""Partial-question scoring estimators; standard DASS sums require all 42 answers."""
import numpy as np
from .data import GROUPS, ITEM_IDS, RESPONSE_MAX, SCORE_MAX, item_value


def fit_item_means(ds):
    train=set(ds.splits['train'])
    if not train or train & (set(ds.splits['val']) | set(ds.splits['test'])):
        raise ValueError('Item means require isolated nonempty Train respondents')
    return {qid:float(np.mean([item_value(qid,ds.responses_private[rid][qid]) for rid in ds.splits['train']])) for qid in ITEM_IDS}


def estimate_scores(observed, item_means, method):
    if not set(observed)<=set(ITEM_IDS) or any(type(x) is not int or not 1<=x<=RESPONSE_MAX for x in observed.values()):
        raise ValueError('Invalid observed answers')
    if method not in ('prorate','train_mean_impute'):
        raise ValueError('Unknown partial-question estimator')
    predicted={};counts={}
    for dim,numbers in GROUPS.items():
        questions=[f'Q{i:03d}' for i in numbers]
        known=[item_value(q,observed[q]) for q in questions if q in observed]
        counts[dim]=len(known)
        if method=='prorate' and known:
            predicted[dim]=sum(known)/len(known)*len(questions)
        else:
            predicted[dim]=sum(item_value(q,observed[q]) if q in observed else item_means[q] for q in questions)
    return {d:v/SCORE_MAX for d,v in predicted.items()},counts
