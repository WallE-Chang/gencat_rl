import copy
import numpy as np
from gencat.aligned_baselines import fit_pcm,fit_means,fit_ridge
from gencat.data import ITEM_IDS,DIMS,RESPONSE_MAX,score
from gencat.irt import fit_irt
from types import SimpleNamespace


def full_records():
    records=[];responses={};scores={}
    for i in range(5):
        answers={q:1+(i+j)%RESPONSE_MAX for j,q in enumerate(ITEM_IDS)}
        responses[str(i)]=answers;scores[str(i)]=score(answers)
        records.append(dict(id=str(i),history=[dict(item_id=q,response=v) for q,v in answers.items()],scores=scores[str(i)]))
    return records,SimpleNamespace(splits={'train':list(responses)},responses_private=responses,scores_private=scores)


def test_complete_pcm_reduces_to_original():
    records,ds=full_records()
    a=fit_pcm(records,iterations=3);b=fit_irt(ds,iterations=3)
    np.testing.assert_allclose(a['intercepts'],b['intercepts'],atol=1e-12)


def test_masked_calibration_ignores_gold_and_other_dimensions():
    records,_=full_records()
    for r in records:r['history']=r['history'][:10]
    changed=copy.deepcopy(records)
    for r in changed:r['scores']=dict.fromkeys(DIMS,1e9);r['unobserved_private']=dict.fromkeys(ITEM_IDS,999)
    a=fit_pcm(records,iterations=3);b=fit_pcm(changed,iterations=3)
    np.testing.assert_array_equal(a['intercepts'],b['intercepts'])
    assert sum(sum(v['observed_item_counts']) for v in a['diagnostics'].values())==50
    assert np.isfinite(a['intercepts']).all()


def test_observed_means_and_single_record_ridge():
    records,_=full_records();means,counts=fit_means(records)
    assert set(means)==set(ITEM_IDS) and set(counts.values())=={5}
    weights=fit_ridge(records);assert weights.shape==(1+2*len(ITEM_IDS),len(DIMS))
