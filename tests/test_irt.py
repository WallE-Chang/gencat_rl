import copy
import json
import numpy as np
from gencat.data import DIMS, ITEM_IDS, RESPONSE_MAX, SCORE_MAX, score
from gencat.irt import IRTPolicy, fit_irt, probabilities
from gencat.evaluation import collect


def test_pcm_odds_and_normalization():
    theta=np.array([-2.,0.,2.]); b=np.tile(np.arange(RESPONSE_MAX)*-.4,(len(ITEM_IDS),1))
    p=probabilities(theta,b)
    np.testing.assert_allclose(p.sum(-1),1)
    np.testing.assert_allclose(p[:,:,1]/p[:,:,0],np.tile(np.exp(theta-.4),(len(ITEM_IDS),1)))


def test_train_only_calibration_and_protocol(dataset):
    dataset.splits={'train':['u'],'val':['heldout']}
    other=copy.deepcopy(dataset)
    other.responses_private['heldout']=dict.fromkeys(ITEM_IDS,RESPONSE_MAX)
    other.scores_private['heldout']=dict.fromkeys(DIMS,1e9)
    model=fit_irt(dataset,iterations=3)
    np.testing.assert_array_equal(model['intercepts'],fit_irt(other,iterations=3)['intercepts'])
    row=collect(dataset,'u',IRTPolicy(model,10))
    assert not row['failed'] and row['questions_asked']==10
    asked=[json.loads(s['raw_output'])['item_id'] for s in row['trajectory'][:-1]]
    assert len(set(asked))==10
    zero=collect(dataset,'u',IRTPolicy(model,0))
    assert zero['questions_asked']==0 and not zero['failed']
    history=[{'item_id':q,'response':dataset.responses_private['u'][q]} for q in ITEM_IDS]
    raw,_=IRTPolicy(model).act({'history':history,'must_stop':True})
    expected=score(dataset.responses_private['u'])
    np.testing.assert_allclose([json.loads(raw)['scores'][d]*SCORE_MAX for d in DIMS],[expected[d] for d in DIMS])


def test_ipip_reverse_items_and_irt_protocol():
    import os
    import subprocess
    import sys
    code = '''
import json
import numpy as np
from types import SimpleNamespace
from gencat.data import DIMS, ITEM_IDS, RESPONSE_MAX, item_value, score
from gencat.irt import fit_irt, IRTPolicy
from gencat.evaluation import collect
answers={q:1 if item_value(q,1)==4 else 5 for q in ITEM_IDS}
gold=score(answers)
ds=SimpleNamespace(responses_private={'u':answers},scores_private={'u':gold},splits={'train':['u']},items_public=[{'item_id':q,'question_text':q} for q in ITEM_IDS],train_stats={'mean':gold,'std':dict.fromkeys(DIMS,1)})
model=fit_irt(ds,iterations=3)
assert model['intercepts'].shape==(50,5)
row=collect(ds,'u',IRTPolicy(model,10))
assert row['questions_asked']==10 and not row['failed']
assert set(row['prediction_normalized'])==set(DIMS)
state={'history':[{'item_id':q,'response':answers[q]} for q in ITEM_IDS],'must_stop':True}
raw,_=IRTPolicy(model).act(state)
assert set(json.loads(raw)['scores'].values())=={1.}
'''
    from pathlib import Path
    env = dict(os.environ, GENCAT_DATASET='ipip50',
               PYTHONPATH=str(Path(__file__).resolve().parents[1]/'src') + os.pathsep + os.environ.get('PYTHONPATH', ''))
    subprocess.run([sys.executable, '-c', code], env=env, check=True)
