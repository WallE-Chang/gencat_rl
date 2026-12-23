import copy
import json
import pytest
from gencat.data import DIMS, ITEM_IDS
from gencat.random_sft import random_questions, build_random_example


def test_random_ten_is_stable_distinct_and_respondent_specific():
    a=random_questions('a');assert a==random_questions('a')
    assert len(a)==len(set(a))==10 and set(a)<=set(ITEM_IDS)
    assert a!=random_questions('b') and a!=random_questions('a',22)


def test_real_answers_gold_only_in_terminal_and_no_answer_dependent_selection(dataset):
    dataset.splits={'train':['u'],'val':[],'test':[]};dataset.manifest={'sha256':'fixture'}
    a=build_random_example(dataset,'u');messages=a['messages']
    assert [x['role'] for x in messages]==['system','user']+['assistant','user']*10+['assistant']
    for index,item in enumerate(random_questions('u')):
        assert json.loads(messages[2+2*index]['content'])=={'action':'ASK','item_id':item}
        assert messages[2+2*index]['content']==json.dumps({'action':'ASK','item_id':item},separators=(',',':'))
        assert json.loads(messages[3+2*index]['content'])['response']==dataset.responses_private['u'][item]
    target=json.loads(messages[-1]['content']);assert target['scores']=={d:round(dataset.scores_private['u'][d]/42,6) for d in DIMS}
    dataset.scores_private['u']['D']=42;b=build_random_example(dataset,'u')
    assert a['messages'][:-1]==b['messages'][:-1] and a['messages'][-1]!=b['messages'][-1]
    dataset.responses_private['u'][random_questions('u')[0]]=1
    c=build_random_example(dataset,'u')
    assert [json.loads(x['content'])['item_id'] for x in c['messages'] if x['role']=='assistant' and json.loads(x['content'])['action']=='ASK']==random_questions('u')


@pytest.mark.parametrize('split',['val','test'])
def test_random_sft_rejects_held_out_respondents(dataset,split):
    dataset.splits={'train':[],'val':[],'test':[]};dataset.splits[split]=['u']
    with pytest.raises(ValueError,match='Train'):build_random_example(dataset,'u')


def test_random_score_replay_preserves_baseline_questions_and_true_answers(dataset):
    from pathlib import Path
    import runpy
    import numpy as np
    from gencat.agents import RandomPredictor
    from gencat.evaluation import collect
    helper=runpy.run_path(str(Path(__file__).resolve().parents[1]/'scripts/evaluate_random_histories.py'))['cached_random_history']
    dataset.splits={'train':[],'val':['u'],'test':[]}
    base=collect(dataset,'u',RandomPredictor(np.zeros((85,3)),11,10))
    env,messages,items=helper(dataset,base)
    assert env.public_state()['must_stop'] and len(items)==len(set(items))==10
    assert len(messages)==22 and messages[-1]['role']=='user'
    for index,item in enumerate(items):
        assert json.loads(messages[3+2*index]['content'])['response']==dataset.responses_private['u'][item]
    bad=copy.deepcopy(base);bad['trajectory'][0]['model_observation']['remaining']=0
    with pytest.raises(ValueError,match='real answers'):helper(dataset,bad)
