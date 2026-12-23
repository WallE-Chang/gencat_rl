import json
from gencat.agents import messages,RandomPredictor,features
from gencat.evaluation import collect
import numpy as np

USAGE={'prompt_tokens':0,'completion_tokens':0,'reasoning_tokens':0,'latency_s':0}
class Invalid:
    def act(self,state): return 'bad',USAGE

def test_retry_failure(dataset):
    r=collect(dataset,'u',Invalid())
    assert len(r['trajectory'])==2 and r['failed']
    assert r['reward_private']['invalid_actions']==2

def test_random_cap_and_prompt(dataset):
    w=np.zeros((85,3)); w[0]=.5
    r=collect(dataset,'u',RandomPredictor(w,11))
    assert r['questions_asked']==10 and not r['failed']
    assert r['trajectory'][-1]['forced_stop']
    prompt=json.dumps(messages(r['trajectory'][-1]['model_observation']))
    assert 'gold_raw_private' not in prompt
    assert 'respondent_hash' not in prompt
    assert len({json.loads(t['raw_output'])['item_id'] for t in r['trajectory'][:-1]})==10

def test_features():
    x=features([{'history':[{'item_id':'Q013','response':4}]}])
    assert x[0,13]==1 and x[0,55]==1 and x.sum()==3

def test_fit_ignores_validation_and_test(dataset):
    from gencat.agents import fit_predictor
    from gencat.data import DIMS,ITEM_IDS
    dataset.splits={'train':['u'],'val':['v'],'test':['t']}
    dataset.responses_private['v']=dict.fromkeys(ITEM_IDS,1)
    dataset.scores_private['v']=dict.fromkeys(DIMS,0)
    before=fit_predictor(dataset,subsets=8)
    dataset.responses_private['v']=dict.fromkeys(ITEM_IDS,4)
    dataset.scores_private['v']=dict.fromkeys(DIMS,42)
    assert np.array_equal(before,fit_predictor(dataset,subsets=8))

class BatchedRule:
    def act(self,state):
        if state['must_stop']: return '{"action":"STOP","scores":{"D":0.5,"A":0.5,"S":0.5}}',USAGE
        return json.dumps({'action':'ASK','item_id':'Q001' if not state['history'] else 'Q002'}),USAGE
    def act_many(self,states): return [self.act(s) for s in states]

def test_batched_matches_serial_and_isolates_histories(dataset):
    from gencat.evaluation import collect_batched
    expected=collect(dataset,'u',BatchedRule(),max_questions=2)
    actual=list(collect_batched(dataset,['u','u'],BatchedRule(),batch_size=2,max_questions=2))
    for step in expected['trajectory']: step['usage'].pop('call_wall_seconds')
    assert actual==[expected,expected]
    actual[0]['trajectory'][0]['model_observation']['history'].append({'mutated':True})
    assert actual[1]==expected
