import json
from gencat.env import FullResponseCATEnv

def test_public_invariant(dataset):
    e=FullResponseCATEnv(dataset); initial=e.reset('u')
    dataset.responses_private['u']['Q042']=4
    dataset.scores_private['u']['D']=999
    other=FullResponseCATEnv(dataset); assert initial==other.reset('u')
    s,_,_=e.step({'action':'ASK','item_id':'Q013'})
    assert s['history']==[{'item_id':'Q013','response':4,'question_text':'public Q013'}]
    assert not any(k in json.dumps(s) for k in ['gold','respondent','private'])
    s['history'].clear(); assert e.public_state()['asked_count']==1
