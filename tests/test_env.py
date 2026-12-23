import pytest
from gencat.env import FullResponseCATEnv,ProtocolError

def test_true_answer_duplicates(dataset):
    e=FullResponseCATEnv(dataset); e.reset('u')
    state,_,_=e.step({'action':'ASK','item_id':'Q013'})
    assert state['history'][0]['response']==4
    for q in ['Q013','Q999']:
        with pytest.raises(ProtocolError): e.step({'action':'ASK','item_id':q})
    assert e.public_state()['asked_count']==1

def test_cap_stop(dataset):
    e=FullResponseCATEnv(dataset); e.reset('u')
    for i in range(1,11): state,done,_=e.step({'action':'ASK','item_id':f'Q{i:03}'})
    assert state['must_stop'] and not done
    with pytest.raises(ProtocolError): e.step({'action':'ASK','item_id':'Q011'})
    _,done,info=e.step({'action':'STOP','scores':{'D':.3,'A':.3,'S':.3}})
    assert done and info['questions_asked']==10
    with pytest.raises(RuntimeError): e.step({'action':'ASK','item_id':'Q011'})

def test_early_stop_and_isolation(dataset):
    a=FullResponseCATEnv(dataset); b=FullResponseCATEnv(dataset)
    a.reset('u'); b.reset('u'); a.step({'action':'ASK','item_id':'Q001'})
    assert b.public_state()['asked_count']==0
    assert b.step({'action':'STOP','scores':{'D':0,'A':0,'S':0}})[1]

def test_fallback(dataset):
    e=FullResponseCATEnv(dataset); e.reset('u'); scores,info=e.fail()
    assert info['reward']==-5 and info['failed'] and e.public_state()['done']
