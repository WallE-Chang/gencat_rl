from gencat.data import score,sum_scale,ITEM_IDS,DIMS,GROUPS

def test_bounds():
    assert score(dict.fromkeys(ITEM_IDS,1))==dict.fromkeys(DIMS,0)
    assert score(dict.fromkeys(ITEM_IDS,4))==dict.fromkeys(DIMS,42)
    assert len(set(sum(GROUPS.values(),[])))==42

def test_specific_and_reverse():
    x=dict.fromkeys(ITEM_IDS,1); x['Q013']=4
    assert score(x)=={'D':3,'A':0,'S':0}
    assert sum_scale([1,5],1,5,reverse=(0,))==8
