import pytest
from types import SimpleNamespace
from gencat.data import ITEM_IDS,DIMS,score
@pytest.fixture
def dataset():
    a=dict.fromkeys(ITEM_IDS,2); a['Q013']=4
    return SimpleNamespace(responses_private={'u':a},scores_private={'u':score(a)},items_public=[{'item_id':q,'question_text':'public '+q} for q in ITEM_IDS],train_stats={'mean':dict.fromkeys(DIMS,14),'std':dict.fromkeys(DIMS,5)})
