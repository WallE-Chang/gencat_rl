import copy
import pytest
from gencat.data import ITEM_IDS,score
from gencat.rule_scoring import estimate_scores,fit_item_means


@pytest.mark.parametrize('method',['prorate','train_mean_impute'])
def test_full_question_scores_equal_standard_dass_sum(method):
    answers={q:1+(i%4) for i,q in enumerate(ITEM_IDS)}
    prediction,counts=estimate_scores(answers,dict.fromkeys(ITEM_IDS,1.),method)
    assert prediction=={d:v/42 for d,v in score(answers).items()}
    assert set(counts.values())=={14}


def test_partial_prorating_and_zero_dimension_fallback():
    prediction,counts=estimate_scores({'Q003':3},dict.fromkeys(ITEM_IDS,1.),'prorate')
    assert prediction=={'D':28/42,'A':14/42,'S':14/42}
    assert counts=={'D':1,'A':0,'S':0}
    prediction,_=estimate_scores({'Q003':3},dict.fromkeys(ITEM_IDS,1.),'train_mean_impute')
    assert prediction['D']==15/42


def test_item_calibration_excludes_val_and_test(dataset):
    dataset.responses_private['t']=copy.deepcopy(dataset.responses_private['u'])
    dataset.splits={'train':['t'],'val':['u'],'test':[]}
    before=fit_item_means(dataset)
    dataset.responses_private['u']=dict.fromkeys(ITEM_IDS,4)
    assert fit_item_means(dataset)==before
