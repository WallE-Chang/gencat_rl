import copy
import pytest
from gencat.comparison import paired_comparison

def rows():
    return [{'respondent_hash':str(i),'prediction_normalized':dict.fromkeys(('D','A','S'),.5),'gold_raw_private':dict.fromkeys(('D','A','S'),i)} for i in range(4)]

def test_alignment_and_identical():
    a=rows(); b=list(reversed(copy.deepcopy(a)))
    result=paired_comparison(a,[b,b],n_bootstrap=20)
    assert result['delta_macro_RMSE_raw']==0
    assert result['delta_macro_RMSE_raw_CI95']==pytest.approx([0,0],abs=1e-12)

@pytest.mark.parametrize('case',['missing','duplicate','gold'])
def test_reject_mismatched(case):
    a=rows(); b=copy.deepcopy(a)
    if case=='missing': b.pop()
    elif case=='duplicate': b.append(b[0])
    else: b[0]['gold_raw_private']['D']=999
    with pytest.raises(ValueError): paired_comparison(a,[b],n_bootstrap=2)


def test_better_prediction_has_negative_difference():
    a=rows(); b=copy.deepcopy(a)
    for row in a:
        row['prediction_normalized']={d:v/42 for d,v in row['gold_raw_private'].items()}
    result=paired_comparison(a,[b],n_bootstrap=20)
    assert result['delta_macro_RMSE_raw']<0
    assert result['delta_macro_RMSE_raw_CI95'][1]<0
