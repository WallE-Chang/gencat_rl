import numpy as np
from gencat.data import DIMS, ITEM_IDS, RESPONSE_MAX, SCORE_MAX, item_value
from gencat.irt_scoring import map_ability, score_history
from gencat.irt import probabilities


def test_map_matches_dense_grid_and_prior():
    b=np.zeros((3,RESPONSE_MAX));values=np.array([0,1,RESPONSE_MAX-1])
    theta,diag=map_ability(b,values)
    grid=np.linspace(-4,4,20001)
    p=probabilities(grid,b)
    objective=sum(np.log(p[j,:,v]) for j,v in enumerate(values))-.5*grid**2
    assert abs(theta-grid[objective.argmax()])<.0005 and diag['converged']
    theta,diag=map_ability(np.empty((0,RESPONSE_MAX)),np.array([],dtype=int))
    assert theta==0 and diag['converged']


def test_all_observed_exact_and_no_private_input():
    theta=np.linspace(-5,5,61);prior=np.exp(-theta**2/2);prior/=prior.sum()
    model=dict(theta=theta,prior=prior,intercepts=np.zeros((len(ITEM_IDS),RESPONSE_MAX)))
    history=[dict(item_id=q,response=2) for q in ITEM_IDS]
    from gencat.data import score
    expected=score(dict.fromkeys(ITEM_IDS,2))
    for method in ['posterior_mean','map_mean','map_mode']:
        scores,_=score_history(model,history,method)
        np.testing.assert_allclose([scores[d]*SCORE_MAX for d in DIMS],[expected[d] for d in DIMS])
