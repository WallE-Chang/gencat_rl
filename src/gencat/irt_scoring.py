"""Score fixed public histories with posterior integration or continuous MAP."""
import numpy as np
from .data import DIMS, GROUPS, ITEM_IDS, RESPONSE_MAX, SCORE_MAX, item_value
from .irt import probabilities


def map_ability(intercepts, values, tolerance=1e-9, max_iterations=100):
    """Newton gradient updates with backtracking for N(0,1) penalized likelihood."""
    b=np.asarray(intercepts).reshape(-1, RESPONSE_MAX)
    values=np.asarray(values)
    k=np.arange(RESPONSE_MAX)
    def objective(theta):
        z=b+k*theta
        peak=z.max(axis=1)
        lognorm=peak+np.log(np.exp(z-peak[:,None]).sum(axis=1))
        return float((values*theta+b[np.arange(len(values)),values]-lognorm).sum()-.5*theta**2)
    theta=0.
    for iteration in range(max_iterations):
        p=probabilities([theta],b)[:,0,:]
        mean=p@k
        gradient=float((values-mean).sum()-theta)
        if abs(gradient)<tolerance:
            return theta, {'iterations':iteration, 'gradient':gradient, 'converged':True}
        curvature=float((p@(k*k)-mean**2).sum()+1)
        step=gradient/curvature
        scale=1.
        while objective(theta+scale*step)<objective(theta)+1e-4*scale*gradient*step-1e-13:
            scale*=.5
            if scale<1e-12:
                raise RuntimeError('MAP backtracking failed')
        theta+=scale*step
    raise RuntimeError('MAP did not converge')


def score_history(model, history, method):
    if method not in ('posterior_mean','map_mean','map_mode'):
        raise ValueError('unknown IRT scoring method')
    observed={h['item_id']:item_value(h['item_id'],h['response']) for h in history}
    if len(observed)!=len(history):
        raise ValueError('duplicate history items')
    scores={}; diagnostics={}
    for d in DIMS:
        qs=[f'Q{i:03}' for i in GROUPS[d]]
        indices=[ITEM_IDS.index(q) for q in qs]
        seen=[ITEM_IDS.index(q) for q in qs if q in observed]
        values=np.array([observed[q] for q in qs if q in observed],dtype=int)
        if method=='posterior_mean':
            p=probabilities(model['theta'],model['intercepts'])
            logpost=np.log(model['prior']).copy()
            for j,v in zip(seen,values):logpost+=np.log(p[j,:,v])
            post=np.exp(logpost-logpost.max());post/=post.sum()
            predicted=(p[indices]@np.arange(RESPONSE_MAX))@post
        else:
            theta,diagnostics[d]=map_ability(model['intercepts'][seen],values)
            p=probabilities([theta],model['intercepts'][indices])[:,0,:]
            predicted=p.argmax(axis=1) if method=='map_mode' else p@np.arange(RESPONSE_MAX)
            diagnostics[d]['theta']=theta
        total=sum(observed[q] if q in observed else float(v) for q,v in zip(qs,predicted))
        scores[d]=total/SCORE_MAX
    return scores, diagnostics
