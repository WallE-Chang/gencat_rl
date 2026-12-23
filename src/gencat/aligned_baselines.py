"""Baselines fitted exclusively to the observed answers in shared random10 records."""
import numpy as np
from .data import DIMS,GROUPS,ITEM_IDS,RESPONSE_MAX,SCORE_MAX,item_value
from .agents import features
from .irt import probabilities


def fit_ridge(records,ridge=1.):
    states=[{'history':r['history']} for r in records]
    x=features(states);y=np.array([[r['scores'][d]/SCORE_MAX for d in DIMS] for r in records])
    penalty=np.eye(x.shape[1])*ridge;penalty[0,0]=0
    return np.linalg.solve(x.T@x+penalty,x.T@y)


def fit_means(records):
    sums=dict.fromkeys(ITEM_IDS,0.);counts=dict.fromkeys(ITEM_IDS,0)
    for r in records:
        for h in r['history']:
            q=h['item_id'];sums[q]+=item_value(q,h['response']);counts[q]+=1
    if min(counts.values())<1:raise ValueError('Shared training data must observe every item at least once')
    return {q:sums[q]/counts[q] for q in ITEM_IDS},counts


def fit_pcm(records,iterations=80,tolerance=1e-6):
    """Mask-aware EM matching the original PCM's prior, grid and gradient M step.

    Unobserved items contribute neither to likelihood, counts nor item-specific
    expected counts. Full-observation input reduces to the original estimator.
    """
    if not records:raise ValueError('Empty training records')
    if iterations<1 or tolerance<=0:raise ValueError('Invalid calibration controls')
    theta=np.linspace(-5,5,61);prior=np.exp(-theta**2/2);prior/=prior.sum()
    intercepts=np.zeros((len(ITEM_IDS),RESPONSE_MAX));diagnostics={}
    observations=[{h['item_id']:item_value(h['item_id'],h['response']) for h in r['history']} for r in records]
    for d in DIMS:
        qs=[f'Q{i:03}' for i in GROUPS[d]];indices=[ITEM_IDS.index(q) for q in qs]
        values=np.array([[r.get(q,-1) for q in qs] for r in observations],dtype=int)
        patterns,counts=np.unique(values,axis=0,return_counts=True);mask=patterns>=0
        observed=np.array([np.bincount(patterns[mask[:,j],j],weights=counts[mask[:,j]],minlength=RESPONSE_MAX) for j in range(len(qs))])+.5
        totals=(mask*counts[:,None]).sum(0)
        normalizer=np.maximum(totals,1)[:,None];b=np.zeros((len(qs),RESPONSE_MAX));history=[];previous=None
        for iteration in range(iterations):
            logp=np.log(probabilities(theta,b));logpost=np.tile(np.log(prior),(len(patterns),1))
            for j in range(len(qs)):
                seen=mask[:,j];logpost[seen]+=logp[j][:,patterns[seen,j]].T
            peak=logpost.max(axis=1,keepdims=True);post=np.exp(logpost-peak);norm=post.sum(axis=1,keepdims=True)
            likelihood=float(np.dot(counts,(peak+np.log(norm)).ravel()));history.append(likelihood);post/=norm
            weighted=post*counts[:,None]
            mass=mask.T.astype(float)@weighted
            if previous is not None and abs(likelihood-previous)/len(records)<tolerance:break
            previous=likelihood
            for _ in range(100):
                p=probabilities(theta,b);expected=np.einsum('jt,jtk->jk',mass,p)
                gradient=(observed-expected-.5*RESPONSE_MAX*p.mean(axis=1))/normalizer
                b+=gradient;b-=b[:,:1]
        intercepts[indices]=b
        diagnostics[d]=dict(iterations=iteration+1,converged=len(history)>1 and abs(history[-1]-history[-2])/len(records)<tolerance,marginal_log_likelihood=history,observed_item_counts=totals.tolist(),training_records=len(records))
    return dict(theta=theta,prior=prior,intercepts=intercepts,diagnostics=diagnostics)
