"""Independent-dimension Rasch partial credit CAT, calibrated on Train only.

P(X=k|theta) = softmax(k*theta + intercept[k]); step difficulties
are -diff(intercepts). Fixed N(0,1) quadrature identifies the latent scale.
"""
import json
import time
import numpy as np
from .data import DIMS, GROUPS, ITEM_IDS, RESPONSE_MAX, SCORE_MAX, item_value


def probabilities(theta, intercepts):
    logits = (np.asarray(theta)[None, :, None] * np.arange(RESPONSE_MAX)
              + np.asarray(intercepts)[:, None, :])
    logits -= logits.max(axis=-1, keepdims=True)
    p = np.exp(logits)
    return p / p.sum(axis=-1, keepdims=True)


def fit_irt(ds, iterations=80, tolerance=1e-6):
    """Marginal generalized EM; category pseudocount .5 stabilizes rare cells."""
    if iterations < 1 or tolerance <= 0:
        raise ValueError('positive iterations and tolerance required')
    ids = ds.splits['train']
    if not ids:
        raise ValueError('IRT calibration requires Train respondents')
    theta = np.linspace(-5, 5, 61)
    prior = np.exp(-theta**2 / 2); prior /= prior.sum()
    intercepts = np.zeros((len(ITEM_IDS), RESPONSE_MAX))
    diagnostics = {}
    for d in DIMS:
        indices = [ITEM_IDS.index(f'Q{i:03}') for i in GROUPS[d]]
        answers = np.array([[item_value(ITEM_IDS[j], ds.responses_private[r][ITEM_IDS[j]])
                             for j in indices] for r in ids], dtype=int)
        # Collapse identical dimension patterns to speed marginal likelihood.
        patterns, counts = np.unique(answers, axis=0, return_counts=True)
        b = np.zeros((len(indices), RESPONSE_MAX))
        observed = np.array([np.bincount(answers[:, j], minlength=RESPONSE_MAX)
                             for j in range(len(indices))]) + .5
        previous = None; history = []
        for iteration in range(iterations):
            logp = np.log(probabilities(theta, b))
            logpost = np.tile(np.log(prior), (len(patterns), 1))
            for j in range(len(indices)):
                logpost += logp[j][:, patterns[:, j]].T
            peak = logpost.max(axis=1, keepdims=True)
            post = np.exp(logpost - peak)
            norm = post.sum(axis=1, keepdims=True)
            likelihood = float(np.dot(counts, (peak + np.log(norm)).ravel()))
            history.append(likelihood)
            post /= norm
            mass = (post * counts[:, None]).sum(axis=0)
            if previous is not None and abs(likelihood - previous) / len(ids) < tolerance:
                break
            previous = likelihood
            # Concave multinomial intercept M step, fixed ability slope = 1.
            for _ in range(100):
                expected = np.einsum('t,jtk->jk', mass, probabilities(theta, b))
                gradient = (observed - expected - .5 * RESPONSE_MAX *
                            probabilities(theta, b).mean(axis=1)) / len(ids)
                b += gradient
                b -= b[:, :1]
        intercepts[indices] = b
        diagnostics[d] = {'iterations': iteration + 1, 'converged': len(history)>1 and abs(history[-1]-history[-2])/len(ids)<tolerance,
                          'marginal_log_likelihood': history}
    return {'theta': theta, 'prior': prior, 'intercepts': intercepts,
            'diagnostics': diagnostics}


class IRTPolicy:
    """Official baseline: integrate expected item scores over the ability posterior."""
    def __init__(self, model, budget=10):
        if not 0 <= budget <= 10:
            raise ValueError('IRT evaluation budget must be in [0,10]')
        self.budget = budget
        self.prior = model['prior']
        self.p = probabilities(model['theta'], model['intercepts'])
        k = np.arange(RESPONSE_MAX)
        self.mean = self.p @ k
        self.information = self.p @ (k*k) - self.mean**2
        self.dimension = {f'Q{i:03}': d for d in DIMS for i in GROUPS[d]}

    def act(self, state):
        start = time.perf_counter()
        logpost = {d: np.log(self.prior).copy() for d in DIMS}
        observed = {}
        for h in state['history']:
            q = h['item_id']; k = item_value(q, h['response'])
            observed[q] = k
            logpost[self.dimension[q]] += np.log(self.p[ITEM_IDS.index(q), :, k])
        post = {}
        for d, values in logpost.items():
            values = np.exp(values - values.max()); post[d] = values / values.sum()
        if len(observed) < self.budget and not state['must_stop']:
            legal = [q for q in ITEM_IDS if q not in observed]
            q = max(legal, key=lambda q: float(post[self.dimension[q]] @ self.information[ITEM_IDS.index(q)]))
            action = {'action': 'ASK', 'item_id': q}
        else:
            scores = {d: 0. for d in DIMS}
            for j, q in enumerate(ITEM_IDS):
                d = self.dimension[q]
                scores[d] += observed[q] if q in observed else float(post[d] @ self.mean[j])
            action = {'action': 'STOP', 'scores': {d: float(np.clip(v/SCORE_MAX, 0, 1)) for d,v in scores.items()}}
        return json.dumps(action), {'prompt_tokens': 0, 'completion_tokens': 0,
            'reasoning_tokens': 0, 'latency_s': time.perf_counter()-start,
            'thinking_mode': 'not_applicable'}
