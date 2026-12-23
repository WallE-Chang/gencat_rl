"""Private trajectory diagnostics; no diagnostic output is training data."""
from collections import Counter, defaultdict
import json
import re
import numpy as np

from gencat.data import DIMS
from gencat.env import FullResponseCATEnv, parse_action
from gencat.multiturn import INFO_PROMPT, initial_messages, answer_feedback


def check_split(ds, rid, split):
    if split not in ('train', 'val') or rid not in ds.splits[split]:
        raise ValueError('Diagnostic respondent must belong to explicit Train or Val cohort')
    if any(rid in ids for name, ids in ds.splits.items() if name != split):
        raise ValueError('Respondent split overlap')


def conditional_token_statistics(logits, targets, temperature):
    import torch
    logp = torch.log_softmax(logits.float()/temperature, dim=-1)
    entropy = -(logp.exp()*logp).sum(-1)
    nll = -logp.gather(1, targets[:,None]).squeeze(1)
    return entropy.detach().cpu().tolist(), nll.detach().cpu().tolist()


def categories(token_ids, tokenizer):
    """Value-only token classes. Boundary-straddling tokens stay structural."""
    text = tokenizer.decode(token_ids, skip_special_tokens=True)
    try:
        action = parse_action(text)
    except ValueError:
        return ['invalid'] * len(token_ids)
    spans = []
    if action['action'] == 'ASK':
        match = re.search(r'"item_id"\s*:\s*"([^"]+)"', text)
        spans.append((*match.span(1), 'item_id'))
    else:
        for match in re.finditer(r'"[DAS]"\s*:\s*([-+0-9.eE]+)', text):
            spans.append((*match.span(1), 'score_value'))
    result = []
    previous = 0
    for index in range(len(token_ids)):
        end = len(tokenizer.decode(token_ids[:index+1], skip_special_tokens=True))
        label = next((name for start, stop, name in spans
                      if start <= previous < end <= stop), 'structure')
        result.append(label)
        previous = end
    return result


def category_surprisal(audit, tokenizer):
    values = defaultdict(list)
    for step in audit['steps']:
        start = step['response_start']; stop = start + step['generated_tokens']
        ids = audit['response_ids'][start:stop]
        logp = audit['response_logprobs'][start:stop]
        assert len(ids) == len(logp) == step['generated_tokens']
        for label, value in zip(categories(ids, tokenizer), logp):
            values[label].append(-float(value))
    return {label: dict(tokens=len(v), surprisal_sum=float(sum(v)),
                        mean_sampled_surprisal=float(np.mean(v))) for label, v in values.items()}


def cached_asks(ds, audit, tokenizer):
    """Validate a Val history against real answers and the exact native prefix."""
    rid = audit['respondent_hash']; check_split(ds, rid, 'val')
    if audit['split'] != 'val' or audit['failed'] or audit['questions'] != 10:
        raise ValueError('Cross scoring requires successful cached Val histories with ten questions')
    env = FullResponseCATEnv(ds)
    messages = initial_messages(env.reset(rid), INFO_PROMPT)
    render = lambda: tokenizer.apply_chat_template(messages, tokenize=True,
        add_generation_prompt=True, enable_thinking=False, preserve_thinking=False, return_dict=False)
    prompt = render()
    if prompt != audit['prompt_ids']:
        raise ValueError('Cached system/start prefix differs')
    asks = []
    for step in audit['steps']:
        if not step['valid']:
            raise ValueError('Cached invalid actions need a separately audited replay')
        prefix = audit['prompt_ids'] + audit['response_ids'][:step['response_start']]
        if render() != prefix:
            raise ValueError('Cached prefix differs from replay of real selected answers')
        action = parse_action(step['raw_output'])
        if action['action'] == 'STOP':
            if len(asks) != 10:
                raise ValueError('Cached terminal action is not at the ten-question cap')
            return asks, prefix
        state, done, _ = env.step(action)
        assert not done
        start = step['response_start']; stop = start + step['generated_tokens']
        asks.append(dict(token_ids=audit['response_ids'][start:stop],
                         log_probs=audit['response_logprobs'][start:stop], prefix=prefix))
        messages.extend([{'role':'assistant', 'content':step['raw_output']}, answer_feedback(state)])
    raise ValueError('Missing cached terminal action')


def error_metrics(rows):
    err = np.array([[r['prediction_normalized'][d]*42-r['gold_raw_private'][d]
                     for d in DIMS] for r in rows])
    return dict(macro_MAE_raw=float(np.abs(err).mean()),
                macro_RMSE_raw=float(np.sqrt((err**2).mean(axis=0)).mean()),
                score_reward=float(np.mean([r['reward_components']['score_reward'] for r in rows])),
                ATL=float(np.mean([r['questions'] for r in rows])),
                failed_rate=float(np.mean([r['failed'] for r in rows])))


def group_headroom(greedy, sampled, k):
    """Train-only, whole-trajectory oracle is explicitly a privileged diagnostic."""
    by_user = defaultdict(list)
    for row in sampled:
        if row['split'] != 'train':
            raise ValueError('Oracle headroom analysis is Train-only')
        by_user[row['respondent_hash']].append(row)
    indexed = {r['respondent_hash']:r for r in greedy}
    if len(indexed) != len(greedy) or set(indexed) != set(by_user):
        raise ValueError('Greedy/sampled diagnostic cohorts differ')
    oracle = []; mean_gaps = []; oracle_gaps = []; deviations = []; sets = []
    for rid, values in by_user.items():
        if indexed[rid]['split'] != 'train' or len(values) != k:
            raise ValueError('Need K complete Train trajectories per respondent')
        if len({r['diagnostic_repeat'] for r in values}) != k:
            raise ValueError('Repeated sample identifier')
        if any(r['gold_raw_private'] != indexed[rid]['gold_raw_private'] for r in values):
            raise ValueError('Ground truth differs across paired histories')
        rewards = [r['reward_components']['score_reward'] for r in values]
        eligible = [i for i,r in enumerate(values) if not r['failed']]
        winner = max(eligible, key=lambda i: rewards[i]) if eligible else 0
        oracle.append(values[winner])
        reference = indexed[rid]['reward_components']['score_reward']
        mean_gaps.append(float(np.mean(rewards))-reference)
        oracle_gaps.append(rewards[winner]-reference)
        deviations.append(float(np.std(rewards)))
        sets.append(len({tuple(sorted(r['selected_items'])) for r in values}))
    per_repeat = [error_metrics([next(r for r in values if r['diagnostic_repeat']==repeat)
                                for values in by_user.values()]) for repeat in range(k)]
    return dict(n=len(greedy), K=k, greedy=error_metrics(greedy),
                sampled={key:float(np.mean([v[key] for v in per_repeat])) for key in per_repeat[0]},
                privileged_oracle=error_metrics(oracle),
                oracle_scope='Train-only analysis; choose one full trajectory by its true scoring reward. '
                             'Not an autonomous evaluation result or deployable selector.',
                mean_sampled_score_reward_minus_greedy=float(np.mean(mean_gaps)),
                mean_oracle_score_reward_minus_greedy=float(np.mean(oracle_gaps)),
                respondents_with_any_sample_better_than_greedy=sum(v>1e-8 for v in oracle_gaps),
                mean_group_score_std=float(np.mean(deviations)),
                zero_score_variance_group_rate=float(np.mean(np.array(deviations)<1e-8)),
                mean_unique_itemsets_per_group=float(np.mean(sets)),
                sampled_aggregation='Mean of per-repeat metrics, never average predictions or use oracle in Val')


def paired_sampling(candidate, baseline, replicates=5000):
    """Bootstrap respondents, retaining every fixed sampling repeat in each draw."""
    ids = sorted({r['respondent_hash'] for r in baseline})
    repeats = sorted({r['diagnostic_repeat'] for r in baseline})
    gold = {r['respondent_hash']:r['gold_raw_private'] for r in baseline}
    def arrays(rows):
        indexed = {(r['diagnostic_repeat'],r['respondent_hash']):r for r in rows}
        if len(indexed)!=len(rows) or set(indexed)!={(s,u) for s in repeats for u in ids}:
            raise ValueError('Sampling repetitions/cohort differ or have duplicates')
        if any(r['split']!='val' or r['gold_raw_private']!=gold[r['respondent_hash']] for r in rows):
            raise ValueError('Sampling split/gold mismatch')
        return np.array([[[indexed[s,u]['prediction_normalized'][d]*42-gold[u][d] for d in DIMS]
                          for u in ids] for s in repeats])
    candidate_error, baseline_error = arrays(candidate), arrays(baseline)
    def metrics(errors):
        return np.array([np.abs(errors).mean(),np.sqrt((errors**2).mean(axis=1)).mean()])
    actual = metrics(candidate_error)-metrics(baseline_error)
    rng=np.random.default_rng(2026);bootstrap=[]
    for _ in range(replicates):
        index=rng.integers(0,len(ids),len(ids))
        bootstrap.append(metrics(candidate_error[:,index])-metrics(baseline_error[:,index]))
    intervals=np.quantile(bootstrap,[.025,.975],axis=0)
    return dict(n=len(ids),K=len(repeats),delta_macro_MAE_raw=float(actual[0]),
        delta_macro_RMSE_raw=float(actual[1]),CI95_macro_MAE_raw=intervals[:,0].tolist(),
        CI95_macro_RMSE_raw=intervals[:,1].tolist(),bootstrap_replicates=replicates,
        bootstrap_unit='paired respondent; retain fixed repeats, mean per-repeat metrics; no Val oracle')
