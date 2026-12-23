"""Train-only, respondent-balanced question-set concentration shaping."""
from collections import OrderedDict, defaultdict
import hashlib
import json
import math

import numpy as np

from gencat.data import ITEM_IDS


class ConcentrationPenalty:
    version = 'question_set_concentration_v1'

    def __init__(self, train_ids, k=16, coefficient=.05, threshold=.6, window_size=512,
                 version='question_set_concentration_v1', current_batch_weight=None):
        if not math.isfinite(coefficient) or coefficient < 0:
            raise ValueError('Invalid concentration coefficient')
        if not math.isfinite(threshold) or not 0 <= threshold < 1:
            raise ValueError('Concentration threshold must be in [0,1)')
        if k < 2 or window_size < 2:
            raise ValueError('Need K>=2 and at least two reference respondents')
        if version not in ('question_set_concentration_v1','question_set_concentration_v2'):
            raise ValueError('Unknown concentration reward version')
        self.version=version
        if version=='question_set_concentration_v1':
            if current_batch_weight is not None:
                raise ValueError('Batch weighting requires concentration v2')
            self.current_batch_weight=0.
        else:
            self.current_batch_weight=.8 if current_batch_weight is None else float(current_batch_weight)
            if not math.isfinite(self.current_batch_weight) or not 0<=self.current_batch_weight<=1:
                raise ValueError('Current batch weight must be finite in [0,1]')
        self.train_ids = set(train_ids)
        self.parameters = dict(k=k, coefficient=coefficient, threshold=threshold, window_size=window_size)
        if version=='question_set_concentration_v2':
            self.parameters.update(version=version,current_batch_weight=self.current_batch_weight)
        self.window = OrderedDict()
        self.last_step = 0

    @staticmethod
    def canonical(items):
        if len(items) != len(set(items)) or not set(items) <= set(ITEM_IDS):
            raise ValueError('Invalid question set')
        return tuple(sorted(items))

    def state_dict(self):
        return dict(version=self.version, parameters=self.parameters, last_step=self.last_step,
                    window=[[rid, [list(s) for s in sets]] for rid, sets in self.window.items()])

    def digest(self):
        return hashlib.sha256(json.dumps(self.state_dict(), sort_keys=True).encode()).hexdigest()

    def load_state_dict(self, state):
        if state['version'] != self.version or state['parameters'] != self.parameters:
            raise ValueError('Concentration checkpoint configuration mismatch')
        window = OrderedDict()
        for rid, sets in state['window']:
            if rid not in self.train_ids or rid in window or not sets:
                raise ValueError('Invalid respondent in concentration checkpoint')
            window[rid] = [self.canonical(s) for s in sets]
        if len(window) > self.parameters['window_size']:
            raise ValueError('Concentration checkpoint exceeds window size')
        self.window, self.last_step = window, int(state['last_step'])

    @staticmethod
    def cross_respondent_similarity(records, reference):
        """Respondents have equal mass; exclude every trajectory of the candidate user."""
        if not reference:
            return np.zeros(len(records)),np.zeros(len(records),dtype=bool)
        ref_ids,ref_sets,weights=[],[],[]
        for rid,sets in reference.items():
            for itemset in sets:
                ref_ids.append(rid);ref_sets.append(itemset);weights.append(1/len(sets))
        def indicators(sets):
            return np.array([[q in s for q in ITEM_IDS] for s in sets],dtype=np.float64)
        left=indicators([ConcentrationPenalty.canonical(r['selected_items']) for r in records])
        right=indicators(ref_sets)
        intersections=left@right.T
        unions=left.sum(1)[:,None]+right.sum(1)[None,:]-intersections
        jaccard=np.divide(intersections,unions,out=np.ones_like(unions),where=unions!=0)
        included=np.array([[r['respondent_hash']!=rid for rid in ref_ids] for r in records])
        weighted=included*np.asarray(weights)[None,:]
        denominator=weighted.sum(1)
        similarities=np.divide((jaccard*weighted).sum(1),denominator,
                               out=np.zeros(len(records)),where=denominator>0)
        return similarities,denominator>0

    def apply(self, records, step):
        if step != self.last_step + 1:
            raise ValueError('Concentration updates must be consecutive and exactly once')
        groups = defaultdict(list)
        for record in records:
            if record['split'] != 'train' or record['respondent_hash'] not in self.train_ids:
                raise ValueError('Concentration statistics require Train respondents')
            self.canonical(record['selected_items'])
            groups[record['group_uid']].append(record)
        seen = set()
        for group in groups.values():
            ids = {r['respondent_hash'] for r in group}
            if len(group) != self.parameters['k'] or len(ids) != 1:
                raise ValueError('Expected exactly K trajectories of one respondent per group')
            if len({r['episode_seed'] for r in group}) != len(group):
                raise ValueError('Episode seeds must be independent within each group')
            rid = next(iter(ids))
            if rid in seen:
                raise ValueError('Duplicate respondent groups in one update')
            seen.add(rid)

        # One immutable reference pool for the entire update. New observations of
        # a respondent replace their old observations, preventing K-weight bias.
        reference = OrderedDict((rid, sets) for rid, sets in self.window.items() if rid not in seen)
        current=OrderedDict()
        for group in groups.values():
            sets = [self.canonical(r['selected_items']) for r in group if not r['failed']]
            if sets:
                reference[group[0]['respondent_hash']] = sets
                current[group[0]['respondent_hash']] = sets
        while len(reference) > self.parameters['window_size']:
            reference.popitem(last=False)
        if len(seen) > self.parameters['window_size']:
            raise ValueError('Window must cover every respondent of the current batch')

        history_similarities,history_available=self.cross_respondent_similarity(records,reference)
        batch_similarities,batch_available=self.cross_respondent_similarity(records,current)
        similarities=history_similarities
        if self.version=='question_set_concentration_v2':
            alpha=self.current_batch_weight
            similarities=alpha*batch_similarities+(1-alpha)*history_similarities
            # When only one source has eligible other respondents, use that
            # source at full weight rather than artificially diluting the signal.
            similarities=np.where(~batch_available,history_similarities,similarities)
            similarities=np.where(~history_available,batch_similarities,similarities)
        penalties = self.parameters['coefficient'] * np.clip(
            (similarities - self.parameters['threshold']) / (1-self.parameters['threshold']), 0, 1)
        penalties = np.where([r['failed'] for r in records], 0, penalties)
        before = self.digest()
        self.window, self.last_step = reference, step
        by_group = defaultdict(list)
        for record, penalty in zip(records, penalties):
            by_group[record['group_uid']].append(float(penalty))
        counts = defaultdict(int)
        for record in records:
            counts[self.canonical(record['selected_items'])] += 1
        metrics = {
            'concentration/window_respondents': len(reference),
            'concentration/unique_itemsets': len(counts),
            'concentration/top_itemset_fraction': max(counts.values()) / len(records),
            'concentration/groups_with_penalty_variation': np.mean([np.ptp(v) > 1e-9 for v in by_group.values()]),
            'concentration/groups_with_one_itemset': np.mean([
                len({self.canonical(r['selected_items']) for r in group}) == 1 for group in groups.values()]),
            'concentration/mean_group_penalty_std':np.mean([np.std(v) for v in by_group.values()]),
        }
        for name,values in [('current_batch_similarity',batch_similarities),('history_similarity',history_similarities)]:
            for suffix,value in [('mean',np.mean(values)),('min',np.min(values)),('max',np.max(values))]:
                metrics[f'concentration/{name}/{suffix}']=float(value)
        return dict(penalties=penalties.tolist(), similarities=similarities.tolist(), metrics=metrics,
                    current_batch_similarities=batch_similarities.tolist(),history_similarities=history_similarities.tolist(),
                    state_before_sha256=before, state_after_sha256=self.digest())
