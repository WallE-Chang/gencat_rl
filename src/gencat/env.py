import copy
import json
import math
from .data import SCORE_MAX, N_ITEMS, RESPONSE_MAX, DATASET_NAME, DIMS

class ProtocolError(ValueError): pass

def parse_action(raw):
    def pairs(entries):
        result={}
        for k,v in entries:
            if k in result: raise ProtocolError('duplicate JSON key')
            result[k]=v
        return result
    try: action=json.loads(raw,object_pairs_hook=pairs) if isinstance(raw,str) else copy.deepcopy(raw)
    except (ValueError,TypeError) as e: raise ProtocolError('invalid JSON') from e
    if not isinstance(action,dict): raise ProtocolError('object required')
    if action.get('action')=='ASK':
        if set(action)!={'action','item_id'} or not isinstance(action['item_id'],str): raise ProtocolError('ASK schema')
    elif action.get('action')=='STOP':
        if set(action)!={'action','scores'} or not isinstance(action['scores'],dict) or set(action['scores'])!=set(DIMS): raise ProtocolError('STOP schema')
        if any(type(v) not in (int,float) or not math.isfinite(v) or not 0<=v<=1 for v in action['scores'].values()): raise ProtocolError('scores must be finite [0,1]')
    else: raise ProtocolError('unknown action')
    return action

class FullResponseCATEnv:
    def __init__(self, dataset, max_questions=10, cost=.1, eta=.1,
                 reward_version='linear_v1', min_score_reward=.9):
        if not 0<=max_questions<=N_ITEMS: raise ValueError('question cap')
        if reward_version not in ('linear_v1', 'accuracy_gate_v2', 'score_only_v3'):
            raise ValueError(f'Unknown reward version: {reward_version}')
        if not math.isfinite(min_score_reward) or not -3 <= min_score_reward <= 1:
            raise ValueError('min_score_reward must be finite and within [-3, 1]')
        self.reward_version = reward_version
        self.min_score_reward = min_score_reward
        self.__dataset=dataset; self.max_questions=max_questions; self.cost=cost; self.eta=eta
        self.__active=False
    def reset(self,respondent_id):
        self.__answers=self.__dataset.responses_private[respondent_id]
        self.__gold=self.__dataset.scores_private[respondent_id]
        self.__history=[]; self.__done=False; self.__invalid=0; self.__active=True
        return self.public_state()
    def public_state(self):
        if not self.__active: raise RuntimeError('reset required')
        return copy.deepcopy({'item_bank':self.__dataset.items_public,'history':self.__history,'asked_count':len(self.__history),'remaining':N_ITEMS-len(self.__history),'max_questions':self.max_questions,'must_stop':len(self.__history)>=self.max_questions,'done':self.__done})
    def compute_terminal_reward(self,predicted_scores):
        scores=parse_action({'action':'STOP','scores':predicted_scores})['scores']
        errors=[(scores[d]*SCORE_MAX-self.__gold[d])/max(self.__dataset.train_stats['std'][d],1e-8) for d in DIMS]
        loss=sum(.5*e*e if abs(e)<=1 else abs(e)-.5 for e in errors)/len(DIMS)
        score_penalty = min(loss, 4)
        score_reward = 1 - score_penalty
        question_cost = self.cost * len(self.__history) / 10
        accuracy_qualified = score_reward >= self.min_score_reward
        applied_question_cost = question_cost
        question_bonus = 0.0
        if self.reward_version in ('accuracy_gate_v2', 'score_only_v3'):
            applied_question_cost = 0.0
            if self.reward_version == 'accuracy_gate_v2' and accuracy_qualified:
                # T_ref stays 10 for all caps. This equals cost * (1 - T/10)
                # at T_max=10 and remains nonnegative for larger caps.
                question_bonus = self.cost * (self.max_questions - len(self.__history)) / 10
        protocol_penalty = self.eta * self.__invalid
        return {
            'reward': score_reward - applied_question_cost + question_bonus - protocol_penalty,
            'reward_version': self.reward_version,
            'score_loss': loss,
            'score_penalty': score_penalty,
            'score_reward': score_reward,
            'question_cost': question_cost,
            'applied_question_cost': applied_question_cost,
            'question_bonus': question_bonus,
            'accuracy_qualified': int(accuracy_qualified),
            'min_score_reward': self.min_score_reward,
            'protocol_penalty': protocol_penalty,
            'failure_adjustment': 0.0,
            'questions_asked': len(self.__history),
            'invalid_actions': self.__invalid,
        }
    def step(self,model_action):
        if not self.__active or self.__done: raise RuntimeError('inactive episode')
        try:
            action=parse_action(model_action)
            if action['action']=='ASK':
                q=action['item_id']
                if len(self.__history)>=self.max_questions or q not in self.__answers or q in [h['item_id'] for h in self.__history]: raise ProtocolError('illegal ASK')
                item=next(x for x in self.__dataset.items_public if x['item_id']==q)
                self.__history.append({'item_id':q,'response':self.__answers[q],'question_text':item['question_text']})
                return self.public_state(),False,{}
            info=self.compute_terminal_reward(action['scores']); self.__done=True
            return self.public_state(),True,info
        except ProtocolError:
            self.__invalid+=1
            raise
    def fail(self):
        """After one failed retry, train-mean fallback with explicit failure reward."""
        scores={d:self.__dataset.train_stats['mean'][d]/SCORE_MAX for d in DIMS}
        self.__done=True
        info = self.compute_terminal_reward(scores)
        info['reward'] -= info['question_bonus']
        info['question_bonus'] = 0.0
        info['accuracy_qualified'] = 0
        info.update(failure_adjustment=-5.0-info['reward'], reward=-5.0, failed=True)
        return scores,info
