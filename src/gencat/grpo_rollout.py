"""Whole-episode rollout with exact append-only token prefixes and private rewards."""
import json
import math
from .env import FullResponseCATEnv,ProtocolError
from .multiturn import initial_messages,answer_feedback,INFO_PROMPT
from .data import SCORE_MAX


def forced_score_mask(ids,tokenizer):
    text=tokenizer.decode(ids,skip_special_tokens=True)
    boundary=text.index('"scores"')+len('"scores"')
    start=text.index(':',boundary)+1
    while text[start].isspace():start+=1
    _,size=json.JSONDecoder().raw_decode(text[start:]);end=start+size
    mask=[];previous=0
    for i,token in enumerate(ids):
        position=len(tokenizer.decode(ids[:i+1],skip_special_tokens=True))
        mask.append(int((previous>=start and position<=end and position>previous) or token==tokenizer.eos_token_id))
        previous=position
    return mask


async def episode(ds,rid,tokenizer,generate,sampling_params,max_questions=10,reward_config=None,rollout_split='train'):
    if rollout_split not in ('train','val','test') or rid not in ds.splits[rollout_split]:
        raise ValueError(f'Rollout respondent must belong to the {rollout_split.title()} split')
    env=FullResponseCATEnv(ds,max_questions=max_questions,**(reward_config or {}));state=env.reset(rid)
    messages=initial_messages(state,INFO_PROMPT)
    def render():return tokenizer.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,
        enable_thinking=False,preserve_thinking=False,return_dict=False)
    prompt=render();ids=list(prompt);mask=[];logprobs=[];steps=[];retries=0;failed=False
    for turn in range(24):
        input_tokens=len(ids)
        output=await generate(ids,dict(sampling_params,max_tokens=256))
        tokens=list(output.token_ids)
        if not tokens or output.log_probs is None or len(output.log_probs)!=len(tokens):raise ValueError('Missing actual rollout tokens/logprobs')
        assert all(math.isfinite(p) for p in output.log_probs)
        raw=tokenizer.decode(tokens,skip_special_tokens=True)
        forced=state['must_stop'];policy=[1]*len(tokens)
        try:
            if '<think>' in raw or '</think>' in raw:raise ProtocolError('Unexpected Thinking')
            new,done,info=env.step(raw)
            if forced and done:policy=forced_score_mask(tokens,tokenizer)
            valid=True
        except ProtocolError as exc:
            valid=False;done=False;info={};error=str(exc)
        ids.extend(tokens);mask.extend(policy);logprobs.extend(output.log_probs)
        steps.append({'raw_output':raw,'valid':valid,'forced_stop':forced,'response_start':len(mask)-len(tokens),'generated_tokens':len(tokens),
                      'policy_tokens':sum(policy),'environment_tokens':0,'prompt_tokens':input_tokens})
        if valid:
            messages.append({'role':'assistant','content':raw});state=new;retries=0
            if done:break
            messages.append(answer_feedback(state))
        else:
            retries+=1
            if retries>=2:
                _,info=env.fail();failed=True;break
            messages.extend([{'role':'assistant','content':raw},{'role':'user','content':json.dumps(
                {'event':'PROTOCOL_ERROR','error':error,'must_stop':state['must_stop'],'instruction':'Return a valid legal action.'})}])
        next_ids=render()
        if next_ids[:len(ids)]!=ids:
            _,info=env.fail();failed=True;break
        delta=next_ids[len(ids):];ids.extend(delta);mask.extend([0]*len(delta));logprobs.extend([0.0]*len(delta))
        steps[-1]['environment_tokens']=len(delta)
        if len(ids)-len(prompt)>3500:
            _,info=env.fail();failed=True;break
    else:
        _,info=env.fail();failed=True
    assert len(ids)-len(prompt)==len(mask)==len(logprobs)
    assert sum(mask)>0 and len(ids)-len(prompt)<=4096
    selected=[json.loads(s['raw_output'])['item_id'] for s in steps if s['valid'] and json.loads(s['raw_output'])['action']=='ASK']
    prediction=({d:ds.train_stats['mean'][d]/SCORE_MAX for d in ds.train_stats['mean']} if failed
                else json.loads(steps[-1]['raw_output'])['scores'])
    return {'prompt_ids':prompt,'response_ids':ids[len(prompt):],'response_mask':mask,
            'response_logprobs':logprobs,'reward_score':info['reward'],'num_turns':len(steps),
            'audit':{'respondent_hash':rid,'split':rollout_split,'questions':info['questions_asked'],
                     'selected_items':selected,'prediction_normalized':prediction,'gold_raw_private':ds.scores_private[rid],
                     'reward':info['reward'],'reward_components':info,
                     'reward_config':{'max_questions':env.max_questions,'cost':env.cost,'eta':env.eta,
                                      'reward_version':env.reward_version,'min_score_reward':env.min_score_reward},
                     'failed':failed,'steps':steps,'policy_tokens':sum(mask),
                     'masked_context_tokens':len(mask)-sum(mask),'thinking_mode':'off'}}
