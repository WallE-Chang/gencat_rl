"""Explicit system-bank / assistant-ASK / user-environment dialogue."""
import copy
import json
import time
from .agents import messages
from .data import DATASET_NAME
from .env import FullResponseCATEnv,ProtocolError,parse_action

FORMAT='system_bank_multiturn_v1'
INFO_PROMPT='information_selection_v2'
SELECTION_INSTRUCTION=(
    ' Your objective is accurate prediction of the full D/A/S scores using as few questions as needed, within the maximum budget. '
    'At every ASK, choose the unasked item you expect to reduce uncertainty about those scores the most, '
    'using the meanings and dimensions of the items and the real answers already observed in this conversation. '
    'Consider which score dimension or symptom pattern remains uncertain and which answer would be useful to resolve it. '
    'Do not mechanically ask the first N listed items or follow ascending item IDs. '
    'An item ID and its position in the list are identifiers, not evidence of informativeness. '
    'Do not merely permute a fixed list: reassess the next question after each real answer. '
    'An adjacent-numbered item remains allowed when useful; all unasked items remain legal. '
    'Do not output this assessment or explanations; return only the required ASK or STOP JSON.'
)

def initial_messages(state,prompt_version=FORMAT):
    instructions=messages(state)[0]['content']+' The entire item bank is provided once in this system message. Subsequent user messages are environment feedback containing only selected real answers. After ASK, wait for feedback. Maintain the asked history from the conversation.'
    if prompt_version==INFO_PROMPT:instructions+=SELECTION_INSTRUCTION.replace('D/A/S', 'Big Five').replace('symptom pattern', 'trait pattern') if DATASET_NAME=='ipip50' else SELECTION_INSTRUCTION
    elif prompt_version!=FORMAT:raise ValueError('Unknown prompt version')
    system={'instructions':instructions,'item_bank':state['item_bank'],'max_questions':state['max_questions']}
    start={'event':'START','asked_count':0,'remaining':state['remaining'],'must_stop':state['must_stop']}
    return [{'role':'system','content':json.dumps(system,ensure_ascii=False)}, {'role':'user','content':json.dumps(start)}]

def answer_feedback(state):
    answer=state['history'][-1]
    return {'role':'user','content':json.dumps({'event':'ANSWER', 'item_id':answer['item_id'],'response':answer['response'],
                                               'asked_count':state['asked_count'],'remaining':state['remaining'],
                                               'must_stop':state['must_stop']},ensure_ascii=False)}

def collect_multiturn(ds,rid,agent,max_questions=10,prompt_version=FORMAT):
    env=FullResponseCATEnv(ds,max_questions);state=env.reset(rid)
    conversation=initial_messages(state,prompt_version);steps=[];failed=False
    while True:
        for attempt in range(2):
            start=time.perf_counter();raw,usage=agent.act_conversation(copy.deepcopy(conversation))
            usage=dict(usage,call_wall_seconds=time.perf_counter()-start)
            entry={'model_observation':copy.deepcopy(conversation),'raw_output':raw,'usage':usage,'retry':attempt,'forced_stop':state['must_stop']}
            try:
                new,done,info=env.step(raw);action=parse_action(raw);entry['valid']=True;steps.append(entry)
                conversation.append({'role':'assistant','content':raw});state=new
                if not done: conversation.append(answer_feedback(state))
                prediction=action.get('scores');break
            except ProtocolError as error:
                entry.update(valid=False,error=str(error));steps.append(entry)
        else:
            prediction,info=env.fail();failed=True;break
        if done: break
    return {'respondent_hash':rid,'conversation_format':FORMAT,'prompt_version':prompt_version,'messages':conversation,'prediction_normalized':prediction,
            'gold_raw_private':ds.scores_private[rid],'questions_asked':info['questions_asked'],'reward_private':info,
            'failed':failed,'trajectory':steps}


def collect_multiturn_batched(ds,ids,agent,batch_size=128,max_questions=10,sampling_seed=None,prompt_version=FORMAT):
    for offset in range(0,len(ids),batch_size):
        chunk=ids[offset:offset+batch_size];envs=[FullResponseCATEnv(ds,max_questions) for _ in chunk]
        states=[env.reset(rid) for env,rid in zip(envs,chunk)]
        conversations=[initial_messages(state,prompt_version) for state in states]
        steps=[[] for _ in chunk];retries=[0]*len(chunk);active=list(range(len(chunk)))
        while active:
            batch=[copy.deepcopy(conversations[i]) for i in active]
            if sampling_seed is None:responses=agent.generate_conversations(batch)
            else:
                import hashlib
                seeds=[int.from_bytes(hashlib.sha256(f'{sampling_seed}:{chunk[i]}:{len(steps[i])}'.encode()).digest()[:4],'big') for i in active]
                responses=agent.generate_conversations(batch,sampling_seeds=seeds)
            if len(responses)!=len(active):raise RuntimeError('Batch cardinality mismatch')
            pending=[]
            for i,(raw,usage) in zip(active,responses):
                entry={'model_observation':copy.deepcopy(conversations[i]),'raw_output':raw,'usage':usage,'retry':retries[i],'forced_stop':states[i]['must_stop']}
                failed=False
                try:
                    state,done,info=envs[i].step(raw);action=parse_action(raw);entry['valid']=True;steps[i].append(entry)
                    conversations[i].append({'role':'assistant','content':raw});states[i]=state;retries[i]=0
                    if not done:conversations[i].append(answer_feedback(state))
                    prediction=action.get('scores')
                except ProtocolError as error:
                    entry.update(valid=False,error=str(error));steps[i].append(entry);retries[i]+=1
                    if retries[i]<2:pending.append(i);continue
                    prediction,info=envs[i].fail();failed=True;done=True
                if done:
                    yield {'respondent_hash':chunk[i],'conversation_format':FORMAT,'prompt_version':prompt_version,'messages':conversations[i],
                           'prediction_normalized':prediction,'gold_raw_private':ds.scores_private[chunk[i]],
                           'questions_asked':info['questions_asked'],'reward_private':info,'failed':failed,'trajectory':steps[i]}
                else:pending.append(i)
            active=pending
