"""One Train-only score-supervision example from a real policy trajectory."""
import copy
import json
from .data import SCORE_MAX, N_ITEMS, RESPONSE_MAX, DATASET_NAME, DIMS
from .env import parse_action


def build_score_example(ds,row,allow_thinking_teacher=False):
    rid=row['respondent_hash']
    if rid not in ds.splits['train'] or rid in ds.splits['val'] or rid in ds.splits['test']:
        raise ValueError('Only Train respondent trajectories may become SFT data')
    if row['failed']: raise ValueError('Cannot preview a failed policy trajectory')
    if not row['trajectory']: raise ValueError('Empty trajectory')
    teacher_modes={step['usage']['thinking_mode'] for step in row['trajectory']}
    if teacher_modes!={'off'} and not (allow_thinking_teacher and teacher_modes=={'on'}):
        raise ValueError('Non-thinking trajectory required unless thinking teacher explicitly allowed')
    terminal=row['trajectory'][-1]
    if not terminal['valid'] or parse_action(terminal['raw_output'])['action']!='STOP':
        raise ValueError('Missing valid terminal STOP')
    from .multiturn import FORMAT,initial_messages
    from .env import FullResponseCATEnv
    if row.get('conversation_format')!=FORMAT:
        raise ValueError('Explicit multi-turn rollout required; flattened snapshots are not accepted')
    dialogue=row['messages']
    system=json.loads(dialogue[0]['content'])
    cap=system['max_questions']
    expected_start=initial_messages(FullResponseCATEnv(ds,cap).reset(rid),row.get('prompt_version',FORMAT))
    if dialogue[:2]!=expected_start: raise ValueError('System bank or start message mismatch')
    history=[];asked=[];position=2
    while position<len(dialogue)-1:
        assistant,feedback=dialogue[position:position+2]
        if assistant['role']!='assistant' or feedback['role']!='user': raise ValueError('Expected assistant ASK / user real answer alternation')
        action=parse_action(assistant['content'])
        if action['action']!='ASK' or action['item_id'] in asked: raise ValueError('Invalid or repeated ASK')
        q=action['item_id'];answer=json.loads(feedback['content'])
        if q not in ds.responses_private[rid] or answer.get('item_id')!=q or answer.get('response')!=ds.responses_private[rid][q]:
            raise ValueError('Not a real stored answer')
        asked.append(q)
        expected={'event':'ANSWER','item_id':q,'response':ds.responses_private[rid][q],
                  'asked_count':len(asked),'remaining':N_ITEMS-len(asked),'must_stop':len(asked)>=cap}
        if answer!=expected: raise ValueError('Unexpected feedback fields or counters')
        item=next(item for item in ds.items_public if item['item_id']==q)
        history.append({'item_id':q,'response':answer['response'],'question_text':item['question_text']})
        position+=2
    if len(asked)>cap or len(asked)!=row['questions_asked']: raise ValueError('Question count mismatch')
    if dialogue[-1]!={'role':'assistant','content':terminal['raw_output']}:
        raise ValueError('Terminal message mismatch')
    # Every model call must use the progressively extended conversation.
    position=2
    for step in row['trajectory']:
        if step['model_observation']!=dialogue[:position]: raise ValueError('Actual model-call prefix mismatch')
        if step['valid']:
            if dialogue[position]['content']!=step['raw_output']: raise ValueError('Model action mismatch')
            position+=2 if parse_action(step['raw_output'])['action']=='ASK' else 1
    if position!=len(dialogue): raise ValueError('Incomplete dialogue audit')
    prompt=copy.deepcopy(dialogue[:-1])
    raw_gold=ds.scores_private[rid]
    target={'action':'STOP','scores':{d:round(raw_gold[d]/SCORE_MAX,6) for d in DIMS}}
    example={'metadata':{'dataset_sha256':ds.manifest['sha256'],'split':'train','respondent_hash':rid,
                         'label_source':'real_full_'+DATASET_NAME+'_score','thinking_mode':'off','teacher_thinking_mode':next(iter(teacher_modes)),
                         'questions_asked':len(asked),'conversation_format':FORMAT,'prompt_version':row.get('prompt_version',FORMAT),'score_normalization':f'zero-based raw / {SCORE_MAX}; rounded to 6 decimals'},
             'messages':prompt+[{'role':'assistant','content':json.dumps(target,ensure_ascii=False)}],
             'loss_masking':'final_assistant_completion_only; includes score JSON, STOP and end-of-turn; all prompt tokens -100'}
    audit={'respondent_hash':rid,'split':'train','trajectory':[{'action':{'action':'ASK','item_id':h['item_id']},'response':h['response'],'question_text':h['question_text'],'policy_loss':False} for h in history],
           'original_model_terminal_action':parse_action(terminal['raw_output']),
           'true_full_raw_scores_private':raw_gold,'replacement_target':target,'terminal_was_forced':terminal['forced_stop']}
    return example,audit


def tokenize_score_example(example,tokenizer):
    kw={'enable_thinking':False,'preserve_thinking':False,'return_dict':False}
    prefix=tokenizer.apply_chat_template(example['messages'][:-1],tokenize=True,add_generation_prompt=True,**kw)
    full=tokenizer.apply_chat_template(example['messages'],tokenize=True,add_generation_prompt=False,**kw)
    if full[:len(prefix)]!=prefix: raise ValueError('Training prefix differs from inference prompt')
    labels=[-100]*len(prefix)+full[len(prefix):]
    if not full[len(prefix):]: raise ValueError('Empty training target')
    return {'input_ids':full,'attention_mask':[1]*len(full),'labels':labels,
            'prompt_tokens':len(prefix),'supervised_tokens':len(full)-len(prefix),
            'supervised_text':tokenizer.decode(full[len(prefix):],skip_special_tokens=False)}
