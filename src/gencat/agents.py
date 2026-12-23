"""Agents share act(public_state). Predictors never receive private records."""
import json
import hashlib
from pathlib import Path
import random
import time
import numpy as np
from .data import SCORE_MAX, N_ITEMS, RESPONSE_MAX, DATASET_NAME, DIMS,ITEM_IDS

def local_model_provenance(model_path):
    root=Path(model_path)
    names=['config.json','chat_template.jinja','LICENSE']
    index=root/'model.safetensors.index.json'
    names+=['model.safetensors.index.json'] if index.exists() else [p.name for p in sorted(root.glob('model*.safetensors'))]
    if len(names)==3:raise ValueError('No safetensors weights or weight index found')
    artifacts={}
    for name in names:
        with (root/name).open('rb') as stream:artifacts[name]=hashlib.file_digest(stream,'sha256').hexdigest()
    return {'path':model_path,'revision':'local checkpoint; upstream revision unavailable','artifact_sha256':artifacts}

def messages(state):
    if DATASET_NAME == 'ipip50':
        schema = json.dumps({'action':'STOP','scores':dict.fromkeys(DIMS,0.5)})
        instruction = ('Predict the full IPIP Big Five 50 scores from selected real answers. '
            'Responses: 1=Disagree, 3=Neutral, 5=Agree. Dimensions EXT=Extraversion, '
            'EST=Emotional Stability (higher means less neuroticism), AGR=Agreeableness, '
            'CSN=Conscientiousness, OPN=Intellect/Imagination. Each dimension has ten items. '
            'For ordinary items use response-1; for items marked reverse use 5-response. '
            'Sum each dimension (0..40), divide by 40, and output all five scores in [0,1]. '
            'Return only JSON: {"action":"ASK","item_id":"Q012"} or '+schema+'. '
            'Ask only unasked legal IDs; you may STOP early; must_stop=true requires STOP. '
            'Infer unasked responses only from observed history; no extra text.')
        return [{'role':'system','content':instruction}, {'role':'user','content':json.dumps(state)}]
    return [{'role':'system','content':'You perform research-only DASS-42 full-score prediction, not diagnosis. Responses use 1=not at all, 2=some, 3=considerable, 4=very much during the past week. Return exactly one JSON object: {"action":"ASK","item_id":"Q012"} or {"action":"STOP","scores":{"D":0.5,"A":0.5,"S":0.5}}. Scores are full 14-item dimension sums (subtract 1 per response), divided by 42, in [0,1]. Ask only unasked legal IDs. You may STOP early. When must_stop=true you MUST STOP with all scores. Infer unasked responses only from observed history; no extra text.'}, {'role':'user','content':json.dumps(state,ensure_ascii=False)}]

def features(states):
    x=np.zeros((len(states),2*N_ITEMS))
    for i,s in enumerate(states):
        for h in s['history']:
            j=ITEM_IDS.index(h['item_id']); x[i,j]=(h['response']-1)/(RESPONSE_MAX-1); x[i,j+N_ITEMS]=1
    return np.column_stack([np.ones(len(x)),x])

class RandomPredictor:
    def __init__(self,weights,seed,budget=10):
        self.weights=weights; self.rng=random.Random(seed); self.budget=budget
    def act(self,state):
        if len(state['history'])<self.budget and not state['must_stop']:
            asked={h['item_id'] for h in state['history']}
            return json.dumps({'action':'ASK','item_id':self.rng.choice([q for q in ITEM_IDS if q not in asked])}), {'prompt_tokens':0,'completion_tokens':0,'reasoning_tokens':0,'latency_s':0,'thinking_mode':'not_applicable'}
        pred=np.clip(features([state])@self.weights,0,1)[0]
        return json.dumps({'action':'STOP','scores':dict(zip(DIMS,pred.tolist()))}), {'prompt_tokens':0,'completion_tokens':0,'reasoning_tokens':0,'latency_s':0,'thinking_mode':'not_applicable'}

def fit_predictor(ds,seed=2026,subsets=4,ridge=1.):
    rng=random.Random(seed); xx=np.zeros((1+2*N_ITEMS,1+2*N_ITEMS)); xy=np.zeros((1+2*N_ITEMS,len(DIMS)))
    # Fit exclusively Train; independent random masks include required curve budgets.
    for rid in ds.splits['train']:
        states=[]
        for _ in range(subsets):
            qs=rng.sample(ITEM_IDS,rng.choice([0,2,4,6,8,10]))
            states.append({'history':[{'item_id':q,'response':ds.responses_private[rid][q]} for q in qs]})
        x=features(states); y=np.array([ds.scores_private[rid][d]/SCORE_MAX for d in DIMS])
        xx+=x.T@x; xy+=x.T@np.tile(y,(subsets,1))
    penalty=np.eye(1+2*N_ITEMS)*ridge; penalty[0,0]=0
    return np.linalg.solve(xx+penalty,xy)

class QwenAgent:
    def __init__(self,model_path,seed=2026,tensor_parallel_size=1,thinking_mode="off",thinking_budget=256,max_output_tokens=None,max_model_len=8192,gpu_memory_utilization=.65,max_num_seqs=256,generation_temperature=0,protocol_reject_instead_of_raise=False,tokenizer_path=None):
        from vllm import LLM,SamplingParams
        self.protocol_reject_instead_of_raise=protocol_reject_instead_of_raise
        self.thinking=thinking_mode=='on'; self.thinking_budget=thinking_budget
        if max_model_len is None:
            config=json.loads((Path(model_path)/'config.json').read_text())
            max_model_len=config.get('text_config',config)['max_position_embeddings']
        self.context_length=max_model_len
        extra={}
        if tokenizer_path is not None:extra['tokenizer']=tokenizer_path
        if self.thinking:
            from vllm.config import ReasoningConfig
            extra['reasoning_config']=ReasoningConfig(reasoning_start_str='<think>',reasoning_end_str='</think>')
        self.llm=LLM(model=model_path, dtype='bfloat16',tensor_parallel_size=tensor_parallel_size,gpu_memory_utilization=gpu_memory_utilization,max_model_len=max_model_len,max_num_seqs=max_num_seqs,seed=seed,enable_prefix_caching=True,enforce_eager=True,gdn_prefill_backend="triton",**extra)
        self.params=SamplingParams(temperature=generation_temperature,max_tokens=max_output_tokens if max_output_tokens is not None else (512 if self.thinking else 128),seed=seed,thinking_token_budget=thinking_budget if self.thinking else None)
        self.tokenizer=self.llm.get_tokenizer()
        self.chat_kwargs={'enable_thinking':self.thinking,'preserve_thinking':False}
        if self.thinking and 'resolved_reasoning_effort' in self.tokenizer.chat_template:
            self.chat_kwargs['reasoning_effort']='medium'
        self.model_provenance=local_model_provenance(model_path)
        self.model_provenance['effective_chat_template_sha256']=hashlib.sha256(self.tokenizer.chat_template.encode()).hexdigest()
        self.model_provenance['effective_tokenizer_path']=tokenizer_path or model_path
    def act(self,state):
        return self.act_many([state])[0]
    def act_many(self,states):
        return self.generate_conversations([messages(state) for state in states])
    def act_conversation(self,conversation):
        return self.generate_conversations([conversation])[0]
    def generate_conversations(self,batch,sampling_seeds=None):
        start=time.perf_counter()
        for conversation in batch:
            rendered=self.tokenizer.apply_chat_template(conversation,tokenize=False,add_generation_prompt=True,**self.chat_kwargs)
            if not rendered.endswith('<think>\n' if self.thinking else '<think>\n\n</think>\n\n'):
                raise RuntimeError('Actual template did not apply Non-thinking switch')
        params=self.params
        if sampling_seeds is not None:
            import copy
            if len(sampling_seeds)!=len(batch):raise ValueError('Seed/batch size mismatch')
            params=[]
            for seed in sampling_seeds:
                item=copy.deepcopy(self.params);item.seed=seed;params.append(item)
        outputs=self.llm.chat(batch,sampling_params=params,chat_template_kwargs=self.chat_kwargs,use_tqdm=False)
        elapsed=time.perf_counter()-start; results=[]
        for index,output in enumerate(outputs):
            completion=output.outputs[0]; text=completion.text
            accounting={}
            if self.thinking:
                from .thinking import split_thinking
                text,accounting=split_thinking(list(completion.token_ids),self.tokenizer)
                if accounting['reasoning_tokens']>self.thinking_budget:
                    raise RuntimeError('Observed reasoning count exceeds enforced budget')
            elif '<think>' in text or '</think>' in text:
                if not self.protocol_reject_instead_of_raise: raise RuntimeError('Non-thinking verification failed')
                text='';accounting={'nonthinking_violation':True}
            results.append((text,{'prompt_tokens':len(output.prompt_token_ids),'completion_tokens':len(completion.token_ids),'reasoning_tokens':None,'thinking_mode':'on' if self.thinking else 'off','thinking_effective':'unexpected_reasoning_rejected' if accounting.get('nonthinking_violation') else ('thinking_prefix_verified' if self.thinking else 'template_disabled_and_no_reasoning_tags_observed'),'latency_s':elapsed/len(batch),'model_provenance':self.model_provenance,'template_verified':True,'batch_size':len(batch),'batch_wall_seconds':elapsed,'latency_measurement':'equal_batch_wall_share','finish_reason':completion.finish_reason,'generation_temperature':self.params.temperature,'generation_seed':sampling_seeds[index] if sampling_seeds is not None else self.params.seed,'thinking_budget':self.thinking_budget if self.thinking else None,'max_output_tokens':self.params.max_tokens,'max_model_len':self.context_length,'chat_template_kwargs':self.chat_kwargs,**accounting}))
        return results
