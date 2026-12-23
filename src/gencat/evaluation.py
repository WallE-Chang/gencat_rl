import json
import time
from pathlib import Path
import numpy as np
from .data import SCORE_MAX, N_ITEMS, RESPONSE_MAX, DATASET_NAME, DIMS,dump
from .env import FullResponseCATEnv,ProtocolError

def collect(ds,rid,agent,max_questions=10):
    env=FullResponseCATEnv(ds,max_questions); state=env.reset(rid); steps=[]; failed=False
    while True:
        for attempt in range(2):
            call_start=time.perf_counter()
            raw,usage=agent.act(state)
            usage=dict(usage,call_wall_seconds=time.perf_counter()-call_start)
            entry={'model_observation':state,'raw_output':raw,'usage':usage,'retry':attempt,'forced_stop':state['must_stop']}
            try:
                new,done,info=env.step(raw); entry['valid']=True; steps.append(entry)
                state=new; prediction=json.loads(raw).get('scores'); break
            except ProtocolError as e:
                entry.update(valid=False,error=str(e)); steps.append(entry)
        else:
            prediction,info=env.fail(); failed=True; break
        if done: break
    return {'respondent_hash':rid,'prediction_normalized':prediction,'gold_raw_private':ds.scores_private[rid],'questions_asked':info['questions_asked'],'reward_private':info,'failed':failed,'trajectory':steps}

def summarize(rows,ds):
    pred=np.array([[r['prediction_normalized'][d]*SCORE_MAX for d in DIMS] for r in rows]); gold=np.array([[r['gold_raw_private'][d] for d in DIMS] for r in rows]); err=pred-gold
    lengths=np.array([r['questions_asked'] for r in rows]); sd=np.array([ds.train_stats['std'][d] for d in DIMS])
    usage=[s['usage'] for r in rows for s in r['trajectory']]
    result={'n':len(rows),'MAE_raw':dict(zip(DIMS,np.abs(err).mean(0).tolist())),'RMSE_raw':dict(zip(DIMS,np.sqrt((err**2).mean(0)).tolist())),'MAE_standardized':dict(zip(DIMS,(np.abs(err)/sd).mean(0).tolist())),'RMSE_standardized':dict(zip(DIMS,np.sqrt(((err/sd)**2).mean(0)).tolist())),'macro_MAE_raw':float(np.abs(err).mean()),'macro_RMSE_raw':float(np.sqrt((err**2).mean(0)).mean()),'ATL':float(lengths.mean()),'length_percentiles':np.percentile(lengths,[50,90,95]).tolist(),'zero_question_rate':float((lengths==0).mean()),'under5_rate':float((lengths<5).mean()),'cap_rate':float((lengths==10).mean()),'failed_rate':float(np.mean([r['failed'] for r in rows])),'invalid_output_rate':sum(not s['valid'] for r in rows for s in r['trajectory'])/max(len(usage),1),'prompt_tokens':sum(u['prompt_tokens'] for u in usage),'completion_tokens':sum(u['completion_tokens'] for u in usage),'reasoning_tokens':None if any(u['reasoning_tokens'] is None for u in usage) else sum(u['reasoning_tokens'] for u in usage),'inference_seconds':sum(u['latency_s'] for u in usage),'api_cost':0,'gpu_price_per_hour':None,'gpu_cost':None}
    result['api_cost']=None if any(u.get('api_cost',0) is None for u in usage) else sum(u.get('api_cost',0) for u in usage)
    result['transport_failures_without_usage']=sum(len(u.get('transport_failures',[])) for u in usage)
    result['agent_call_wall_seconds']=sum(u.get('call_wall_seconds',u['latency_s']) for u in usage)
    result['max_prompt_tokens']=max((u['prompt_tokens'] for u in usage),default=0)
    result['max_inference_sequence_tokens']=max((u['prompt_tokens']+u['completion_tokens'] for u in usage),default=0)
    result['episode_completion_tokens']=[sum(s['usage']['completion_tokens'] for s in r['trajectory']) for r in rows]
    result['early_stop_rate']=float((lengths<10).mean())
    failed=np.array([r['failed'] for r in rows],dtype=bool)
    result['valid_early_stop_rate']=float(((lengths<10)&~failed).mean())
    result['failed_before_cap_rate']=float(((lengths<10)&failed).mean())
    # Respondent bootstrap, never trajectory/token bootstrap.
    rng=np.random.default_rng(2026)
    bootstrap=[np.sqrt((err[rng.integers(0,len(rows),len(rows))]**2).mean(0)).mean() for _ in range(1000)]
    result['macro_RMSE_raw_bootstrap95']=np.quantile(bootstrap,[.025,.975]).tolist()
    thinking_usage=[u for u in usage if u.get('thinking_mode')=='on']
    if thinking_usage:
        local=[u for u in thinking_usage if 'reasoning_completed' in u]
        if local:
            result['reasoning_unclosed_calls']=sum(not u['reasoning_completed'] for u in local)
            result['reasoning_budget_hit_calls']=sum(u['reasoning_tokens']==u['thinking_budget'] for u in local)
            result['max_reasoning_tokens']=max(u['reasoning_tokens'] for u in local)
            result['reasoning_budget_violations']=sum(u['reasoning_tokens']>u['thinking_budget'] for u in local)
            result['generated_token_partition_verified']=all(u['completion_tokens']==u['reasoning_tokens']+u['reasoning_end_tokens']+u['answer_tokens'] for u in local)
            result['answer_segment_tokens']=sum(u['answer_tokens'] for u in local)
            result['reasoning_end_tokens']=sum(u['reasoning_end_tokens'] for u in local)
    result['score_quantile_groups']={} 
    for j,d in enumerate(DIMS):
        train=np.array([ds.scores_private[r][d] for r in ds.splits['train']]); cuts=np.quantile(train,[.2,.8]); groups=np.digitize(gold[:,j],cuts)
        result['score_quantile_groups'][d]={str(k):{'n':int((groups==k).sum()),'MAE_raw':float(np.abs(err[groups==k,j]).mean()) if (groups==k).any() else None} for k in range(3)}
    return result


def collect_batched(ds,ids,agent,batch_size=8,max_questions=10):
    """Independent envs; only public states reach act_many. Yield finished rows."""
    for offset in range(0,len(ids),batch_size):
        chunk=ids[offset:offset+batch_size]
        envs=[FullResponseCATEnv(ds,max_questions) for _ in chunk]
        states=[env.reset(rid) for env,rid in zip(envs,chunk)]
        steps=[[] for _ in chunk]; retries=[0]*len(chunk); active=list(range(len(chunk)))
        while active:
            responses=agent.act_many([states[i] for i in active])
            if len(responses)!=len(active): raise RuntimeError('backend batch cardinality mismatch')
            pending=[]
            for i,(raw,usage) in zip(active,responses):
                entry={'model_observation':states[i],'raw_output':raw,'usage':usage,'retry':retries[i],'forced_stop':states[i]['must_stop']}
                failed=False
                try:
                    state,done,info=envs[i].step(raw); entry['valid']=True
                    steps[i].append(entry); states[i]=state; retries[i]=0
                    prediction=json.loads(raw).get('scores')
                except ProtocolError as exc:
                    entry.update(valid=False,error=str(exc)); steps[i].append(entry); retries[i]+=1
                    if retries[i]<2: pending.append(i); continue
                    prediction,info=envs[i].fail(); failed=True; done=True
                if done:
                    yield {'respondent_hash':chunk[i],'prediction_normalized':prediction,'gold_raw_private':ds.scores_private[chunk[i]],'questions_asked':info['questions_asked'],'reward_private':info,'failed':failed,'trajectory':steps[i]}
                else: pending.append(i)
            active=pending
