"""Refit and evaluate baselines on exactly the random-SFT optimizer-visible records."""
import argparse,hashlib,json,time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from gencat.data import Dataset,DIMS,SCORE_MAX,dump
from gencat.agents import features
from gencat.aligned_baselines import fit_pcm,fit_ridge,fit_means
from gencat.irt import IRTPolicy
from gencat.irt_scoring import score_history
from gencat.rule_scoring import estimate_scores
from gencat.evaluation import collect
from gencat.env import parse_action

p=argparse.ArgumentParser();p.add_argument('--dataset',choices=['dass42','ipip50_100k'],required=True);a=p.parse_args()
ROOT=Path(__file__).resolve().parents[1]
configs={
'dass42':('data/processed/dass42','outputs/m2/random10_train_v1','outputs/m2/sft_qwen9_random10_fullparam_v1',246),
'ipip50_100k':('data/processed/ipip50_100k','outputs/ipip50_100k/random_train','outputs/ipip50_100k/random9_sft',781)}
data,train_source,sft,steps=configs[a.dataset];ds=Dataset(data)
old=ROOT/'outputs/val1000_20261116'/a.dataset;out=ROOT/'outputs/aligned_random10_20261117'/a.dataset;report=ROOT/'reports/aligned_random10_20261117'/a.dataset
out.mkdir(parents=True,exist_ok=True);report.mkdir(parents=True,exist_ok=True);start=time.time();status={'status':'running','dataset':a.dataset}
def stage(name):status.update(stage=name,elapsed_seconds=time.time()-start);dump(report/'status.json',status);print(name,flush=True)
try:
 stage('audit_shared_training_data')
 manifest=json.loads((ROOT/train_source/'verl/manifest.json').read_text());source=ROOT/train_source/'jsonl/train.jsonl'
 files=sorted((ROOT/train_source/'verl').glob('train-*.parquet'))
 ids=pd.concat([pd.read_parquet(f,columns=['respondent_hash']) for f in files],ignore_index=True)['respondent_hash'].tolist()
 assert len(ids)==len(set(ids))==len(ds.splits['train']) and set(ids)==set(ds.splits['train'])
 # verl DistributedSampler default seed=0, epoch=0, followed by local drop_last.
 sampler=torch.utils.data.DistributedSampler(ids,num_replicas=8,rank=0,shuffle=True,drop_last=True)
 assert sampler.seed==0;sampler.set_epoch(0)
 assert list(sampler)[:steps*16]==torch.randperm(len(ids),generator=torch.Generator().manual_seed(0)).tolist()[:len(ids)//8*8][0::8][:steps*16]
 indices=set()
 for rank in range(8):
  sampler=torch.utils.data.DistributedSampler(ids,num_replicas=8,rank=rank,shuffle=True,drop_last=True);sampler.set_epoch(0)
  used=list(sampler)[:steps*16];indices.update(used)
  state=torch.load(ROOT/sft/f'global_step_{steps}/data_{rank}.pt',map_location='cpu',weights_only=False)
  main=state['_snapshot']['_main_snapshot']
  assert main['_sampler_iter_state']['samples_yielded']==len(used)==steps*16
  assert main['_sampler_iter_yielded']==steps
 assert len(indices)==steps*128
 eligible={ids[i] for i in indices};records=[];digest=hashlib.sha256();train_digest=hashlib.sha256()
 with source.open('rb') as stream,(out/'shared_training_records_private.jsonl').open('w') as dest:
  for index,line in enumerate(stream):
   digest.update(line);ex=json.loads(line);rid=ex['metadata']['respondent_hash'];assert rid==ids[index]
   if rid not in eligible:continue
   history=[];asked=[]
   for m in ex['messages']:
    if m['role']=='assistant':
     action=parse_action(m['content'])
     if action['action']=='ASK':asked.append(action['item_id'])
    elif m['role']=='user':
     feedback=json.loads(m['content'])
     if feedback.get('event')=='ANSWER':history.append({k:feedback[k] for k in ['item_id','response']})
   assert len(history)==len(asked)==len(set(asked))==10
   assert asked==[h['item_id'] for h in history]
   assert all(h['response']==ds.responses_private[rid][h['item_id']] for h in history)
   terminal=parse_action(ex['messages'][-1]['content'])['scores']
   assert terminal=={d:round(ds.scores_private[rid][d]/SCORE_MAX,6) for d in DIMS}
   r=dict(id=rid,history=history,scores={d:terminal[d]*SCORE_MAX for d in DIMS})
   encoded=json.dumps(r,sort_keys=True,separators=(',',':'))+'\n';dest.write(encoded);train_digest.update(encoded.encode());records.append(r)
 assert digest.hexdigest()==manifest['jsonl_sha256']
 assert len(records)==len(eligible) and {r['id'] for r in records}==eligible
 audit=dict(dataset=a.dataset,nominal_train_n=len(ids),effective_train_n=len(records),questions_per_record=10,observed_answers=10*len(records),dropped_n=len(ids)-len(records),sft_updates=steps,global_batch_size=128,sampler_seed=0,epoch=0,source_jsonl_sha256=digest.hexdigest(),shared_records_sha256=train_digest.hexdigest(),training_ids_sha256=hashlib.sha256('\n'.join(sorted(eligible)).encode()).hexdigest(),label_precision='Identical to SFT gold targets: normalized to 6 decimals',verification='Parquet/JSONL row order identical; final dataloader state checked for all eight ranks; every visible answer checked against original record; no heldout fitting',irt_and_rules='Use only the shared observed item responses; reference total labels are available but not used by these estimators')
 dump(report/'training_alignment.json',audit)
 stage('fit_ridge_and_observed_means')
 weights=fit_ridge(records);means,counts=fit_means(records);np.savez(out/'ridge.npz',weights=weights);dump(out/'item_means.json',means);dump(report/'item_exposure.json',counts)
 stage('fit_mask_aware_pcm')
 model=fit_pcm(records);np.savez(out/'irt_model.npz',theta=model['theta'],prior=model['prior'],intercepts=model['intercepts']);dump(report/'irt_calibration.json',model['diagnostics'])
 del records
 cohort=set(ds.splits['val'][:1000]);runs={};sources={}
 def validate(rows):
  assert len(rows)==len({r['respondent_hash'] for r in rows})==1000 and {r['respondent_hash'] for r in rows}==cohort
  assert all(r['gold_raw_private']==ds.scores_private[r['respondent_hash']] for r in rows)
  return rows
 def load(folder,seed=11):
  path=old/folder/f'rows_seed{seed}_budget10_private.json'
  if not path.exists():path=old/folder/'rows_private.json'
  raw=path.read_bytes();sources[str(path.relative_to(ROOT))]=hashlib.sha256(raw).hexdigest()
  return validate(json.loads(raw))
 def history(row):
  h=row.get('history')
  if h is None:
   h=[]
   for step in row['trajectory']:
    if not step['valid']:continue
    act=parse_action(step['raw_output'])
    if act['action']=='ASK':h.append(dict(item_id=act['item_id'],response=ds.responses_private[row['respondent_hash']][act['item_id']]))
  assert len(h)==row['questions_asked'] and len({x['item_id'] for x in h})==len(h)
  return h
 def score_rows(base,method):
  rows=[]
  for b in base:
   assert not b['failed'];h=history(b)
   if method=='ridge':pred=dict(zip(DIMS,np.clip(features([{'history':h}])@weights,0,1)[0].tolist()))
   elif method=='irt':pred,_=score_history(model,h,'posterior_mean')
   else:pred,_=estimate_scores({x['item_id']:x['response'] for x in h},means,method)
   rows.append(dict(respondent_hash=b['respondent_hash'],prediction_normalized=pred,gold_raw_private=b['gold_raw_private'],questions_asked=len(h),failed=False,history=h,selected_items=[x['item_id'] for x in h]))
  return validate(rows)
 stage('evaluate_fixed_random_histories')
 for name,method in [('random_ridge','ridge'),('random_irt','irt'),('random_ridge_prorate','prorate'),('random_ridge_train_mean_impute','train_mean_impute')]:
  runs[name]=[]
  for seed in [11,22,33]:
   rows=score_rows(load('random_ridge',seed),method)
   (out/name).mkdir(exist_ok=True);dump(out/name/f'rows_seed{seed}_budget10_private.json',rows);runs[name].append(rows)
 for name in ['teacher9','random9','original9','original27','teacher9_random9']:runs[name]=[load(name)]
 for name in ['random9_random_scoring','teacher9_random_scoring','original9_random_scoring']:runs[name]=[load(name,s) for s in [11,22,33]]
 stage('evaluate_adaptive_irt_and_teacher_histories')
 policy=IRTPolicy(model,10);rows=[collect(ds,rid,policy) for rid in ds.splits['val'][:1000]];runs['irt']=[validate(rows)];(out/'irt').mkdir(exist_ok=True);dump(out/'irt/rows_seed11_budget10_private.json',rows)
 for name,method in [('teacher9_prorate','prorate'),('teacher9_train_mean_impute','train_mean_impute')]:runs[name]=[score_rows(runs['teacher9'][0],method)]
 stage('aggregate_and_paired_bootstrap')
 arrays={};results=[]
 def metrics(e):return np.array([(e**2).mean(),np.sqrt((e**2).mean(axis=1)).mean(),abs(e).mean()])
 for name,rowsets in runs.items():
  errors=[]
  for rows in rowsets:
   indexed={r['respondent_hash']:r for r in validate(rows)}
   errors.append([[indexed[rid]['prediction_normalized'][d]*SCORE_MAX-ds.scores_private[rid][d] for d in DIMS] for rid in sorted(cohort)])
  e=np.array(errors);arrays[name]=e
  results.append(dict(condition=name,n=1000,runs=len(rowsets),**dict(zip(['MSE','macro_RMSE','MAE'],map(float,metrics(e)))),ATL=float(np.mean([r['questions_asked'] for rows in rowsets for r in rows])),failed_rate=float(np.mean([r['failed'] for rows in rowsets for r in rows]))))
 pairs={};comparisons=[('teacher9','random_ridge'),('teacher9','irt'),('teacher9','random_ridge_prorate'),('teacher9','random_ridge_train_mean_impute'),('teacher9_random9','random9_random_scoring'),('random9_random_scoring','random_ridge'),('random9_random_scoring','random_irt'),('random9_random_scoring','original9_random_scoring'),('teacher9','random9')]
 for left,right in comparisons:
  ea,eb=arrays[left],arrays[right];rng=np.random.default_rng(2026);boot=[]
  for _ in range(5000):
   idx=rng.integers(0,1000,1000);boot.append(metrics(ea[:,idx])-metrics(eb[:,idx]))
  ci=np.quantile(boot,[.025,.975],axis=0);diff=metrics(ea)-metrics(eb)
  pairs[left+'_minus_'+right]={k:dict(delta=float(diff[j]),CI95=ci[:,j].tolist()) for j,k in enumerate(['MSE','macro_RMSE','MAE'])}
 payload=dict(dataset=a.dataset,split='val',n=1000,results=results,paired=pairs,training_alignment=audit,source_sha256=sources,bootstrap=dict(unit='respondent',replicates=5000,seed=2026))
 dump(report/'summary.json',payload);dump(out/'summary.json',payload)
 status.update(status='complete',elapsed_seconds=time.time()-start);dump(report/'status.json',status);print(json.dumps(results),flush=True)
except Exception as e:status.update(status='failed',error=str(e));dump(report/'status.json',status);raise
