import argparse
import csv
import json
import time
from pathlib import Path
import numpy as np
from gencat.data import SCORE_MAX,DIMS, Dataset,dump
from gencat.agents import RandomPredictor,QwenAgent,fit_predictor
from gencat.evaluation import collect,summarize
from gencat.multiturn import FORMAT, INFO_PROMPT, collect_multiturn, collect_multiturn_batched
def main():
    p=argparse.ArgumentParser(); p.add_argument("--config"); p.add_argument("--num-shards",type=int,default=1); p.add_argument("--shard-index",type=int,default=0); p.add_argument("--max-output-tokens",type=int); p.add_argument("--max-model-len",type=int,default=8192); p.add_argument("--gpu-memory-utilization",type=float,default=.65); p.add_argument("--max-num-seqs",type=int,default=256); p.add_argument("--thinking-mode",choices=["off","on"],default="off"); p.add_argument("--thinking-budget",type=int,default=256); p.add_argument('--batch-size',type=int,default=1); p.add_argument('--resume',action='store_true'); p.add_argument('--workers',type=int,default=1); p.add_argument('--tensor-parallel-size',type=int,default=1); p.add_argument('--api-config-source',default='src/glm_demo.py'); p.add_argument('--data',default='data/processed/dass42'); p.add_argument('--method',choices=['random','irt','qwen','glm'],default='random'); p.add_argument('--split',choices=['train','val','test'],default='val'); p.add_argument('--limit',type=int,default=100); p.add_argument('--seeds',type=int,nargs='+',default=[11,22,33]); p.add_argument('--budgets',type=int,nargs='+',default=[0,2,4,6,8,10]); p.add_argument('--out',default='outputs/m1/random'); p.add_argument('--model',default='/home/wangkun/huggingface_hub/Qwen3.5-9B')
    # Legacy snapshot remains explicit for reproducing archived experiments.
    p.add_argument('--conversation-format',choices=['state_snapshot_v1',FORMAT],default='state_snapshot_v1')
    p.add_argument('--prompt-version',choices=[FORMAT,INFO_PROMPT],default=FORMAT)
    p.add_argument('--tokenizer-path')
    p.add_argument('--generation-temperature',type=float,default=0)
    a=p.parse_args()
    if a.config:
        cfg=json.loads(Path(a.config).read_text())
        for key,value in cfg.items():
            if key not in vars(a): raise ValueError(f"unknown config key: {key}")
            # Explicit CLI flags take precedence over the config.
            import sys
            flags={'--'+key,'--'+key.replace('_','-')}
            if not any(arg.split('=',1)[0] in flags for arg in sys.argv[1:]):setattr(a,key,value)
    if not (a.num_shards>=1 and 0<=a.shard_index<a.num_shards):raise ValueError('invalid respondent shard')
    if a.conversation_format=='state_snapshot_v1' and a.prompt_version!=FORMAT:raise ValueError('Information prompt requires multi-turn format')
    if not np.isfinite(a.generation_temperature) or a.generation_temperature<0:raise ValueError('generation temperature must be finite and nonnegative')
    if a.generation_temperature>0 and (a.method!='qwen' or a.conversation_format!=FORMAT):raise ValueError('Seeded sampling requires local Qwen multi-turn evaluation')
    if a.method=='irt':
        if a.conversation_format!= 'state_snapshot_v1': raise ValueError('IRT uses public state evaluation')
        if any(b<0 or b>10 for b in a.budgets): raise ValueError('IRT budgets must be in [0,10]')
        if a.out=='outputs/m1/random': a.out='outputs/m1/irt'
    out=Path(a.out); out.mkdir(parents=True,exist_ok=True); ds=Dataset(a.data); ids=ds.splits[a.split][:a.limit][a.shard_index::a.num_shards]; previous_config=out/'config.json'
    if a.resume:
        previous=json.loads(previous_config.read_text())
        for key in ('num_shards','shard_index','model','method','data','split','seeds','limit','thinking_mode','thinking_budget','max_output_tokens','max_model_len','conversation_format','prompt_version','tokenizer_path','generation_temperature'):
            if previous.get(key,{'num_shards':1,'shard_index':0,'thinking_mode':'off','thinking_budget':256,'max_output_tokens':None,'max_model_len':8192,'conversation_format':'state_snapshot_v1','prompt_version':FORMAT,'generation_temperature':0}.get(key))!=getattr(a,key): raise ValueError('resume config mismatch: '+key)
    dump(out/'config.json',vars(a)); summaries=[]
    start=time.perf_counter()
    if a.method=='random':
        weights=fit_predictor(ds); np.savez(out/'predictor.npz',weights=weights,train_ids=np.array(ds.splits['train']))
    elif a.method=='irt':
        from gencat.irt import fit_irt, IRTPolicy
        model=fit_irt(ds)
        np.savez(out/'irt_model.npz',theta=model['theta'],prior=model['prior'],intercepts=model['intercepts'],train_ids=np.array(ds.splits['train']))
        dump(out/'irt_calibration.json',dict(model='independent-dimension PCM',prior='N(0,1)',dataset_sha256=ds.manifest['sha256'],diagnostics=model['diagnostics']))
    elif a.method=='qwen': agent=QwenAgent(a.model,a.seeds[0],a.tensor_parallel_size,a.thinking_mode,a.thinking_budget,a.max_output_tokens,a.max_model_len,a.gpu_memory_utilization,a.max_num_seqs,tokenizer_path=a.tokenizer_path,generation_temperature=a.generation_temperature,protocol_reject_instead_of_raise=a.generation_temperature>0)
    else:
        from gencat.api_agent import GLMAgent
        if a.thinking_mode!='on':raise ValueError('GLM adapter uses Thinking enabled; config must record on')
        agent=GLMAgent(a.api_config_source,a.model)
    def collect_one(rid):
        if a.conversation_format==FORMAT:
            return collect_multiturn(ds,rid,agent,prompt_version=a.prompt_version)
        return collect(ds,rid,agent)
    for seed in a.seeds:
        for budget in (a.budgets if a.method in ('random','irt') else [10]):
            if a.method=='random':
                used_weights=weights.copy()
                if budget==0:
                    used_weights[:]=0
                    used_weights[0]=[ds.train_stats['mean'][d]/SCORE_MAX for d in DIMS]
                agent=RandomPredictor(used_weights,seed,budget)
            if a.method=='irt': agent=IRTPolicy(model,budget)
            rows=[]
            journal=out/f'rows_seed{seed}_budget{budget}_private.jsonl'
            if a.resume and journal.exists():
                rows=[json.loads(line) for line in journal.read_text().splitlines()]
                if any(r['gold_raw_private']!=ds.scores_private[r['respondent_hash']] for r in rows): raise ValueError('resume gold mismatch')
                if len({r['respondent_hash'] for r in rows})!=len(rows): raise ValueError('duplicate resume IDs')
                if not {r['respondent_hash'] for r in rows}<=set(ids): raise ValueError('resume cohort mismatch')
            completed={r['respondent_hash'] for r in rows}
            pending_ids=[rid for rid in ids if rid not in completed]
            # Flush completed respondents so a backend failure preserves completed work.
            with journal.open('a' if a.resume else 'w') as stream:
                if a.batch_size>1 or (a.method=='qwen' and a.generation_temperature>0):
                    if a.method!='qwen': raise ValueError('batch-size currently only supports local Qwen')
                    from gencat.evaluation import collect_batched
                    iterator=(collect_multiturn_batched(ds,pending_ids,agent,a.batch_size,prompt_version=a.prompt_version,sampling_seed=seed if a.generation_temperature>0 else None)
                              if a.conversation_format==FORMAT else collect_batched(ds,pending_ids,agent,a.batch_size))
                    for row in iterator:
                        rows.append(row); stream.write(json.dumps(row,ensure_ascii=False)+'\n'); stream.flush()
                        print(json.dumps({'progress':len(rows),'total':len(ids),'batch_size':a.batch_size,'elapsed_seconds':time.perf_counter()-start}),flush=True)
                elif a.workers>1:
                    if a.method!='glm': raise ValueError('concurrent workers only supported for HTTP GLM')
                    from concurrent.futures import ThreadPoolExecutor,as_completed
                    with ThreadPoolExecutor(max_workers=a.workers) as executor:
                        futures=[executor.submit(collect_one,rid) for rid in pending_ids]
                        for index,future in enumerate(as_completed(futures),1):
                            row=future.result(); rows.append(row)
                            stream.write(json.dumps(row,ensure_ascii=False)+'\n'); stream.flush()
                            print(json.dumps({'progress':index,'total':len(ids),'elapsed_seconds':time.perf_counter()-start}),flush=True)
                else:
                    for index,rid in enumerate(pending_ids,len(rows)+1):
                        row=collect_one(rid); rows.append(row)
                        stream.write(json.dumps(row,ensure_ascii=False)+'\n'); stream.flush()
                        if index%10==0 or index==len(ids):
                            print(json.dumps({'progress':index,'total':len(ids),'seed':seed,'budget':budget,'elapsed_seconds':time.perf_counter()-start}),flush=True)
            order={rid:i for i,rid in enumerate(ids)}
            rows.sort(key=lambda row:order[row['respondent_hash']])
            dump(out/f'rows_seed{seed}_budget{budget}_private.json',rows)
            summary=summarize(rows,ds); summary.update(seed=seed,budget=budget,split=a.split,method=a.method,dataset_sha256=ds.manifest['sha256'],conversation_format=a.conversation_format,prompt_version=a.prompt_version); summaries.append(summary)
            print(json.dumps(summary),flush=True)
    dump(out/'summary.json',summaries)
    with (out/'summary.csv').open('w') as f:
        fields=['method','split','seed','budget','n','ATL','macro_MAE_raw','macro_RMSE_raw','prompt_tokens','completion_tokens','inference_seconds']; w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore'); w.writeheader(); w.writerows(summaries)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for seed in a.seeds:
        rows=[s for s in summaries if s['seed']==seed]; plt.plot([s['ATL'] for s in rows],[s['macro_RMSE_raw'] for s in rows],marker='o',label=str(seed))
    plt.xlabel('Average questions'); plt.ylabel(f'Macro RMSE ({ds.manifest["dataset"]} raw units)'); plt.legend(); plt.savefig(out/'error_questions.png'); plt.close()
    plt.scatter([s['completion_tokens']/s['n'] for s in summaries],[s['macro_RMSE_raw'] for s in summaries]); plt.xlabel('Completion tokens/respondent'); plt.ylabel('Macro RMSE'); plt.savefig(out/'error_cost.png'); plt.close()
    dump(out/'runtime.json',{'wall_seconds':time.perf_counter()-start,'gpu_used':a.method=='qwen','gpu_count':a.tensor_parallel_size if a.method=='qwen' else 0,'api_cost':None if a.method=='glm' else 0,'gpu_hourly_price':None})

if __name__ == "__main__":
    main()
