"""Score the same cached random trajectories for either held-out split."""
import argparse
import json
from pathlib import Path
import time

from gencat.agents import QwenAgent
from gencat.comparison import paired_comparison
from gencat.data import Dataset, dump
from gencat.env import FullResponseCATEnv, ProtocolError, parse_action
from gencat.evaluation import summarize
from gencat.multiturn import initial_messages, answer_feedback, INFO_PROMPT


def cached_random_history(ds, row, limit=100, split='val'):
    if split not in ('val', 'test') or row['respondent_hash'] not in ds.splits[split][:limit] or row['failed']:
        raise ValueError(f'Expected a successful cached {split.title()}{limit} Random trajectory')
    if row['gold_raw_private'] != ds.scores_private[row['respondent_hash']]:
        raise ValueError('Cached Random gold mismatch')
    env=FullResponseCATEnv(ds)
    messages=initial_messages(env.reset(row['respondent_hash']),INFO_PROMPT)
    items=[]
    for call in row['trajectory']:
        if not call['valid']:raise ValueError('Invalid cached Random action')
        action=parse_action(call['raw_output'])
        if action['action']=='STOP':break
        if call['model_observation']!=env.public_state():raise ValueError('Random history does not match real answers')
        state,done,_=env.step(action);assert not done
        canonical=json.dumps(action,separators=(',',':'))
        messages.extend([dict(role='assistant',content=canonical),answer_feedback(state)])
        items.append(action['item_id'])
    if len(items)!=10 or len(set(items))!=10 or not env.public_state()['must_stop']:
        raise ValueError('Random scoring requires exactly ten distinct questions')
    return env,messages,items


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--source',type=Path,default=Path('outputs/m1/random'))
    p.add_argument('--limit',type=int,default=100)
    p.add_argument('--split',choices=('val','test'),default='val')
    p.add_argument('--tensor-parallel-size',type=int,default=4)
    p.add_argument('--num-shards',type=int,default=1)
    p.add_argument('--shard-index',type=int,default=0)
    p.add_argument('--max-model-len',type=int,default=None)
    p.add_argument('--data',default='data/processed/dass42');a=p.parse_args()
    assert a.num_shards>=1 and 0<=a.shard_index<a.num_shards
    a.out.mkdir(parents=True,exist_ok=True);ds=Dataset(a.data);started=time.perf_counter()
    dump(a.out/'config.json',{k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()})
    agent=QwenAgent(str(Path(a.model).resolve()),seed=11,tensor_parallel_size=a.tensor_parallel_size,
                    thinking_mode='off',max_output_tokens=256,max_model_len=a.max_model_len,
                    gpu_memory_utilization=.8,max_num_seqs=128)
    summaries=[]
    for seed in [11,22,33]:
        baseline=json.loads((a.source/f'rows_seed{seed}_budget10_private.json').read_text())
        assert len(baseline)==a.limit and {r['respondent_hash'] for r in baseline}==set(ds.splits[a.split][:a.limit])
        selected=set(ds.splits[a.split][:a.limit][a.shard_index::a.num_shards])
        baseline=[r for r in baseline if r['respondent_hash'] in selected]
        assert len(baseline)==len(selected)
        histories=[cached_random_history(ds,row,a.limit,a.split) for row in baseline]
        outputs=agent.generate_conversations([h[1] for h in histories]);rows=[]
        for base,(env,messages,items),(raw,usage) in zip(baseline,histories,outputs):
            steps=[];failed=False
            for retry in range(2):
                entry=dict(model_observation=messages,raw_output=raw,usage=usage,retry=retry,forced_stop=True)
                try:
                    _,done,info=env.step(raw);assert done
                    prediction=parse_action(raw)['scores'];entry['valid']=True;steps.append(entry);break
                except ProtocolError as error:
                    entry.update(valid=False,error=str(error));steps.append(entry)
                    if retry==0:raw,usage=agent.act_conversation(messages)
            else:
                prediction,info=env.fail();failed=True
            rows.append(dict(respondent_hash=base['respondent_hash'],prediction_normalized=prediction,
                gold_raw_private=ds.scores_private[base['respondent_hash']],questions_asked=10,
                failed=failed,trajectory=steps,scoring_only=True,autonomous_agent=False,
                selected_items=items,question_source=str(a.source),selection_seed=seed))
        dump(a.out/f'rows_seed{seed}_budget10_private.json',rows)
        summary=summarize(rows,ds);summary.update(seed=seed,split=a.split,scoring_only=True,
            autonomous_agent=False,question_source=str(a.source),dataset_sha256=ds.manifest['sha256'],
            cost_scope='Only new final scoring calls; ASK actions and answers externally replayed')
        summaries.append(summary)
        pair=paired_comparison(rows,[baseline]);pair['difference_direction']='LLM scoring minus masked regression on identical Random questions'
        dump(a.out/f'paired_vs_random_seed{seed}.json',pair)
        print(json.dumps({k:summary[k] for k in ['seed','macro_RMSE_raw','macro_MAE_raw','failed_rate']}),flush=True)
    dump(a.out/'summary.json',summaries)
    dump(a.out/'runtime.json',dict(wall_seconds=time.perf_counter()-started,gpu_count=a.tensor_parallel_size,api_cost=0))


if __name__=='__main__':main()
