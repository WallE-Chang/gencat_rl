"""Scoring-only diagnostic on a cached held-out selector trajectory."""
import argparse
import hashlib
import json
from pathlib import Path
import time

from gencat.agents import QwenAgent
from gencat.data import Dataset,dump
from gencat.env import FullResponseCATEnv,ProtocolError,parse_action
from gencat.evaluation import summarize
from gencat.multiturn import FORMAT,INFO_PROMPT,initial_messages,answer_feedback
from gencat.comparison import paired_comparison


def replay_prefix(ds,row,limit=100,split='val'):
    if split not in ('val','test') or row['respondent_hash'] not in ds.splits[split][:limit]:
        raise ValueError(f'Expected a cached {split.title()}{limit} selector trajectory')
    env=FullResponseCATEnv(ds);state=env.reset(row['respondent_hash'])
    prefix=initial_messages(state,INFO_PROMPT);items=[]
    for message in row['messages']:
        if message['role']!='assistant':continue
        action=parse_action(message['content'])
        if action['action']=='STOP':break
        state,done,_=env.step(action);assert not done
        prefix.extend([message,answer_feedback(state)]);items.append(action['item_id'])
    cached_prefix=row['messages'] if row['failed'] else row['messages'][:-1]
    if len(items)!=row['questions_asked'] or prefix!=cached_prefix:
        raise ValueError('Cached question/answer history differs from real environment')
    # A scorer must finish even if the autonomous selector stopped early.
    # Preserve its exact observed answers and explicitly force only terminal scoring.
    if not state['must_stop']:
        env.max_questions=len(items)
        feedback=json.loads(prefix[-1]['content']);feedback['must_stop']=True
        prefix[-1]=dict(role='user',content=json.dumps(feedback,ensure_ascii=False))
    return env,prefix,items


def main():
    p=argparse.ArgumentParser();p.add_argument('--source',default='outputs/m1/qwen27_val100')
    p.add_argument('--model',default='outputs/m2/sft_qwen9_fullparam_qwen27_v2/hf_final')
    p.add_argument('--out',default='outputs/m2/sft_qwen9_fullparam_qwen27_v2/score_replay_val100')
    p.add_argument('--limit',type=int,default=100)
    p.add_argument('--split',choices=('val','test'),default='val')
    p.add_argument('--num-shards',type=int,default=1)
    p.add_argument('--shard-index',type=int,default=0)
    p.add_argument('--tensor-parallel-size',type=int,default=4)
    p.add_argument('--max-model-len',type=int,default=None)
    p.add_argument('--data',default='data/processed/dass42')
    p.add_argument('--source-label',default='cached selection and scoring model')
    p.add_argument('--scorer-label',default='replacement scoring model');a=p.parse_args()
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True);ds=Dataset(a.data)
    cfg=json.loads((Path(a.source)/'config.json').read_text())
    assert cfg['split']==a.split and cfg['conversation_format']==FORMAT and cfg['prompt_version']==INFO_PROMPT
    source_path=Path(a.source)/f"rows_seed{cfg['seeds'][0]}_budget10_private.json"
    source=json.loads(source_path.read_text())
    assert len(source)==a.limit and {r['respondent_hash'] for r in source}==set(ds.splits[a.split][:a.limit])
    assert a.num_shards>=1 and 0<=a.shard_index<a.num_shards
    assigned=set(ds.splits[a.split][:a.limit][a.shard_index::a.num_shards])
    source=[r for r in source if r['respondent_hash'] in assigned]
    assert len(source)==len(assigned)
    envs=[];prefixes=[];selected=[]
    for row in source:
        assert row['gold_raw_private']==ds.scores_private[row['respondent_hash']]
        env,prefix,items=replay_prefix(ds,row,a.limit,a.split)
        envs.append(env);prefixes.append(prefix);selected.append(items)
    template_sha=hashlib.sha256((Path(a.model)/'chat_template.jinja').read_bytes()).hexdigest()
    dump(out/'config.json',dict(vars(a),source_model=cfg['model'],thinking_mode='off',generation_temperature=0,
         split=a.split,limit=a.limit,source_rows_sha256=hashlib.sha256(source_path.read_bytes()).hexdigest(),
         scorer_template_sha256=template_sha,source_scoring_excluded_from_input=True))
    start=time.perf_counter()
    agent=QwenAgent(str(Path(a.model).resolve()),seed=11,tensor_parallel_size=a.tensor_parallel_size,
                    thinking_mode='off',max_output_tokens=256,max_model_len=a.max_model_len,
                    gpu_memory_utilization=.8,max_num_seqs=128)
    outputs=agent.generate_conversations(prefixes);rows=[]
    for env,base,prefix,items,(raw,usage) in zip(envs,source,prefixes,selected,outputs):
        steps=[];failed=False
        for retry in range(2):
            entry={'model_observation':prefix,'raw_output':raw,'usage':usage,'retry':retry,'forced_stop':True}
            try:
                _,done,info=env.step(raw);assert done
                prediction=json.loads(raw)['scores'];entry['valid']=True;steps.append(entry);break
            except ProtocolError as exc:
                entry.update(valid=False,error=str(exc));steps.append(entry)
                if retry==0:raw,usage=agent.act_conversation(prefix)
        else:prediction,info=env.fail();failed=True
        rows.append({'respondent_hash':base['respondent_hash'],'prediction_normalized':prediction,
                     'gold_raw_private':ds.scores_private[base['respondent_hash']],
                     'questions_asked':len(items),'failed':failed,'trajectory':steps,
                     'scoring_only':True,'autonomous_agent':False,'question_source':a.source,
                     'selected_items':items})
    dump(out/'rows_private.json',rows)
    summary=summarize(rows,ds)
    summary.update(split=a.split,dataset_sha256=ds.manifest['sha256'],scoring_only=True,
                   autonomous_agent=False,question_source=a.source,
                   cost_scope='Only new scoring calls; cached question-selection cost excluded')
    dump(out/'summary.json',summary)
    paired=paired_comparison(rows,[source]);paired['difference_direction']=f'{a.scorer_label} minus {a.source_label}, identical cached selected histories'
    dump(out/'paired_vs_teacher.json',paired)
    dump(out/'runtime.json',{'wall_seconds':time.perf_counter()-start,'gpu_count':a.tensor_parallel_size,'api_cost':0,'gpu_price':None})
    print(json.dumps({'summary':summary,'paired':paired}),flush=True)


if __name__=='__main__':main()
