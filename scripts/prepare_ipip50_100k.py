"""Extend the frozen 30k cohort to 100k without outcome-based selection."""
import os
os.environ['GENCAT_DATASET']='ipip50'
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3
import numpy as np
from gencat.data import Dataset,dump,DIMS
from gencat.evaluation import summarize


def main():
    full=Path('data/processed/ipip50');view=Path('data/processed/ipip50_100k')
    original=Path('outputs/ipip50');previous=Path('outputs/ipip50_30k');root=Path('outputs/ipip50_100k')
    if view.exists() or root.exists():raise ValueError('100k destination exists; refuse to replace a frozen cohort')
    prior_state=json.loads((previous/'pipeline.json').read_text())
    if prior_state['status']!='complete':raise ValueError('Expected completed 30k experiment')
    parts=[json.loads((original/'teacher_train'/f'worker{i}.ids.json').read_text())[:50000] for i in range(2)]
    chosen=set(parts[0]+parts[1]);assert len(chosen)==100000
    prior_train=json.loads(Path('data/processed/ipip50_30k/splits.json').read_text())['train']
    assert set(prior_train)<=chosen
    ds=Dataset(full);train=[r for r in ds.splits['train'] if r in chosen]
    splits=dict(ds.splits,train=train);kept=set().union(*map(set,splits.values()))
    assert len(train)==100000 and not chosen & (set(splits['val'])|set(splits['test']))
    view.mkdir(parents=True);root.mkdir(parents=True);(root/'teacher_train').mkdir()
    values=np.array([[ds.scores_private[r][d] for d in DIMS] for r in train])
    cohort_hash=hashlib.sha256('\n'.join(train).encode()).hexdigest()
    selection='First 50000 IDs per original persisted partition; strict superset of frozen 30k; independent of labels, answers, rewards, validity and errors'
    manifest=dict(ds.manifest);manifest.update(splits={k:len(v) for k,v in splits.items()},
        training_subset=dict(n=100000,selection=selection,ids_sha256=cohort_hash,parent_data=str(full),contains_30k=True),view_respondents=len(kept))
    for name,obj in [('responses_private',{r:ds.responses_private[r] for r in kept}),('scores_private',{r:ds.scores_private[r] for r in kept}),
                     ('splits',splits),('items_public',ds.items_public),('train_stats',dict(mean=dict(zip(DIMS,values.mean(0).tolist())),std=dict(zip(DIMS,values.std(0).tolist())))),('manifest',manifest)]:
        dump(view/(name+'.json'),obj)
    shutil.copyfile(full/'codebook.txt',view/'codebook.txt')
    reuse=[]
    for worker,ids in enumerate(parts):
        dest=root/'teacher_train';idfile=dest/f'worker{worker}.ids.json';dump(idfile,ids)
        base=json.loads((original/'teacher_train'/f'worker{worker}.config.json').read_text())
        cfg=dict(base,data=str(view),out=str(dest),ids_file=str(idfile),train_ids_sha256=hashlib.sha256('\n'.join(ids).encode()).hexdigest())
        dump(dest/f'worker{worker}.config.json',cfg)
        db=sqlite3.connect(dest/f'worker{worker}.sqlite',uri=True)
        db.execute('CREATE TABLE episodes (rid TEXT PRIMARY KEY,status TEXT,audit BLOB,sft BLOB,usage TEXT)')
        db.execute('CREATE TABLE failed_episode_attempts (rid TEXT,attempt INTEGER,audit BLOB,usage TEXT,PRIMARY KEY(rid,attempt))')
        db.execute('CREATE TEMP TABLE selected (rid TEXT PRIMARY KEY)');db.executemany('INSERT INTO selected VALUES (?)',[(r,) for r in ids]);db.commit()
        counts={}
        # Prefer final repaired 30k episodes, then fill from the archived full collector.
        for source,label in [(previous,'30k_final'),(original,'full_archive')]:
            db.execute('ATTACH DATABASE ? AS source',(f'file:{source}/teacher_train/worker{worker}.sqlite?mode=ro',))
            before=db.total_changes
            db.execute('INSERT OR IGNORE INTO episodes SELECT e.* FROM source.episodes e JOIN selected s ON e.rid=s.rid')
            counts[label]=db.total_changes-before
            tables={r[0] for r in db.execute("SELECT name FROM source.sqlite_master WHERE type='table'")}
            if 'failed_episode_attempts' in tables:
                db.execute('INSERT OR IGNORE INTO failed_episode_attempts SELECT f.* FROM source.failed_episode_attempts f JOIN selected s ON s.rid=f.rid')
            db.commit();db.execute('DETACH DATABASE source')
        counts.update(total=db.execute('SELECT count(*) FROM episodes').fetchone()[0],failed=db.execute("SELECT count(*) FROM episodes WHERE status='failed'").fetchone()[0])
        counts['missing']=50000-counts['total'];reuse.append(counts);db.close()
    for name in ['tokenizer9','tokenizer27','teacher_pilot128','original9','original27']:
        shutil.copytree(previous/name,root/name)
    subset=Dataset(view)
    for name in ['original9','original27']:
        rows=json.loads((root/name/'rows_seed11_budget10_private.json').read_text())
        assert {r['respondent_hash'] for r in rows}==set(subset.splits['val'][:100])
        assert all(r['gold_raw_private']==subset.scores_private[r['respondent_hash']] for r in rows)
        summary=summarize(rows,subset);summary.update(seed=11,budget=10,split='val',method='qwen',dataset_sha256=subset.manifest['sha256'],
            conversation_format='system_bank_multiturn_v1',prompt_version='information_selection_v2',reused_predictions_from=str(previous/name),
            note='Identical public prompts and Val100; summaries use 100k Train statistics. Historical reward fields retain their source calibration.')
        dump(root/name/'summary.json',[summary])
    dump(root/'pipeline.json',dict(completed=['original9','original27','teacher_pilot128'],stages=[],status='prepared_100k',
        train_respondents=100000,train_scope='fixed_100000_train',val_limit=100,train_27b=False))
    cohort=dict(train_ids_sha256=cohort_hash,partition_sizes=list(map(len,parts)),reuse=reuse,selection=selection,
        previous_experiment=str(previous),previous_cohort_included=True,initialization='Original Qwen3.5-9B for both models; no 30k SFT continuation',
        source_costs_retained_in=[str(previous/'pipeline.json'),str(original/'pipeline.json')])
    dump(root/'cohort_manifest.json',cohort)
    print(json.dumps(cohort),flush=True)

if __name__=='__main__':main()
