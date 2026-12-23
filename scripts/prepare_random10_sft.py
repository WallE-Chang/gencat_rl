"""Build deterministic random10 full-dialogue Train JSONL and verl Parquet."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import pandas as pd
from gencat.data import Dataset, dump, DATASET_NAME
from gencat.random_sft import build_random_example, random_questions


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',default='data/processed/dass42')
    parser.add_argument('--out',type=Path,default=Path('outputs/m2/random10_train_v1'))
    parser.add_argument('--seed',type=int,default=11)
    args=parser.parse_args()
    ds=Dataset(args.data);ids=ds.splits['train']
    if (args.out/'verl/manifest.json').exists():
        raise RuntimeError('Dataset export already exists; do not overwrite a training source')
    raw=args.out/'jsonl';parquet=args.out/'verl'
    raw.mkdir(parents=True,exist_ok=True);parquet.mkdir(parents=True,exist_ok=True)
    counts=Counter();sets=Counter();usage=Counter();digest=hashlib.sha256();chunk=[];part=0;preview=None
    def flush():
        nonlocal part,chunk
        if chunk:
            pd.DataFrame(chunk).to_parquet(parquet/f'train-{part:05d}.parquet',index=False)
            chunk=[];part+=1
    with (raw/'train.jsonl').open('w') as stream:
        for index,rid in enumerate(ids,1):
            example=build_random_example(ds,rid,args.seed)
            text=json.dumps(example,ensure_ascii=False,separators=(',',':'))+'\n'
            stream.write(text);digest.update(text.encode())
            if preview is None:preview=text
            metadata=example['metadata']
            chunk.append(dict(metadata,messages_json=json.dumps(example['messages'],ensure_ascii=False),enable_thinking=False))
            items=random_questions(rid,args.seed);sets[tuple(sorted(items))]+=1;usage.update(items)
            counts.update(valid=1,questions=10,supervised_assistant_turns=11)
            if len(chunk)==1024:flush()
            if index%4096==0:print(json.dumps(dict(generated=index,total=len(ids))),flush=True)
    flush();(raw/'preview.jsonl').write_text(preview)
    manifest=dict(complete=True,expected=len(ids),counts=dict(counts),split='train',val_test_rows=0,
                  dataset_sha256=ds.manifest['sha256'],jsonl_sha256=digest.hexdigest(),parts=part,
                  selection='independent uniform sample of ten distinct items per Train respondent',
                  selection_seed=args.seed,selection_depends_on_answers=False,prompt_version='information_selection_v2',
                  label_source='real_full_'+DATASET_NAME+'_score',supervision='all_assistant_ASK_and_gold_terminal',
                  unique_itemsets=len(sets),top_itemset_fraction=max(sets.values())/len(ids),item_usage=dict(usage),
                  generation_model_calls=0,api_cost=0,training_started=False)
    dump(parquet/'manifest.json',manifest);dump(raw/'manifest.json',manifest)
    print(json.dumps(manifest),flush=True)


if __name__=='__main__':main()
