"""Write a fixed prefix of the Val cohort for the evaluation-only verl agent."""
import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd
from gencat.data import DATASET_NAME, Dataset, dump
from gencat.env import FullResponseCATEnv
from gencat.multiturn import initial_messages, INFO_PROMPT


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',default='data/processed/dass42')
    parser.add_argument('--out',default='data/processed/dass42/grpo/val100.parquet')
    parser.add_argument('--limit',type=int,default=100)
    args=parser.parse_args()
    ds=Dataset(args.data)
    ids=ds.splits['val'][:args.limit]
    if args.limit<1 or len(ids)!=args.limit or set(ids)&set(ds.splits['train']) or set(ids)&set(ds.splits['test']):
        raise ValueError('Invalid fixed Val cohort')
    rows=[]
    env=FullResponseCATEnv(ds)
    for rid in ids:
        rows.append(dict(data_source=f'gencat_{DATASET_NAME}_val',agent_name='gencat_val_agent',
            prompt=initial_messages(env.reset(rid),INFO_PROMPT),
            reward_model=dict(style='rule',ground_truth='private_environment_only'),
            extra_info=dict(respondent_hash=rid,split='val')))
    out=Path(args.out)
    out.parent.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_parquet(out,index=False)
    manifest=dict(rows=args.limit,split='val',cohort=f'first {args.limit} of fixed respondent Val split; not ranked by scores',
        dataset_sha256=ds.manifest['sha256'],respondent_ids_sha256=hashlib.sha256('\n'.join(ids).encode()).hexdigest(),
        agent_name='gencat_val_agent',training_permitted=False,gold_in_prompt=False)
    dump(out.with_suffix('.manifest.json'),manifest)
    print(json.dumps(manifest,indent=2))


if __name__=='__main__':main()
