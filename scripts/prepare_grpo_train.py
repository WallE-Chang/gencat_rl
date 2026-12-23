"""Write Train-only prompts for native GenCAT GRPO rollouts."""
import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from gencat.data import DATASET_NAME, Dataset, dump
from gencat.env import FullResponseCATEnv
from gencat.multiturn import INFO_PROMPT, initial_messages


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    ds = Dataset(args.data)
    ids = ds.splits['train']
    if not ids or len(ids) != len(set(ids)) or set(ids) & (set(ds.splits['val']) | set(ds.splits['test'])):
        raise ValueError('Invalid Train cohort')
    env = FullResponseCATEnv(ds)
    prompt = initial_messages(env.reset(ids[0]), INFO_PROMPT)
    rows = [dict(data_source=f'gencat_{DATASET_NAME}', agent_name='gencat_agent',
                 prompt=prompt,
                 reward_model=dict(style='rule', ground_truth='private_environment_only'),
                 extra_info=dict(respondent_hash=rid, split='train')) for rid in ids]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(out, index=False)
    manifest = dict(rows=len(ids), split='train', dataset_sha256=ds.manifest['sha256'],
                    respondent_ids_sha256=hashlib.sha256('\n'.join(ids).encode()).hexdigest(),
                    agent_name='gencat_agent', training_permitted=True, gold_in_prompt=False)
    dump(out.with_suffix('.manifest.json'), manifest)
    print(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()
