"""Official IPIP-FFM adapter; zero-based keyed sums, EST is emotional stability."""
import csv
import hashlib
import io
import json
from pathlib import Path
import random
import re
import zipfile
import numpy as np
from .data import DATASET_NAME, DIMS, GROUPS, ITEM_IDS, REVERSE_IDS, item_value, dump


def prepare(raw, out, seed=2026):
    if DATASET_NAME != 'ipip50':
        raise ValueError('Start with GENCAT_DATASET=ipip50')
    out=Path(out)
    if (out/'manifest.json').exists():
        raise ValueError('Prepared dataset exists; refuse overwrite')
    out.mkdir(parents=True,exist_ok=True)
    with open(raw,'rb') as stream:
        digest=hashlib.file_digest(stream,'sha256').hexdigest()
    records={};seen=set();counts=dict(total=0,invalid_or_missing=0,ipc_not_one=0,answer_vector_duplicates=0)
    with zipfile.ZipFile(raw) as z:
        code=z.read(next(n for n in z.namelist() if n.endswith('codebook.txt'))).decode()
        texts=dict(re.findall(r'^(EXT\d+|EST\d+|AGR\d+|CSN\d+|OPN\d+)\t(.+)',code,re.M))
        columns=[f'{d}{i}' for d in DIMS for i in range(1,11)]
        if set(columns)!=set(texts) or '1=Disagree, 3=Neutral, 5=Agree' not in code:
            raise ValueError('Unrecognized codebook')
        (out/'codebook.txt').write_text(code)
        reader=csv.DictReader(io.TextIOWrapper(z.open(next(n for n in z.namelist() if n.endswith('data-final.csv')))),delimiter='\t')
        for row in reader:
            counts['total']+=1
            try:
                values=tuple(int(row[c]) for c in columns)
                if any(v<1 or v>5 for v in values):raise ValueError()
            except (ValueError,KeyError):
                counts['invalid_or_missing']+=1;continue
            if row.get('IPC')!='1':counts['ipc_not_one']+=1;continue
            packed=bytes(values)
            if packed in seen:counts['answer_vector_duplicates']+=1;continue
            seen.add(packed)
            rid=hashlib.sha256(b'ipip50-v1:'+packed).hexdigest()
            records[rid]=dict(zip(ITEM_IDS,values))
            if counts['total']%100000==0:print(json.dumps(counts),flush=True)
    ids=sorted(records);random.Random(seed).shuffle(ids);n=len(ids);a=int(n*.8);b=a+int(n*.1)
    splits=dict(train=ids[:a],val=ids[a:b],test=ids[b:])
    scores={rid:{d:sum(item_value(f'Q{i:03}',ans[f'Q{i:03}']) for i in GROUPS[d]) for d in DIMS} for rid,ans in records.items()}
    train=np.array([[scores[r][d] for d in DIMS] for r in splits['train']],dtype=float)
    stats=dict(mean=dict(zip(DIMS,train.mean(0).tolist())),std=dict(zip(DIMS,train.std(0).tolist())))
    bank=[dict(item_id=q,question_text=texts[c],dimension=d,reverse=q in REVERSE_IDS,valid_responses=[1,2,3,4,5]) for q,c,d in zip(ITEM_IDS,columns,[d for d in DIMS for _ in range(10)])]
    manifest=dict(dataset='IPIP-FFM-data-8Nov2018',sha256=digest,seed=seed,**counts,retained=n,retained_ratio=n/counts['total'],splits={s:len(v) for s,v in splits.items()},
        source='https://openpsychometrics.org/_rawdata/IPIP-FFM-data-8Nov2018.zip',scoring_key='https://ipip.ori.org/newBigFive5broadKey.htm',
        score_range=[0,40],score_definition='Sum of ten keyed 0..4 items; conventional 10..50 sum minus 10. EST higher = Emotional Stability.',
        identity_limit='IPC=1 only as recommended by codebook; identical answer vectors deduplicated before splitting. Changed answers from repeat participants cannot be detected.')
    for name,obj in [('responses_private',records),('scores_private',scores),('items_public',bank),('splits',splits),('train_stats',stats),('manifest',manifest)]:dump(out/f'{name}.json',obj)
    return manifest
