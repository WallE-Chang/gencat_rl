"""DASS-42 ingestion. No demographic or timing fields leave this adapter."""
import os
import csv
import hashlib
import html
import io
import json
import random
import re
import zipfile
from pathlib import Path
import numpy as np

GROUPS = {
    'D': [3,5,10,13,16,17,21,24,26,31,34,37,38,42],
    'A': [2,4,7,9,15,19,20,23,25,28,30,36,40,41],
    'S': [1,6,8,11,12,14,18,22,27,29,32,33,35,39],
}
DIMS = tuple(GROUPS)
ITEM_IDS = [f'Q{i:03}' for i in range(1,43)]

DATASET_NAME = os.environ.get('GENCAT_DATASET', 'dass42')
SCORE_MAX = 42
RESPONSE_MAX = 4
if DATASET_NAME == 'ipip50':
    DIMS = ('EXT', 'EST', 'AGR', 'CSN', 'OPN')
    GROUPS = {d: list(range(i*10+1, i*10+11)) for i,d in enumerate(DIMS)}
    ITEM_IDS = [f'Q{i:03}' for i in range(1,51)]
    SCORE_MAX = 40
    RESPONSE_MAX = 5
elif DATASET_NAME != 'dass42':
    raise ValueError('Unknown GENCAT_DATASET: '+DATASET_NAME)
N_ITEMS = len(ITEM_IDS)
REVERSE = ({'EXT': (2,4,6,8,10), 'EST': (1,3,5,6,7,8,9,10),
            'AGR': (1,3,5,7), 'CSN': (2,4,6,8), 'OPN': (2,4,6)}
           if DATASET_NAME == 'ipip50' else {})
REVERSE_IDS = {f'Q{i*10+j:03}' for i,d in enumerate(DIMS) for j in REVERSE.get(d,())}

def item_value(qid, response):
    return RESPONSE_MAX-response if qid in REVERSE_IDS else response-1

def sum_scale(values, minimum, maximum, reverse=()):
    if any(type(v) is not int or not minimum <= v <= maximum for v in values):
        raise ValueError('invalid response')
    return sum((maximum-v if i in reverse else v-minimum) for i,v in enumerate(values))

def score(answers):
    """Zero-based keyed dimension sums (DASS 0..42; IPIP 0..40)."""
    if set(answers) != set(ITEM_IDS):
        raise ValueError('Answer bank mismatch')
    if any(type(v) is not int or not 1 <= v <= RESPONSE_MAX for v in answers.values()):
        raise ValueError('Invalid response')
    return {d: sum(item_value(f'Q{i:03}', answers[f'Q{i:03}']) for i in indices)
            for d,indices in GROUPS.items()}

def dump(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False)+'\n')

def prepare(raw, out, seed=2026):
    out = Path(out); out.mkdir(parents=True,exist_ok=True)
    raw_hash = hashlib.sha256(Path(raw).read_bytes()).hexdigest()
    with zipfile.ZipFile(raw) as archive:
        code = archive.read(next(n for n in archive.namelist() if n.endswith('codebook.txt'))).decode()
        texts = {int(n):html.unescape(t.strip()) for n,t in re.findall(r'^Q(\d+)\t(.+)$', code,re.M)}
        if len(texts)!=42 or '1 = Did not apply to me at all' not in code:
            raise ValueError('unrecognized codebook')
        reader = csv.DictReader(io.TextIOWrapper(archive.open(next(n for n in archive.namelist() if n.endswith('data.csv')))),delimiter='\t')
        records={}; seen_rows=set(); seen_answers=set(); invalid=duplicates=answer_duplicates=total=0
        for row in reader:
            total+=1
            try:
                vals=tuple(int(row[f'Q{i}A']) for i in range(1,43))
                if any(v not in (1,2,3,4) for v in vals): raise ValueError()
            except (ValueError,KeyError):
                invalid+=1; continue
            row_hash=hashlib.sha256(json.dumps(row,sort_keys=True).encode()).hexdigest()
            if row_hash in seen_rows: duplicates+=1; continue
            seen_rows.add(row_hash)
            # Conservative exclusion of identical answer vectors avoids cross-split clones.
            if vals in seen_answers: answer_duplicates+=1; continue
            seen_answers.add(vals)
            rid=hashlib.sha256(('dass42-v1:'+','.join(map(str,vals))).encode()).hexdigest()
            records[rid]=dict(zip(ITEM_IDS,vals))
    ids=sorted(records); random.Random(seed).shuffle(ids)
    n=len(ids); a=int(.8*n); b=a+int(.1*n)
    splits={'train':ids[:a],'val':ids[a:b],'test':ids[b:]}
    gold={r:score(x) for r,x in records.items()}
    train=np.array([[gold[r][d] for d in DIMS] for r in splits['train']],dtype=float)
    stats={'mean':dict(zip(DIMS,train.mean(0).tolist())), 'std':dict(zip(DIMS,train.std(0).tolist()))}
    bank=[{'item_id':f'Q{i:03}','question_text':texts[i], 'dimension':next(d for d,g in GROUPS.items() if i in g), 'reverse':False, 'valid_responses':[1,2,3,4]} for i in range(1,43)]
    manifest={'dataset':'DASS_data_21.02.19','sha256':raw_hash,'seed':seed,'total':total,'invalid_or_missing':invalid,'exact_duplicates':duplicates,'answer_vector_duplicates':answer_duplicates,'retained':n,'retained_ratio':n/total,'splits':{s:len(v) for s,v in splits.items()},'identity_limit':'No stable participant identifier; identical answer vectors excluded conservatively. Repeat participants with changed answers cannot be detected.'}
    for name,obj in [('responses_private',records),('scores_private',gold),('items_public',bank),('splits',splits),('train_stats',stats),('manifest',manifest)]: dump(out/f'{name}.json',obj)
    return manifest

class Dataset:
    def __init__(self,path):
        path=Path(path)
        for name in ('responses_private','scores_private','items_public','splits','train_stats','manifest'):
            setattr(self,name,json.loads((path/f'{name}.json').read_text()))
        expected = 'IPIP-FFM-data-8Nov2018' if DATASET_NAME == 'ipip50' else 'DASS_data_21.02.19'
        if self.manifest['dataset'] != expected:
            raise ValueError('Dataset adapter mismatch; set GENCAT_DATASET before starting Python')
        sets=[set(v) for v in self.splits.values()]
        if any(sets[i]&sets[j] for i in range(3) for j in range(i)): raise ValueError('split overlap')
        if set.union(*sets)!=set(self.responses_private): raise ValueError('split coverage')
