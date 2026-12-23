"""Save the aligned tokenizer and audit every actual Train target before SFT."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil
import multiprocessing

from transformers import AutoTokenizer,AutoProcessor
from gencat.chat_template import aligned_nonthinking_template,template_sha256,VERSION
from gencat.full_sft import tokenize_full_example
from gencat.data import Dataset,dump,SCORE_MAX

TOKENIZER=None


def initialize(path):
    global TOKENIZER
    TOKENIZER=AutoTokenizer.from_pretrained(path)


def check(messages):
    encoded=tokenize_full_example({'messages':json.loads(messages)},TOKENIZER,require_generation_alignment=True)
    return {'trajectory':1,'tokens':len(encoded['input_ids']),'supervised_tokens':sum(encoded['loss_mask']),
            'ASK':sum(s['action']=='ASK' for s in encoded['assistant_spans']),
            'STOP':sum(s['action']=='STOP' for s in encoded['assistant_spans'])}


def main():
    p=argparse.ArgumentParser();p.add_argument('--data',default='data/processed/dass42');p.add_argument('--model',default='/home/wangkun/huggingface_hub/Qwen3.5-9B')
    p.add_argument('--source',default='outputs/m2/full_train_qwen27_info_v2/verl')
    p.add_argument('--out',default='outputs/m2/qwen9_aligned_tokenizer_v1')
    p.add_argument('--workers',type=int,default=8);a=p.parse_args()
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    tokenizer=AutoTokenizer.from_pretrained(a.model)
    native_sha=template_sha256(tokenizer);tokenizer.chat_template=aligned_nonthinking_template(tokenizer.chat_template)
    processor=AutoProcessor.from_pretrained(a.model);processor.chat_template=tokenizer.chat_template
    processor.tokenizer.chat_template=tokenizer.chat_template;processor.save_pretrained(out);tokenizer.save_pretrained(out)
    for name in ['config.json','LICENSE']:shutil.copyfile(Path(a.model)/name,out/name)
    manifest={'status':'auditing','template_version':VERSION,'native_template_sha256':native_sha,
              'aligned_template_sha256':template_sha256(tokenizer),'enable_thinking':False,
              'preserve_thinking':False,'hidden_reasoning_preserved':False,'source':a.source}
    dump(out/'alignment_audit.json',manifest)
    import pandas as pd
    rows=pd.concat([pd.read_parquet(p) for p in sorted(Path(a.source).glob('train-*.parquet'))],ignore_index=True)
    ds=Dataset(a.data)
    assert len(rows)==len(ds.splits['train']) and set(rows['respondent_hash'])==set(ds.splits['train'])
    assert set(rows['split'])=={'train'}
    for row in rows.itertuples():
        messages=json.loads(row.messages_json)
        assert json.loads(messages[-1]['content'])['scores']=={d:round(v/SCORE_MAX,6) for d,v in ds.scores_private[row.respondent_hash].items()}
    totals=Counter();maximum=0
    with ProcessPoolExecutor(max_workers=a.workers,mp_context=multiprocessing.get_context('spawn'),initializer=initialize,initargs=(str(out),)) as pool:
        for index,result in enumerate(pool.map(check,rows['messages_json'],chunksize=16),1):
            totals.update(result);maximum=max(maximum,result['tokens'])
            if index%1024==0:print(json.dumps({'audited':index,'total':len(rows)}),flush=True)
    manifest.update(status='complete',counts=dict(totals),max_sequence_length=maximum,
                    val_test_rows=0,all_generation_prefixes_match=True,gold_labels_verified=True)
    dump(out/'alignment_audit.json',manifest);print(json.dumps(manifest),flush=True)


if __name__=='__main__':main()
