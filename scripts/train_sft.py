"""Launch installed verl SFTTrainer; --dry-run never initializes training."""
import argparse
import json
import os
import subprocess
import sys
import time
import hashlib
from datetime import datetime,timezone
from pathlib import Path
import yaml


def command(config):
    if config['framework']!='verl':raise ValueError('Only verl is supported')
    manifest=Path(config['dataset_manifest']);data=json.loads(manifest.read_text())
    if not data['complete'] or data['val_test_rows']!=0:raise ValueError('Dataset incomplete or has split leakage')
    files=sorted(str(p.resolve()) for p in manifest.parent.glob('train-*.parquet'))
    if not files:raise ValueError('No training shards')
    overrides=dict(config['overrides']);overrides['data.train_files']=files
    if config.get('training_mode')=='full_parameter':
        if overrides.get('model.lora_rank')!=0 or overrides.get('model.lora.rank',0)!=0:
            raise ValueError('Full-parameter training requires both LoRA ranks to be zero')
        if overrides.get('model.lora_adapter_path') or overrides.get('model.lora.adapter_path'):
            raise ValueError('Full-parameter training cannot load a LoRA adapter')
        if data['counts'].get('valid')!=data['expected']:raise ValueError('Full valid Train coverage required')
        if not config.get('alignment_audit_manifest'):raise ValueError('Full-parameter SFT requires a completed token-prefix alignment audit')
        alignment=json.loads(Path(config['alignment_audit_manifest']).read_text())
        if alignment.get('status')!='complete' or not alignment.get('all_generation_prefixes_match'):
            raise ValueError('Token-prefix alignment audit is incomplete or failed')
        if alignment['counts']['trajectory']!=data['expected']:raise ValueError('Alignment audit does not cover all Train trajectories')
        path=Path(overrides['model.tokenizer_path'])/'chat_template.jinja'
        if hashlib.sha256(path.read_bytes()).hexdigest()!=alignment['aligned_template_sha256']:
            raise ValueError('Actual tokenizer template differs from audited template')
        if overrides.get('data.require_generation_prefix_alignment') is not True:
            raise ValueError('Every training target must verify its actual generation prefix')
    args=[sys.executable,'-m','torch.distributed.run','--standalone',f"--nproc_per_node={config['num_gpus']}",'-m',config['module']]
    def add(key,value):
        if isinstance(value,dict):
            for sub,item in value.items():add(key+'.'+sub,item)
        else:
            serialized=json.dumps(value,separators=(',',':'))
            args.append(f'++{key}={serialized}')
    for key,value in overrides.items():add(key,value)
    return args

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--dry-run',action='store_true');a=p.parse_args()
    config=yaml.safe_load(Path(a.config).read_text());argv=command(config)
    if a.dry_run:print(json.dumps(argv,indent=2))
    else:
        env=os.environ.copy()
        if 'CUDA_VISIBLE_DEVICES' in env:
            env.pop('ROCR_VISIBLE_DEVICES',None)
            env.pop('HIP_VISIBLE_DEVICES',None)
        local=Path(config['overrides']['trainer.default_local_dir']);local.mkdir(parents=True,exist_ok=True)
        stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
        if config.get('training_mode')=='full_parameter':env['GENCAT_SFT_AUDIT_DIR']=str(local/'audit')
        env['VERL_FILE_LOGGER_PATH']=str(local/f'metrics_{stamp}.jsonl')
        env['TENSORBOARD_DIR']=str(local/'tensorboard')
        record={'config':config,'argv':argv,'start_utc':stamp,'num_gpus':config['num_gpus'],'metrics_file':env['VERL_FILE_LOGGER_PATH'],'tensorboard_dir':env['TENSORBOARD_DIR']}
        path=local/f'run_{stamp}.json';path.write_text(json.dumps(record,indent=2)+'\n')
        start=time.perf_counter();result=subprocess.run(argv,env=env)
        record.update(returncode=result.returncode,wall_seconds=time.perf_counter()-start)
        record['gpu_allocation_window_hours']=record['wall_seconds']*config['num_gpus']/3600
        path.write_text(json.dumps(record,indent=2)+'\n');result.check_returncode()
