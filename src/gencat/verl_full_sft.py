"""Run official verl SFT with full-parameter and finite-gradient audit guards.

Training, accumulation, distributed loss and checkpointing remain verl's code.
No installed package is modified; hooks assert the requested training mode.
"""
import json
import math
import os
from pathlib import Path
import runpy


def install_guards():
    import torch.distributed as dist
    from verl.workers.engine.fsdp.transformer_impl import FSDPEngine
    from verl.utils.tracking import Tracking
    from verl.utils import tensordict_utils as tu

    original_build=FSDPEngine._build_module
    original_step=FSDPEngine.optimizer_step
    original_log=Tracking.log
    original_batch=FSDPEngine.forward_backward_batch
    batch_stats={}

    def build(self):
        if self.model_config.lora_rank or self.model_config.lora_adapter_path:
            raise ValueError('LoRA must be disabled')
        module=original_build(self)
        counts={'total_parameters':sum(p.numel() for p in module.parameters()),
                'trainable_parameters':sum(p.numel() for p in module.parameters() if p.requires_grad),
                'frozen_parameter_tensors':[n for n,p in module.named_parameters() if not p.requires_grad],
                'lora_parameter_tensors':[n for n,p in module.named_parameters() if 'lora_' in n],
                'lora_rank':self.model_config.lora_rank,'use_remove_padding':self.model_config.use_remove_padding,
                'model_path':self.model_config.path,'world_size':dist.get_world_size()}
        assert counts['trainable_parameters']==counts['total_parameters']>0
        assert not counts['frozen_parameter_tensors'] and not counts['lora_parameter_tensors']
        if dist.get_rank()==0:
            path=Path(os.environ['GENCAT_SFT_AUDIT_DIR']);path.mkdir(parents=True,exist_ok=True)
            (path/'parameters.json').write_text(json.dumps(counts,indent=2)+'\n')
            print('GENCAT_FULL_PARAMETER_AUDIT '+json.dumps(counts),flush=True)
        return module

    def step(self):
        value=original_step(self)
        if not math.isfinite(value):raise FloatingPointError(f'Non-finite gradient norm: {value}')
        return value

    def log(self,data,step,backend=None):
        data=dict(data,**batch_stats)
        for name in ('train/loss','train/grad_norm','train/lr'):
            if name in data and not math.isfinite(float(data[name])):raise FloatingPointError(f'Non-finite {name}')
        path=Path(os.environ['GENCAT_SFT_AUDIT_DIR'])/'training_metrics.jsonl'
        with path.open('a') as stream:
            stream.write(json.dumps({'step':step,'metrics':data},default=float)+'\n')
        return original_log(self,data,step,backend)

    def batch(self,data,loss_function,forward_only=False):
        output=original_batch(self,data,loss_function,forward_only)
        if not forward_only:
            batch_stats['train/supervised_tokens']=tu.get_non_tensor_data(data,'batch_num_tokens',default=None)
            # verl returns a postprocessed mapping, not a microbatch list.
            batch_stats['train/postprocessed_output_fields']=len(output)
        return output

    FSDPEngine._build_module=build
    FSDPEngine.optimizer_step=step
    Tracking.log=log
    FSDPEngine.forward_backward_batch=batch


if __name__=='__main__':
    install_guards()
    runpy.run_module('verl.trainer.sft_trainer',run_name='__main__')
