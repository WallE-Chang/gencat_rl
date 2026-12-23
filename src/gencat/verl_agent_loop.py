"""Installed verl AgentLoop adapter, with environment-side real answers and reward."""
import json
import os
import time
import hashlib
from pathlib import Path
from functools import lru_cache
from uuid import uuid4
from verl.experimental.agent_loop.agent_loop import AgentLoopBase,AgentLoopOutput
from gencat.data import Dataset
from gencat.grpo_rollout import episode
from gencat.reward_logging import reward_extra_info

@lru_cache(maxsize=1)
def dataset():return Dataset(os.environ.get('GENCAT_DATA','data/processed/dass42'))

class GenCATLoop(AgentLoopBase):
    validation_role = False

    async def run(self,sampling_params,**kwargs):
        rid=kwargs['extra_info']['respondent_hash']
        validation=bool(getattr(self,'validation_role',False))
        mode=kwargs.get('gencat_validation_mode')
        if validation != (mode is not None):raise ValueError('Train/Val agent role does not match invocation')
        repeat=int(kwargs.get('gencat_validation_repeat',0));step=int(kwargs.get('gencat_validation_step',-1))
        run_seed=11*(repeat+1)
        seed=(int.from_bytes(hashlib.sha256(f'{run_seed}:{rid}:0'.encode()).digest()[:4],'big')
              if validation else uuid4().int % (2**32))
        if validation:
            if mode not in ('greedy','sampling'):raise ValueError('Unknown validation mode')
            sampling_params=dict(sampling_params,temperature=0 if mode=='greedy' else .7,top_p=1.,top_k=-1)
        call_index=0;generation_seconds=0.0
        async def generate(ids,params):
            nonlocal call_index,generation_seconds
            request_seed=(int.from_bytes(hashlib.sha256(f'{run_seed}:{rid}:{call_index}'.encode()).digest()[:4],'big')
                          if validation else (seed+call_index) % (2**32))
            params=dict(params,seed=request_seed);call_index+=1
            start=time.perf_counter()
            output=await self.server_manager.generate(request_id=uuid4().hex,prompt_ids=ids,sampling_params=params)
            generation_seconds+=time.perf_counter()-start
            return output
        reward_config = dict(self.config.get('gencat_reward', {}))
        result=await episode(dataset(),rid,self.tokenizer,generate,sampling_params,reward_config=reward_config,
                             rollout_split='val' if validation else 'train')
        audit=result.pop('audit');audit.update(group_uid=str(kwargs['uid']),episode_seed=seed,
            seed_policy=('SHA256(run seed:respondent hash:call index) first uint32' if validation
                         else 'recorded episode uint32 seed + call index; independent requests'))
        for key in ['prompt_ids','response_ids','response_mask','response_logprobs']:audit[key]=result[key]
        audit['generation_seconds']=generation_seconds
        audit.update(validation_mode=mode,validation_repeat=repeat if validation else None,
                     validation_step=step if validation else None,run_seed=run_seed if validation else None,
                     generation_temperature=sampling_params.get('temperature'))
        directory=Path(os.environ['GENCAT_RL_RUN'])
        directory=(directory/'validation'/f'step_{step:06d}'/mode/'episodes' if validation else directory/'episodes')
        directory.mkdir(parents=True,exist_ok=True)
        path=directory/(uuid4().hex+'.json')
        path.write_text(json.dumps(audit)+'\n')
        return AgentLoopOutput(**result,metrics={'generate_sequences':generation_seconds},extra_fields={
            'gencat_audit_path':str(path),'reward_extra_info':{
            **reward_extra_info(audit['reward_components']),
            'questions':audit['questions'],'episode_failed':int(audit['failed']),
            'policy_tokens':audit['policy_tokens'],'masked_context_tokens':audit['masked_context_tokens']}})


class GenCATValLoop(GenCATLoop):
    """Evaluation-only role: never accepts Train or Test respondents."""
    validation_role = True
