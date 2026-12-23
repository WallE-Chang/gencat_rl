"""Native verl trainer extension: reward shaping, resumable state, fixed Val cohort."""
from collections import defaultdict
from contextlib import nullcontext
import json
from pathlib import Path
import shutil
import time
from unittest.mock import patch

import numpy as np
import torch
from verl.trainer.ppo import ray_trainer

from gencat.concentration import ConcentrationPenalty
from gencat.data import Dataset, dump
from gencat.online_validation import validation_summary

NativeTrainer = ray_trainer.RayPPOTrainer
native_compute_advantage = ray_trainer.compute_advantage
native_extract_reward = ray_trainer.extract_reward


class GenCATRayPPOTrainer(NativeTrainer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        import os
        self.gencat_ds = Dataset(os.environ.get('GENCAT_DATA','data/processed/dass42'))
        self.gencat_root = Path(self.config.trainer.default_local_dir)
        settings = dict(self.config.get('gencat_concentration', {}))
        enabled = settings.pop('enabled', False)
        self.concentration = (ConcentrationPenalty(self.gencat_ds.splits['train'],
            k=int(self.config.actor_rollout_ref.rollout.n), **settings) if enabled else None)

    def fit(self):
        context = (patch.object(ray_trainer,'compute_advantage',self._gencat_advantage)
                   if self.concentration is not None else nullcontext())
        with context:
            return super().fit()

    def _gencat_advantage(self, batch, **kwargs):
        if batch.meta_info.get('validate',False):
            raise ValueError('Validation must never enter policy advantage computation')
        paths = [Path(p) for p in batch.non_tensor_batch['gencat_audit_path']]
        records = [json.loads(path.read_text()) for path in paths]
        before = self.concentration.state_dict()
        result = self.concentration.apply(records, self.global_steps)
        penalties = torch.tensor(result['penalties'],dtype=batch.batch['token_level_scores'].dtype,
                                 device=batch.batch['token_level_scores'].device)
        response_mask = batch.batch['response_mask']
        positions = torch.arange(response_mask.shape[1],device=response_mask.device)[None,:]
        last = (positions*response_mask).max(dim=1).values.long()
        shaped_scores = batch.batch['token_level_scores'].clone()
        shaped_rewards = batch.batch['token_level_rewards'].clone()
        rows = torch.arange(len(records),device=shaped_scores.device)
        shaped_scores[rows,last] -= penalties
        shaped_rewards[rows,last] -= penalties
        batch.batch['token_level_scores'],batch.batch['token_level_rewards'] = shaped_scores,shaped_rewards
        batch.non_tensor_batch['gencat_concentration_penalty'] = np.array(result['penalties'])
        batch.non_tensor_batch['gencat_concentration_similarity'] = np.array(result['similarities'])
        batch.non_tensor_batch['gencat_concentration_current_batch_similarity'] = np.array(result['current_batch_similarities'])
        batch.non_tensor_batch['gencat_concentration_history_similarity'] = np.array(result['history_similarities'])
        batch.non_tensor_batch['gencat_reward_before_concentration'] = batch.non_tensor_batch['gencat_reward'].copy()
        batch.non_tensor_batch['gencat_reward'] = batch.non_tensor_batch['gencat_reward']-np.array(result['penalties'])
        batch.meta_info['gencat_concentration_metrics'] = result['metrics']
        by_user=defaultdict(list)
        for record in records:
            if 'score_reward' in record['reward_components']:
                by_user[record['group_uid']].append(record['reward_components']['score_reward'])
        if by_user:
            score_std=float(np.mean([np.std(values) for values in by_user.values()]))
            result['metrics']['concentration/mean_group_score_reward_std']=score_std
            result['metrics']['concentration/penalty_to_score_std_ratio']=result['metrics']['concentration/mean_group_penalty_std']/max(score_std,1e-8)
        ledger = self.gencat_root/'concentration_batches'/f'step_{self.global_steps:06d}.json'
        ledger.parent.mkdir(exist_ok=True)
        summaries = []
        for index,(path,record) in enumerate(zip(paths,records)):
            base = record['reward']
            shaping = dict(version=self.concentration.version,global_step=self.global_steps,
                           penalty=result['penalties'][index],similarity=result['similarities'][index],
                           base_reward=base,ledger=str(ledger),
                           current_batch_similarity=result['current_batch_similarities'][index],
                           history_similarity=result['history_similarities'][index],
                           state_before_sha256=result['state_before_sha256'])
            record.update(concentration_shaping=shaping,reward=base-shaping['penalty'])
            record['reward_components'].update(reward=record['reward'],
                concentration_penalty=shaping['penalty'],concentration_similarity=shaping['similarity'])
            record['reward_components'].update(concentration_current_batch_similarity=shaping['current_batch_similarity'],
                                               concentration_history_similarity=shaping['history_similarity'])
            path.write_text(json.dumps(record)+'\n')
            summaries.append(dict(episode=path.name,respondent_hash=record['respondent_hash'],
                                  group_uid=record['group_uid'],episode_seed=record['episode_seed'],base_reward=base,
                                  effective_reward=record['reward'],penalty=shaping['penalty'],
                                  current_batch_similarity=shaping['current_batch_similarity'],history_similarity=shaping['history_similarity'],
                                  similarity=shaping['similarity']))
        dump(ledger,dict(global_step=self.global_steps,parameters=self.concentration.parameters,
                        state_before_sha256=result['state_before_sha256'],
                        state_after_sha256=result['state_after_sha256'],episodes=summaries,
                        reference_state_before=before if self.global_steps==1 else None))
        return native_compute_advantage(batch,**kwargs)

    def _save_checkpoint(self):
        if self.concentration is not None:
            folder = self.gencat_root/f'global_step_{self.global_steps}'
            folder.mkdir(parents=True,exist_ok=True)
            path = folder/'gencat_concentration.json'
            tmp = path.with_suffix('.tmp')
            dump(tmp,self.concentration.state_dict())
            tmp.replace(path)
        return super()._save_checkpoint()

    def _load_checkpoint(self):
        result = super()._load_checkpoint()
        if self.concentration is not None and self.global_steps:
            path = self.gencat_root/f'global_step_{self.global_steps}'/'gencat_concentration.json'
            self.concentration.load_state_dict(json.loads(path.read_text()))
            if self.concentration.last_step != self.global_steps:
                raise ValueError('Concentration state and model checkpoint steps differ')
        if self.concentration is not None:
            # Rollouts after the last durable model checkpoint must not be
            # mistaken for resumed training or overwrite their old reward ledger.
            committed=set()
            orphaned=[]
            for ledger in (self.gencat_root/'concentration_batches').glob('step_*.json'):
                data=json.loads(ledger.read_text())
                if data['global_step']<=self.global_steps:
                    committed.update(row['episode'] for row in data['episodes'])
                else:
                    orphaned.append(ledger)
            orphaned.extend(p for p in (self.gencat_root/'episodes').glob('*.json') if p.name not in committed)
            if orphaned:
                folder=self.gencat_root/'orphaned_before_resume'/str(time.time_ns())
                for path in orphaned:
                    target=folder/path.parent.name/path.name
                    target.parent.mkdir(parents=True,exist_ok=True)
                    shutil.move(str(path),target)
        return result

    def _validate(self, merged=False):
        settings = self.config.get('gencat_validation',{})
        if not settings.get('enabled',False):
            return super()._validate(merged=merged)
        if merged:
            raise ValueError('GenCAT fixed-cohort validation does not support merged validation')
        all_metrics = {}
        original_n = self.config.actor_rollout_ref.rollout.val_kwargs.n
        generate = self.async_rollout_manager.generate_sequences
        modes=[('greedy',1)]
        if int(settings.get('sampling_k',0))>0:
            modes.append(('sampling',int(settings['sampling_k'])))
        for mode,k in modes:
            audits = []
            def generate_validation(batch):
                repeats = defaultdict(int)
                sample_indices = []
                for extra in batch.non_tensor_batch['extra_info']:
                    rid = extra['respondent_hash']
                    sample_indices.append(repeats[rid] % k)
                    repeats[rid] += 1
                n = len(sample_indices)
                batch.non_tensor_batch['gencat_validation_mode'] = np.array([mode]*n,dtype=object)
                batch.non_tensor_batch['gencat_validation_step'] = np.array([self.global_steps]*n)
                batch.non_tensor_batch['gencat_validation_repeat'] = np.array(sample_indices)
                return generate(batch)
            def capture_reward(batch):
                if not batch.meta_info.get('validate',False):
                    raise ValueError('Validation reward hook received training data')
                audits.extend(json.loads(Path(p).read_text()) for p in batch.non_tensor_batch['gencat_audit_path'])
                return native_extract_reward(batch)
            started = time.perf_counter()
            try:
                self.config.actor_rollout_ref.rollout.val_kwargs.n = k
                with patch.object(self.async_rollout_manager,'generate_sequences',generate_validation), \
                     patch.object(ray_trainer,'extract_reward',capture_reward):
                    native_metrics = super()._validate()
                all_metrics.update({f'{key}/{mode}':v for key,v in native_metrics.items()})
                folder = self.gencat_root/'validation'/f'step_{self.global_steps:06d}'/mode
                all_metrics.update(validation_summary(audits,self.gencat_ds,folder,mode,k,self.global_steps,
                    limit=int(settings.get('cohort_size',100))))
                elapsed = time.perf_counter()-started
                all_metrics[f'val/{mode}/wall_seconds'] = elapsed
                dump(folder/'runtime.json',dict(wall_seconds=elapsed,api_cost=0,
                     gpu_count=self.config.trainer.n_gpus_per_node*self.config.trainer.nnodes,
                     tensor_parallel_size=self.config.actor_rollout_ref.rollout.tensor_model_parallel_size,
                     gpu_price_per_hour=None,backend='native verl/vLLM live rollout'))
            finally:
                self.config.actor_rollout_ref.rollout.val_kwargs.n = original_n
        return all_metrics
