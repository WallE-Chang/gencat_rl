"""Native verl training with GenCAT reward component metrics on every step."""
from pathlib import Path
from unittest.mock import patch

import hydra
import ray
import verl
from verl.trainer import main_ppo
from verl.trainer.ppo import ray_trainer

from gencat.reward_logging import reward_component_metrics
from gencat.verl_trainer import GenCATRayPPOTrainer


def compute_data_metrics(batch, use_critic=True):
    metrics = native_data_metrics(batch=batch, use_critic=use_critic)
    metrics.update(reward_component_metrics(batch.non_tensor_batch))
    metrics.update(getattr(batch,'meta_info',{}).get('gencat_concentration_metrics',{}))
    return metrics


native_data_metrics = ray_trainer.compute_data_metrics


class GenCATTaskRunner(main_ppo.TaskRunner):
    def add_actor_rollout_worker(self, config):
        if not config.get('gencat_runtime', {}).get('clear_cache_before_rollout_wake', False):
            return super().add_actor_rollout_worker(config)
        from verl.workers import engine_workers
        from gencat.verl_worker import GenCATActorRolloutRefWorker
        with patch.object(engine_workers, 'ActorRolloutRefWorker', GenCATActorRolloutRefWorker):
            return super().add_actor_rollout_worker(config)

    def run(self, config):
        # Install inside the Ray driver process, where native step logging runs.
        # The context restores the installed library's function when training exits.
        with patch.object(ray_trainer, 'compute_data_metrics', compute_data_metrics), \
             patch.object(main_ppo,'RayPPOTrainer',GenCATRayPPOTrainer):
            return super().run(config)


@hydra.main(
    config_path=str(Path(verl.__file__).parent / 'trainer' / 'config'),
    config_name='ppo_trainer',
    version_base=None,
)
def main(config):
    main_ppo.auto_set_device(config)
    config = main_ppo.migrate_legacy_reward_impl(config)
    runner = ray.remote(num_cpus=1)(GenCATTaskRunner)
    main_ppo.run_ppo(config, task_runner_class=runner)


if __name__ == '__main__':
    main()
