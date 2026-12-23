"""GenCAT worker with a cache handoff before waking colocated vLLM weights."""
import torch
from verl.single_controller.base.decorator import Dispatch, register
from verl.utils.memory_utils import aggressive_empty_cache
from verl.workers.engine_workers import ActorRolloutRefWorker


class GenCATActorRolloutRefWorker(ActorRolloutRefWorker):
    @register(dispatch_mode=Dispatch.ONE_TO_ALL, blocking=False)
    async def update_weights(self, global_steps=None, mode="auto"):
        effective_mode = mode if mode != "auto" else self.config.rollout.checkpoint_engine.backend
        if effective_mode == "naive" and self.config.rollout.free_cache_engine:
            # Native verl clears the training allocator AFTER waking vLLM weights.
            # Cached activations can exhaust physical memory during that earlier
            # cuMem mapping. Release unused cache on every training rank first.
            # A TP server wakes multiple GPUs, so all ranks must finish cleanup
            # before any rank asks its server to wake up.
            before = torch.cuda.memory_reserved()
            aggressive_empty_cache(force_sync=True)
            after = torch.cuda.memory_reserved()
            torch.distributed.barrier()
            if torch.distributed.get_rank() == 0:
                print(f"GenCAT pre-wake cache cleanup: step={global_steps} "
                      f"reserved_before={before} reserved_after={after}", flush=True)
        return await super().update_weights(global_steps=global_steps, mode=mode)
