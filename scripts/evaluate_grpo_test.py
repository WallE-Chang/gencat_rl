"""Evaluate an exported GRPO checkpoint with its native episode protocol on Test1000."""

import argparse
import asyncio
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

from gencat.data import Dataset, dump
from gencat.grpo_rollout import episode


async def evaluate(args):
    from vllm import AsyncEngineArgs, AsyncLLMEngine, SamplingParams
    from vllm.inputs import TokensPrompt
    from vllm.sampling_params import RequestOutputKind

    ds = Dataset(args.data)
    ids = ds.splits['test'][:args.limit]
    assert len(ids) == len(set(ids)) == args.limit
    assert set(ids).isdisjoint(ds.splits['train'])
    assert set(ids).isdisjoint(ds.splits['val'])
    args.out.mkdir(parents=True, exist_ok=True)
    journal = args.out / 'rows_seed11_budget10_private.jsonl'
    cached = {}
    if journal.exists():
        with journal.open() as stream:
            for line in stream:
                row = json.loads(line)
                cached[row['respondent_hash']] = row
        if not cached.keys() <= set(ids):
            raise ValueError('GRPO cache contains a different cohort')
    dump(args.out/'config.json', dict(split='test', limit=args.limit, seeds=[11], budget=10,
         generation_temperature=0, rollout_protocol='gencat.grpo_rollout.episode',
         model=str(args.model), data=str(args.data), tensor_parallel_size=args.tensor_parallel_size))
    engine = AsyncLLMEngine.from_engine_args(AsyncEngineArgs(
        model=str(args.model), dtype='bfloat16', tensor_parallel_size=args.tensor_parallel_size,
        gpu_memory_utilization=.35, max_model_len=262144, max_num_seqs=64,
        max_num_batched_tokens=8192, enforce_eager=True, enable_prefix_caching=True,
        gdn_prefill_backend='triton', disable_log_stats=True, generation_config='vllm',
    ))
    tokenizer = engine.get_tokenizer()

    async def score(rid):
        call_index = 0

        async def generate(prompt, params):
            nonlocal call_index
            key = f'11:{rid}:{call_index}'
            seed = int.from_bytes(hashlib.sha256(key.encode()).digest()[:4], 'big')
            request_id = f'{rid}:{call_index}'
            call_index += 1
            sampling = SamplingParams(**params, logprobs=0, seed=seed,
                                      output_kind=RequestOutputKind.FINAL_ONLY)
            async for reply in engine.generate(TokensPrompt(prompt_token_ids=prompt), sampling, request_id):
                completion = reply.outputs[0]
            token_ids = completion.token_ids
            log_probs = [logs[token].logprob for token, logs in zip(token_ids, completion.logprobs)]
            return SimpleNamespace(token_ids=token_ids, log_probs=log_probs)

        audit = (await episode(ds, rid, tokenizer, generate,
                 {'temperature': 0, 'top_p': 1.0, 'top_k': -1}, rollout_split='test',
                 reward_config={'reward_version': 'score_only_v3', 'min_score_reward': .9}))['audit']
        return dict(respondent_hash=rid, questions_asked=audit['questions'],
                    selected_items=audit['selected_items'], failed=audit['failed'],
                    prediction_normalized=audit['prediction_normalized'],
                    gold_raw_private=audit['gold_raw_private'], trajectory=audit['steps'])

    try:
        pending = [rid for rid in ids if rid not in cached]
        with journal.open('a') as stream:
            for start in range(0, len(pending), 100):
                chunk = await asyncio.gather(*(score(rid) for rid in pending[start:start+100]))
                for row in chunk:
                    cached[row['respondent_hash']] = row
                    stream.write(json.dumps(row, ensure_ascii=False)+'\n')
                stream.flush()
                print(f'Test GRPO {len(cached)}/{len(ids)}', flush=True)
        dump(args.out/'rows_seed11_budget10_private.json', [cached[rid] for rid in ids])
    finally:
        engine.shutdown()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--limit', type=int, default=1000)
    parser.add_argument('--tensor-parallel-size', type=int, default=2)
    asyncio.run(evaluate(parser.parse_args()))
