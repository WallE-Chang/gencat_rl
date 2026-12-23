"""Train-only random-question SFT construction; no simulated people or LLM predictions."""
import hashlib
import json
import random

from .data import SCORE_MAX, N_ITEMS, RESPONSE_MAX, DATASET_NAME, DIMS, ITEM_IDS
from .env import FullResponseCATEnv
from .multiturn import FORMAT, INFO_PROMPT, initial_messages, answer_feedback


def random_questions(respondent_hash, seed=11):
    digest = hashlib.sha256(f'random10_v1:{seed}:{respondent_hash}'.encode()).digest()
    return random.Random(int.from_bytes(digest[:8], 'big')).sample(ITEM_IDS, 10)


def build_random_example(ds, respondent_hash, seed=11):
    if (respondent_hash not in ds.splits['train'] or respondent_hash in ds.splits['val']
            or respondent_hash in ds.splits['test']):
        raise ValueError('Random SFT construction accepts Train respondents only')
    env = FullResponseCATEnv(ds, max_questions=10)
    messages = initial_messages(env.reset(respondent_hash), INFO_PROMPT)
    items = random_questions(respondent_hash, seed)
    for item in items:
        action = json.dumps(dict(action='ASK', item_id=item), separators=(',', ':'))
        state, done, _ = env.step(action)
        assert not done
        messages.extend([dict(role='assistant', content=action), answer_feedback(state)])
    assert state['must_stop'] and state['asked_count'] == 10
    target = dict(action='STOP', scores={d: round(ds.scores_private[respondent_hash][d]/SCORE_MAX, 6) for d in DIMS})
    messages.append(dict(role='assistant', content=json.dumps(target)))
    return dict(messages=messages, enable_thinking=False,
                loss_masking='all_assistant_completions; system/user and assistant headers masked',
                metadata=dict(dataset_sha256=ds.manifest['sha256'], split='train',
                    respondent_hash=respondent_hash, teacher_id='random_without_replacement_v1',
                    selection_seed=seed, seed_policy='sha256(random10_v1:seed:respondent)-uint64',
                    questions_asked=10, conversation_format=FORMAT, prompt_version=INFO_PROMPT,
                    label_source='real_full_'+DATASET_NAME+'_score', score_normalization=f'zero-based raw / {SCORE_MAX}; rounded to 6 decimals',
                    supervision='all_assistant_ASK_and_gold_terminal', thinking_mode='off',
                    teacher_thinking_mode='not_applicable', selection_depends_on_answers=False,
                    source_kind='random_supervision_construction', generation_model_calls=0))
