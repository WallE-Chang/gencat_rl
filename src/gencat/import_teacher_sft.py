"""Validate imported DASS teacher histories against the real Train environment."""
import json
import re

from .data import DATASET_NAME, SCORE_MAX, score
from .env import FullResponseCATEnv, parse_action
from .multiturn import FORMAT, INFO_PROMPT, answer_feedback, initial_messages


def clean_teacher_example(ds, example):
    """Rebuild public messages; never copy reasoning or imported final labels."""
    if DATASET_NAME != 'dass42':
        raise ValueError('Imported teacher data requires the DASS adapter')
    metadata = example['metadata']
    rid = metadata['respondent_hash']
    # The caller supplies sets for efficient full-corpus validation.
    if metadata.get('split') != 'train' or rid not in ds.splits['train']:
        raise ValueError('Only Train respondents may enter SFT')
    if metadata.get('dataset_sha256') != ds.manifest['sha256']:
        raise ValueError('Dataset fingerprint mismatch')
    if metadata.get('prompt_version') != INFO_PROMPT or metadata.get('conversation_format') != FORMAT:
        raise ValueError('Unexpected teacher prompt format')
    source = example['messages']
    if len(source) < 3 or len(source) % 2 != 1:
        raise ValueError('Expected a complete multi-turn conversation')
    env = FullResponseCATEnv(ds, max_questions=10)
    state = env.reset(rid)
    messages = initial_messages(state, INFO_PROMPT)
    for actual, expected in zip(source[:2], messages):
        if actual.get('role') != expected['role'] or json.loads(actual['content']) != json.loads(expected['content']):
            raise ValueError('Public System/START differs from the real environment')
    stripped_blocks = 0
    order = []
    original_terminal = None
    for index in range(2, len(source), 2):
        message = source[index]
        if message.get('role') != 'assistant' or not isinstance(message.get('content'), str):
            raise ValueError('Expected assistant action')
        text, removed = re.subn(r'<think>.*?</think>', '', message['content'], flags=re.DOTALL)
        stripped_blocks += removed
        if '<think' in text or '</think' in text:
            raise ValueError('Malformed thinking tag')
        action = parse_action(text.strip())
        if index == len(source) - 1:
            if action['action'] != 'STOP':
                raise ValueError('Missing final STOP')
            original_terminal = action['scores']
            raw_gold = score(ds.responses_private[rid])
            if raw_gold != ds.scores_private[rid]:
                raise ValueError('Stored gold does not match full42 scoring')
            action = {'action': 'STOP', 'scores': {d: round(v / SCORE_MAX, 6) for d, v in raw_gold.items()}}
            messages.append({'role': 'assistant', 'content': json.dumps(action)})
        else:
            if action['action'] != 'ASK':
                raise ValueError('STOP must be terminal')
            state, done, _ = env.step(action)
            if done:
                raise ValueError('Unexpected terminal ASK')
            expected = answer_feedback(state)
            actual = source[index + 1]
            if actual.get('role') != 'user' or json.loads(actual['content']) != json.loads(expected['content']):
                raise ValueError('Feedback differs from selected real answer or leaks extra fields')
            messages.extend([{'role': 'assistant', 'content': json.dumps(action, separators=(',', ':'))}, expected])
            order.append(action['item_id'])
    if metadata.get('questions_asked') != len(order):
        raise ValueError('Question count mismatch')
    clean_metadata = {
        'dataset_sha256': ds.manifest['sha256'], 'split': 'train', 'respondent_hash': rid,
        'label_source': 'real_full_DASS42_score', 'thinking_mode': 'off',
        'teacher_thinking_mode': metadata.get('teacher_thinking_mode', 'missing'),
        'teacher_id': metadata.get('teacher_id', 'deepseek-flash'),
        'teacher_model_revision': metadata.get('teacher_model_revision', 'missing'),
        'questions_asked': len(order), 'conversation_format': FORMAT, 'prompt_version': INFO_PROMPT,
        'score_normalization': 'raw / 42; rounded to 6 decimals',
        'supervision': 'all_assistant_ASK_and_gold_terminal',
    }
    clean = {'metadata': clean_metadata, 'messages': messages, 'enable_thinking': False,
             'loss_masking': 'all_assistant_completions; system/user and assistant headers masked'}
    stats = {
        'removed_separate_thinking_entries': len(example.get('assistant_thinking', [])),
        'removed_inline_thinking_blocks': stripped_blocks,
        'terminal_label_changed': original_terminal != json.loads(messages[-1]['content'])['scores'],
    }
    return clean, stats, order
