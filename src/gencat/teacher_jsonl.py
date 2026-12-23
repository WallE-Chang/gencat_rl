"""Durable local Thinking-teacher journal and reasoning-free SFT records."""
from collections import Counter
import json
import os

from .data import score
from .full_sft import build_full_example


def read_journal(path, repair_tail=False):
    if not path.exists():
        return
    with path.open('r+b' if repair_tail else 'rb') as stream:
        while True:
            start = stream.tell(); line = stream.readline()
            if not line:
                return
            if not line.endswith(b'\n'):
                if not repair_tail:
                    raise ValueError('Incomplete final JSONL line')
                try:
                    record = json.loads(line)
                except (ValueError, UnicodeDecodeError):
                    stream.seek(start); stream.truncate(); stream.flush(); os.fsync(stream.fileno())
                    return
                stream.seek(0, 2); stream.write(b'\n'); stream.flush(); os.fsync(stream.fileno())
                yield record
                return
            # A malformed complete line is corruption, never silently discarded.
            yield json.loads(line)


def journal_index(path, allowed):
    latest = {}; totals = Counter()
    for record in read_journal(path, repair_tail=True):
        rid = record['respondent_hash']
        if rid not in allowed:
            raise ValueError('Journal contains a non-Train or wrong-shard respondent')
        old = latest.get(rid)
        if old and (old['status'] == 'valid' or record['attempt'] <= old['attempt']):
            raise ValueError('Duplicate success or nonmonotonic journal attempt')
        latest[rid] = {'status': record['status'], 'attempt': record['attempt']}
        totals.update(record['usage_summary'])
    return latest, totals


def build_record(ds, row, attempt):
    rid = row['respondent_hash']
    if rid not in ds.splits['train'] or rid in ds.splits['val'] or rid in ds.splits['test']:
        raise ValueError('Only Train histories may enter the teacher journal')
    if score(ds.responses_private[rid]) != ds.scores_private[rid]:
        raise ValueError('Stored full42 gold scoring mismatch')
    totals = Counter(calls=0, invalid=0, prompt_tokens=0, completion_tokens=0,
                     reasoning_tokens=0, reasoning_end_tokens=0, answer_tokens=0,
                     reasoning_unclosed=0, reasoning_budget_hits=0, length_finishes=0)
    for call in row['trajectory']:
        u = call['usage']
        if u['thinking_mode'] != 'on' or u['chat_template_kwargs'].get('enable_thinking') is not True:
            raise ValueError('Thinking teacher must explicitly enable reasoning')
        if u['chat_template_kwargs'].get('preserve_thinking') is not False:
            raise ValueError('Reasoning must not enter later history')
        if not u['reasoning_tokens'] <= u['thinking_budget'] == 6000:
            raise ValueError('Thinking budget mismatch or violation')
        if not u['completion_tokens'] <= u['max_output_tokens'] == 8000:
            raise ValueError('Total output budget mismatch or violation')
        if u['completion_tokens'] != u['reasoning_tokens'] + u['reasoning_end_tokens'] + u['answer_tokens']:
            raise ValueError('Generated-token accounting mismatch')
        totals.update({k: u[k] for k in ['prompt_tokens', 'completion_tokens', 'reasoning_tokens',
                                        'reasoning_end_tokens', 'answer_tokens']})
        totals.update(calls=1, invalid=int(not call['valid']),
                      reasoning_unclosed=int(not u['reasoning_completed']),
                      reasoning_budget_hits=int(u['reasoning_tokens'] == 6000),
                      length_finishes=int(u['finish_reason'] == 'length'))
        if call['valid']:
            json.loads(call['raw_output'])
    sample = None if row['failed'] else build_full_example(ds, row, allow_thinking_teacher=True)
    if sample:
        sample['metadata'].update(teacher_id='qwen27-thinking6k',
                                  teacher_model_revision='local checkpoint; upstream immutable revision unavailable')
        if any('<think>' in m['content'] or '</think>' in m['content'] for m in sample['messages']):
            raise ValueError('Reasoning content must never enter student messages')
    return {'respondent_hash': rid, 'status': 'failed' if row['failed'] else 'valid',
            'attempt': attempt, 'row_private': row, 'sft': sample, 'usage_summary': dict(totals)}
