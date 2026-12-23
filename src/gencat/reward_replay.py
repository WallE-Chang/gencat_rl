"""Recompute recorded rewards using private Train answers and original actions."""
import math

from gencat.env import FullResponseCATEnv, ProtocolError


def replay_reward(dataset, audit):
    respondent = audit['respondent_hash']
    if audit['split'] != 'train' or respondent not in dataset.splits['train']:
        raise ValueError('Reward replay requires a Train respondent')
    env = FullResponseCATEnv(dataset, **audit.get('reward_config', {}))
    env.reset(respondent)
    done = False
    info = None
    for step in audit['steps']:
        raw = step['raw_output']
        try:
            if '<think>' in raw or '</think>' in raw:
                raise ProtocolError('Unexpected Thinking')
            _, done, info = env.step(raw)
            valid = True
        except ProtocolError:
            valid = False
        if valid != step['valid']:
            raise ValueError('Replayed action validity differs from recorded validity')
    if audit['failed']:
        _, info = env.fail()
    elif not done:
        raise ValueError('Successful episode has no terminal STOP')
    if info['questions_asked'] != audit['questions']:
        raise ValueError('Replayed question count differs from recorded count')
    shaping=audit.get('concentration_shaping')
    if shaping:
        if shaping['version'] not in ('question_set_concentration_v1','question_set_concentration_v2') or not math.isclose(info['reward'],shaping['base_reward'],abs_tol=1e-9):
            raise ValueError('Concentration base reward mismatch')
        from pathlib import Path
        import json
        ledger=json.loads(Path(shaping['ledger']).read_text())
        if ledger['parameters'].get('version','question_set_concentration_v1')!=shaping['version']:
            raise ValueError('Concentration reward version differs from ledger')
        matches=[r for r in ledger['episodes'] if r['group_uid']==audit['group_uid'] and
                 r['episode_seed']==audit['episode_seed'] and
                 r['respondent_hash']==respondent and math.isclose(r['base_reward'],info['reward'],abs_tol=1e-9) and
                 math.isclose(r['penalty'],shaping['penalty'],abs_tol=1e-9)]
        if not matches or not 0<=shaping['penalty']<=ledger['parameters']['coefficient']:
            raise ValueError('Concentration reward ledger mismatch')
        info.update(concentration_penalty=shaping['penalty'],concentration_similarity=shaping['similarity'])
        info['reward']-=shaping['penalty']
    if not math.isclose(info['reward'], audit['reward'], abs_tol=1e-9, rel_tol=1e-9):
        raise ValueError('Replayed total reward differs from recorded reward')
    return info
