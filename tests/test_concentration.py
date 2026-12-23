import copy

import numpy as np
import pytest

from gencat.concentration import ConcentrationPenalty


def records(a=('Q001','Q002'), b=('Q001','Q002')):
    return [dict(respondent_hash=rid,group_uid=rid,episode_seed=i,split='train',
                 selected_items=list(itemset),failed=False)
            for rid,sets in [('u',[a,a]),('v',[b,b])] for i,itemset in enumerate(sets)]


def test_identical_sets_penalized_but_order_does_not_escape():
    shaper=ConcentrationPenalty(['u','v'],k=2)
    result=shaper.apply(records(b=('Q002','Q001')),1)
    assert result['similarities']==pytest.approx([1]*4)
    assert result['penalties']==pytest.approx([.05]*4)
    assert result['metrics']['concentration/groups_with_one_itemset']==1


def test_disjoint_sets_not_penalized_and_same_respondent_excluded():
    shaper=ConcentrationPenalty(['u','v'],k=2)
    result=shaper.apply(records(b=('Q003','Q004')),1)
    assert result['similarities']==pytest.approx([0]*4)
    assert result['penalties']==pytest.approx([0]*4)


def test_single_item_replacement_remains_similar():
    a=tuple(f'Q{i:03}' for i in range(1,11))
    b=a[:-1]+('Q011',)
    result=ConcentrationPenalty(['u','v'],k=2).apply(records(a,b),1)
    assert result['similarities']==pytest.approx([9/11]*4)
    assert all(0<p<.05 for p in result['penalties'])


def test_different_group_choices_receive_different_advantages():
    rs=records()
    rs[1]['selected_items']=['Q003','Q004']
    result=ConcentrationPenalty(['u','v'],k=2).apply(rs,1)
    assert result['penalties'][0]>.0 and result['penalties'][1]==0
    rewards=np.ones(2)-result['penalties'][:2]
    assert (rewards-rewards.mean())[0]<0<(rewards-rewards.mean())[1]
    assert result['metrics']['concentration/groups_with_penalty_variation']>0


def test_no_training_group_or_validation_leakage():
    for mutation in ['split','rid','group','seed']:
        rs=records()
        if mutation=='split':rs[0]['split']='val'
        elif mutation=='rid':rs[0]['respondent_hash']='test'
        elif mutation=='group':rs[0]['group_uid']='wrong'
        else:rs[0]['episode_seed']=rs[1]['episode_seed']
        with pytest.raises(ValueError):ConcentrationPenalty(['u','v'],k=2).apply(rs,1)


def test_checkpoint_restores_identical_next_rewards():
    first=ConcentrationPenalty(['u','v','w','z'],k=2,window_size=3)
    first.apply(records(),1)
    state=copy.deepcopy(first.state_dict())
    restored=ConcentrationPenalty(['u','v','w','z'],k=2,window_size=3)
    restored.load_state_dict(state)
    rs=records()
    for r in rs:
        r['respondent_hash']={'u':'w','v':'z'}[r['respondent_hash']]
        r['group_uid']=r['respondent_hash']
    assert first.apply(rs,2)==restored.apply(rs,2)
    assert len(restored.window)==3
    assert first.digest()==restored.digest()
    with pytest.raises(ValueError):restored.apply(rs,2)


def test_failed_episodes_keep_failure_penalty_and_do_not_seed_reference():
    rs=records()
    for r in rs:r['failed']=True
    result=ConcentrationPenalty(['u','v'],k=2).apply(rs,1)
    assert result['penalties']==[0]*4
    assert result['metrics']['concentration/window_respondents']==0


def test_reference_weights_respondents_equally_when_success_counts_differ():
    rs=records(a=('Q001',),b=('Q001',))
    rs[3]['failed']=True
    rs.extend(dict(respondent_hash='w',group_uid='w',episode_seed=i,split='train',
                   selected_items=['Q002'],failed=False) for i in range(2))
    result=ConcentrationPenalty(['u','v','w'],k=2).apply(rs,1)
    assert result['similarities'][0]==pytest.approx(.5)


def test_production_config_preserves_requested_batch_and_validation():
    from pathlib import Path
    import yaml
    c=yaml.safe_load((Path(__file__).parents[1]/'configs/train/grpo_k16_kl_steps50_b8_accum4_gc_concentration_v2_t05_val1000.yaml').read_text())
    assert c['data.train_batch_size']==c['trainer.n_gpus_per_node']==8
    assert c['actor_rollout_ref.rollout.n']==16
    assert c['data.train_batch_size']*c['actor_rollout_ref.rollout.n']==128
    assert c['actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu']==4
    assert c['trainer.test_freq']==50 and c['trainer.val_before_train']
    assert c['actor_rollout_ref.rollout.val_kwargs.n']==1
    assert c['actor_rollout_ref.rollout.val_kwargs.temperature']==0
    assert c['gencat_validation']['sampling_k']==0


def v2(train_ids,**kwargs):
    return ConcentrationPenalty(train_ids,k=2,threshold=.4,
        version='question_set_concentration_v2',current_batch_weight=.8,**kwargs)


def test_v2_current_batch_signal_survives_diverse_history():
    import random
    history_ids=[f'h{i}' for i in range(8)]
    shaper=v2(history_ids+['u','v'],window_size=16)
    rng=random.Random(2026)
    old=[]
    for rid in history_ids:
        for i in range(2):
            old.append(dict(respondent_hash=rid,group_uid=rid,episode_seed=i,split='train',
                selected_items=rng.sample([f'Q{q:03}' for q in range(11,43)],10),failed=False))
    shaper.apply(old,1)
    qs=tuple(f'Q{q:03}' for q in range(1,11))
    result=shaper.apply(records(qs,qs),2)
    assert result['current_batch_similarities']==pytest.approx([1]*4)
    assert result['history_similarities']==pytest.approx([1/9]*4)
    assert result['similarities']==pytest.approx([.8+.2/9]*4)
    assert all(p>.03 for p in result['penalties'])


def test_v2_penalty_activates_before_old_threshold():
    rs=records(('Q001','Q002','Q003'),('Q001','Q002','Q004'))
    old=ConcentrationPenalty(['u','v'],k=2).apply(rs,1)
    new=v2(['u','v']).apply(rs,1)
    assert old['penalties']==[0]*4
    assert new['penalties']==pytest.approx([.05*(.5-.4)/.6]*4)


def test_v2_ignores_permutation_and_excludes_own_trajectories():
    identical=v2(['u','v']).apply(records(b=('Q002','Q001')),1)
    assert identical['penalties']==pytest.approx([.05]*4)
    disjoint=v2(['u','v']).apply(records(b=('Q003','Q004')),1)
    assert disjoint['penalties']==[0]*4


def test_v2_restores_exact_next_rewards_and_rejects_v1_checkpoint():
    first=v2(['u','v','w','z'],window_size=4)
    first.apply(records(),1)
    state=copy.deepcopy(first.state_dict())
    restored=v2(['u','v','w','z'],window_size=4)
    restored.load_state_dict(state)
    rs=records(b=('Q003','Q004'))
    for r in rs:r.update(respondent_hash={'u':'w','v':'z'}[r['respondent_hash']],group_uid={'u':'w','v':'z'}[r['group_uid']])
    assert first.apply(rs,2)==restored.apply(rs,2)
    old=ConcentrationPenalty(['u','v'],k=2).state_dict()
    with pytest.raises(ValueError,match='configuration mismatch'):restored.load_state_dict(old)


def test_v2_history_fallback_when_only_one_current_respondent_succeeds():
    shaper=v2(['u','v','w'],window_size=4)
    shaper.apply(records(),1)
    rs=records()
    for r in rs:
        r['respondent_hash']={'u':'w','v':'u'}[r['respondent_hash']]
        r['group_uid']=r['respondent_hash']
        if r['respondent_hash']=='u':r['failed']=True
    result=shaper.apply(rs,2)
    assert result['history_similarities'][:2]==pytest.approx([1,1])
    assert result['current_batch_similarities'][:2]==pytest.approx([0,0])
    assert result['similarities'][:2]==pytest.approx([1,1])
    assert result['penalties'][2:]==[0,0]


def test_v2_disallows_validation_and_invalid_weight():
    rs=records();rs[0]['split']='val'
    with pytest.raises(ValueError,match='Train'):v2(['u','v']).apply(rs,1)
    with pytest.raises(ValueError):ConcentrationPenalty(['u','v'],version='question_set_concentration_v2',current_batch_weight=1.1)


def test_v1_checkpoint_parameters_remain_backward_compatible():
    shaper=ConcentrationPenalty(['u','v'],k=2)
    assert shaper.parameters==dict(k=2,coefficient=.05,threshold=.6,window_size=512)
