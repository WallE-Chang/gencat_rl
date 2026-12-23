from gencat.env import FullResponseCATEnv

def test_monotonicity(dataset):
    e=FullResponseCATEnv(dataset); e.reset('u')
    gold={d:v/42 for d,v in dataset.scores_private['u'].items()}
    good=e.compute_terminal_reward(gold)['reward']
    assert good>e.compute_terminal_reward(dict.fromkeys(gold,0))['reward']
    e.step({'action':'ASK','item_id':'Q001'})
    assert good>e.compute_terminal_reward(gold)['reward']
