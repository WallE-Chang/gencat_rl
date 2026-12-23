"""Use a subprocess so the legacy DASS suite keeps its default adapter."""
import os
import subprocess
import sys


def test_ipip_key_protocol_and_partial_estimators():
    code='''
import json
from types import SimpleNamespace
from gencat.data import DIMS, GROUPS, ITEM_IDS, item_value, score
from gencat.env import FullResponseCATEnv, parse_action, ProtocolError
from gencat.agents import features
from gencat.rule_scoring import estimate_scores
from gencat.random_sft import build_random_example
assert len(DIMS)==5 and len(ITEM_IDS)==50
assert item_value('Q002',1)==4 and item_value('Q001',5)==4
assert item_value('Q011',5)==0 and item_value('Q012',5)==4
answers={q:(1 if item_value(q,1)==4 else 5) for q in ITEM_IDS}
gold={d:sum(item_value(f'Q{i:03}',answers[f'Q{i:03}']) for i in GROUPS[d]) for d in DIMS}
assert set(gold.values())=={40}
assert score(answers)==gold
assert set(score(dict.fromkeys(ITEM_IDS,3)).values())=={20}
assert set(score({q:6-v for q,v in answers.items()}).values())=={0}
bank=[dict(item_id=q,question_text=q,dimension=d,reverse=item_value(q,1)==4,valid_responses=[1,2,3,4,5]) for d in DIMS for q in [f'Q{i:03}' for i in GROUPS[d]]]
ds=SimpleNamespace(items_public=bank,responses_private={'train':answers},scores_private={'train':gold},splits={'train':['train'],'val':[],'test':[]},train_stats={'mean':gold,'std':dict.fromkeys(DIMS,1)},manifest={'sha256':'fixture'})
env=FullResponseCATEnv(ds);state=env.reset('train');assert state['remaining']==50
assert features([state]).shape==(1,101)
for q in ITEM_IDS[:10]:state,done,_=env.step({'action':'ASK','item_id':q})
assert state['must_stop'] and state['remaining']==40
_,done,info=env.step({'action':'STOP','scores':dict.fromkeys(DIMS,1)})
assert done and info['score_loss']==0
try:parse_action({'action':'STOP','scores':{'D':0,'A':0,'S':0}})
except ProtocolError:pass
else:raise AssertionError('accepted DASS dimensions')
means={q:4.0 for q in ITEM_IDS}
for method in ['prorate','train_mean_impute']:
    pred,counts=estimate_scores({ITEM_IDS[0]:answers[ITEM_IDS[0]]},means,method)
    assert set(pred.values())=={1.0}
example=build_random_example(ds,'train');assert len(example['messages'])==23
assert set(json.loads(example['messages'][-1]['content'])['scores'].values())=={1.0}
assert 'EST=Emotional Stability' in example['messages'][0]['content']
from gencat.multiturn import collect_multiturn
from gencat.full_sft import build_full_example
class Actor:
    def act_conversation(self, conversation):
        n=sum(m['role']=='assistant' for m in conversation)
        action={'action':'ASK','item_id':ITEM_IDS[n]} if n<2 else {'action':'STOP','scores':dict.fromkeys(DIMS,1)}
        return json.dumps(action), {'thinking_mode':'off'}
row=collect_multiturn(ds,'train',Actor())
assert row['questions_asked']==2 and not row['failed']
full=build_full_example(ds,row)
assert json.loads(full['messages'][-1]['content'])['scores']==dict.fromkeys(DIMS,1)

'''
    subprocess.run([sys.executable,'-c',code],env=dict(os.environ,GENCAT_DATASET='ipip50'),check=True)


def test_ipip_grpo_failure_fallback_and_validation_dimensions():
    from pathlib import Path
    import pytest
    if not (Path(__file__).parents[1]/'outputs/ipip50_100k/teacher9_sft/hf_final').exists():
        pytest.skip('Requires local trained Qwen3.5-9B SFT checkpoint')
    code='''
import asyncio
import tempfile
from pathlib import Path
from types import SimpleNamespace
from transformers import AutoTokenizer
from gencat.data import DIMS, ITEM_IDS
from gencat.grpo_rollout import episode
from gencat.online_validation import validation_summary

gold=dict.fromkeys(DIMS,40)
answers=dict.fromkeys(ITEM_IDS,3)
bank=[dict(item_id=q,question_text=q,dimension=DIMS[i//10],reverse=False,
           valid_responses=[1,2,3,4,5]) for i,q in enumerate(ITEM_IDS)]
ds=SimpleNamespace(items_public=bank,responses_private={'train':answers,'val':answers},
                   scores_private={'train':gold,'val':gold},
                   splits={'train':['train'],'val':['val'],'test':[]},
                   train_stats={'mean':dict.fromkeys(DIMS,20),'std':dict.fromkeys(DIMS,1)},
                   manifest={'sha256':'fixture'})
tokenizer=AutoTokenizer.from_pretrained('outputs/ipip50_100k/teacher9_sft/hf_final')
async def generate(ids,params):
    tokens=tokenizer.encode('INVALID<|im_end|>',add_special_tokens=False)
    return SimpleNamespace(token_ids=tokens,log_probs=[-.1]*len(tokens))
result=asyncio.run(episode(ds,'train',tokenizer,generate,{},reward_config={'reward_version':'score_only_v3'}))
assert result['audit']['failed']
assert result['audit']['prediction_normalized']==dict.fromkeys(DIMS,.5)
audit=dict(respondent_hash='val',split='val',validation_repeat=0,validation_mode='greedy',
           validation_step=50,run_seed=11,prediction_normalized=dict.fromkeys(DIMS,.5),
           gold_raw_private=gold,questions=1,failed=False,selected_items=['Q001'],
           generation_seconds=.01,reward_components={'score_reward':1.},
           steps=[{'valid':True,'prompt_tokens':10,'generated_tokens':2}])
with tempfile.TemporaryDirectory() as tmp:
    metrics=validation_summary([audit],ds,Path(tmp),'greedy',1,50,limit=1)
    assert metrics['val/greedy/n']==1
    import json
    summary=json.loads((Path(tmp)/'aggregate.json').read_text())
    assert set(summary['RMSE_raw'])==set(DIMS)
'''
    subprocess.run([sys.executable,'-c',code],
                   env=dict(os.environ,GENCAT_DATASET='ipip50',GENCAT_DATA='data/processed/ipip50_100k'),check=True)
