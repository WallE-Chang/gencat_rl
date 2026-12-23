"""Describe training score correlations and fixed-Random evaluation coverage."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from gencat.data import DIMS,GROUPS
p=argparse.ArgumentParser();p.add_argument('--dataset',required=True);a=p.parse_args()
ROOT=Path(__file__).resolve().parents[1];base=ROOT/'reports/aligned_random10_20261117'/a.dataset
train=ROOT/'outputs/aligned_random10_20261117'/a.dataset/'shared_training_records_private.jsonl'
y=np.array([[r['scores'][d] for d in DIMS] for r in map(json.loads,train.open())]);corr=np.corrcoef(y,rowvar=False)
q_to_dim={f'Q{j:03}':i for i,d in enumerate(DIMS) for j in GROUPS[d]};counts=[];per_seed=[];hashes={str(train.relative_to(ROOT)):hashlib.sha256(train.read_bytes()).hexdigest()}
for seed in [11,22,33]:
 source=ROOT/'outputs/val1000_20261116'/a.dataset/'random_ridge'/f'rows_seed{seed}_budget10_private.json'
 raw=source.read_bytes();hashes[str(source.relative_to(ROOT))]=hashlib.sha256(raw).hexdigest();rows=json.loads(raw);assert len(rows)==1000
 seed_counts=[]
 for r in rows:
  history=r['trajectory'][-1]['model_observation']['history'];assert len(history)==10
  c=np.zeros(len(DIMS),int)
  for h in history:c[q_to_dim[h['item_id']]]+=1
  seed_counts.append(c)
 c=np.array(seed_counts);counts.append(c);per_seed.append(dict(seed=seed,n=1000,any_dimension_unobserved_fraction=float((c==0).any(1).mean())))
c=np.concatenate(counts);r=json.loads((base/'summary.json').read_text());metrics={x['condition']:x for x in r['results']}
result=dict(dataset=a.dataset,training_n=len(y),dimensions=list(DIMS),pearson_correlation=corr.tolist(),mean_absolute_between_dimension_correlation=float(abs(corr[np.triu_indices(len(DIMS),1)]).mean()),mean_items_per_dimension=c.mean(0).tolist(),any_dimension_unobserved_fraction=float((c==0).any(1).mean()),dimension_unobserved_fraction=float((c==0).mean()),coverage_by_seed=per_seed,scorer_reduction_vs_ridge_percent={k:float((1-metrics['random9_random_scoring'][k]/metrics['random_ridge'][k])*100) for k in ['MSE','macro_RMSE','MAE']},sources_sha256=hashes,interpretation='Descriptive evidence about task structure; does not identify the cause of the relative LLM versus Ridge performance.')
(base/'scale_structure.json').write_text(json.dumps(result,indent=2)+'\n');print(a.dataset,result['mean_absolute_between_dimension_correlation'],result['any_dimension_unobserved_fraction'])
