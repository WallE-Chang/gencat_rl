import argparse
import json
from gencat.ipip_data import prepare
p=argparse.ArgumentParser();p.add_argument('--raw',default='data/raw/IPIP-FFM-data-8Nov2018.zip');p.add_argument('--out',default='data/processed/ipip50');a=p.parse_args()
print(json.dumps(prepare(a.raw,a.out)),flush=True)
