import argparse
from gencat.data import prepare
p=argparse.ArgumentParser(); p.add_argument('--dataset',choices=['dass42'],default='dass42'); p.add_argument('--raw',required=True); p.add_argument('--out',required=True); p.add_argument('--seed',type=int,default=2026)
a=p.parse_args(); print(prepare(a.raw,a.out,a.seed))
