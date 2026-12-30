import json,csv,hashlib,subprocess
from pathlib import Path
from datetime import datetime,timezone
R=Path(__file__).resolve().parents[2];O=R/'outputs'/'reproduction'/'round3'/'pairwise_aggregation'
O.mkdir(parents=True,exist_ok=False)
rows=[]
for cond in ['clean','outlier01','outlier05']:
 d=json.loads((R/f'results/{cond}_paired.json').read_text())['all'];f=d['T3b_full']
 for m,v in d.items():rows.append(dict(condition=cond,cohort='eight-method intersection',n=f['n'],comparator=m,full_rmse=f['rmse'],comparator_rmse=v['rmse'],rmse_reduction_percent=100*(v['rmse']-f['rmse'])/v['rmse'],full_nll=f['nll'],comparator_nll=v['nll'],nll_difference_full_minus_comparator=f['nll']-v['nll']))
with (O/'advantages.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
