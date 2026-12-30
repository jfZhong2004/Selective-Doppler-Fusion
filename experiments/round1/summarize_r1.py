"""Supplementary fairness diagnostics and reproducible R1 handoff generation."""
import csv,json,hashlib,sys,datetime,subprocess
from pathlib import Path
from collections import Counter
import numpy as np
R=Path(__file__).resolve().parents[2]
H=R/'outputs'/'reproduction'/'round1'/'analysis'
def load(name):return json.loads((H/name).read_text())
def write(name,data):(H/name).write_text(json.dumps(data,indent=2,allow_nan=False),encoding='utf-8')
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def csvread(name):return list(csv.DictReader((H/name).open(encoding='utf-8')))
def csvwrite(name,rows):
    with (H/name).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
rows=csvread('target_frame_metrics.csv')
conds=('clean','outlier01','outlier05'); modes=tuple(dict.fromkeys(r['mode'] for r in rows))
data={c:{m:{} for m in modes} for c in conds}
for r in rows:
    data[r['condition']][r['mode']][(int(r['scene']),r['fid'],r['gt_id'])]=r
def mets(ds,keys):
    return {name:float(np.mean([float(ds[k][name]) for k in keys])) for name in ('sq','nll','area','covered','nees','logdet')}
fair=[];tails=[];loo=[]
for c in conds:
    ds=data[c];common=set.intersection(*(set(d) for d in ds.values()))
    for m in modes:
        if m=='T3b_full':continue
        for sample,kk in [('all_eight_common',common),('pairwise_common',set(ds[m])&set(ds['T3b_full']))]:
            keys=sorted(kk);f=mets(ds['T3b_full'],keys);o=mets(ds[m],keys)
            fair.append(dict(condition=c,comparison='T3b_full-minus-'+m,sample=sample,n=len(keys),rmse_delta=np.sqrt(f['sq'])-np.sqrt(o['sq']),nll_delta=f['nll']-o['nll'],area_delta=f['area']-o['area'],coverage_delta=f['covered']-o['covered']))
        for omitted in (0,8,12,18):
            keys=sorted(k for k in common if k[0]!=omitted)
            f=mets(ds['T3b_full'],keys);o=mets(ds[m],keys)
            loo.append(dict(condition=c,comparison='T3b_full-minus-'+m,omitted_scene=omitted,n=len(keys),rmse_delta=np.sqrt(f['sq'])-np.sqrt(o['sq']),nll_delta=f['nll']-o['nll']))
    for m in modes:
        keys=sorted(common);a=mets(ds[m],keys)
        nll=np.array([float(ds[m][k]['nll']) for k in keys]);n_top=max(1,int(np.ceil(.01*len(keys))))
        # Attribution only: no samples removed from the primary comparison.
        tails.append(dict(condition=c,mode=m,n=len(keys),nll=a['nll'],constant=float(np.log(2*np.pi)),mean_half_logdet=a['logdet']/2,mean_half_nees=a['nees']/2,top_one_percent_count=n_top,top_one_percent_nll_sum_over_total_n=float(np.sort(nll)[-n_top:].sum()/len(keys)),median_nll=float(np.median(nll)),p95_nll=float(np.percentile(nll,95)),max_nll=float(nll.max())))
csvwrite('pairwise_common_sensitivity.csv',fair);csvwrite('leave_one_sequence_out.csv',loo);csvwrite('nll_decomposition.csv',tails)
