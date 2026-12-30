import os,sys,json,time,types,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT));os.chdir(ROOT)
if not os.environ.get('VOD_DATA_ROOT'): raise RuntimeError('Set VOD_DATA_ROOT')
os.environ['DOPPLER_CONTAMINATION']='0.05'
import yaml
from src import infer,score
OUT=ROOT/'outputs'/'reproduction'/'round2'/'run_replicates'
OUT.mkdir(parents=True,exist_ok=False)
base=yaml.safe_load((ROOT/'configs/vod.yaml').read_text())
design=dict(seeds=[20261226,20261227],contamination=.05,modes=['T3b_full','T3b_rad','C2_cl'],source='smurf',frames=1296,unchanged_parameters=base,changes='Only seed overridden via a local harness; changes both artificial split and contamination RNG, not only contamination. No tuning; all results retained. Original config hash in infer manifest is not the effective config hash; see effective_config.json.')
(OUT/'replicate_design.json').write_text(json.dumps(design,indent=2))
rows=[]
for seed in design['seeds']:
 cfg=json.loads(json.dumps(base));cfg['seed']=seed
 dest=OUT/f'vod_seed_{seed}';infer.OUT=dest;score.OUT=dest
 infer.yaml=types.SimpleNamespace(safe_load=lambda stream,cfg=cfg:cfg)
 tic=time.time();infer.run('smurf',design['modes']);duration=time.time()-tic
 (dest/'effective_config.json').write_text(json.dumps(cfg,indent=2))
 samples={m:score.score('smurf',m) for m in design['modes']}
 paired=score.paired(samples);(dest/'smurf/paired.json').write_text(json.dumps(paired,indent=2,allow_nan=False))
 rows.append(dict(seed=seed,inference_seconds=duration,paired=paired))
 (OUT/'replicate_summary.json').write_text(json.dumps(rows,indent=2,allow_nan=False)); print('REPLICATE_DONE',seed,duration,paired,flush=True)
