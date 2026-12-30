"""Read-only archived-prediction audit. All writes confined to this directory.
Run from repository root with VOD_DATA_ROOT set and python -B.
No inference, parameter fitting, synthetic data, or random seed selection.
"""
import os
for name in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[name] = '1'
import sys, json, csv, hashlib, itertools, subprocess, time, platform
from pathlib import Path
from collections import Counter
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

REPO = Path(__file__).resolve().parents[2]
HERE = REPO/'outputs'/'reproduction'/'round1'/'analysis'
sys.path.insert(0, str(REPO))
from src.datasets import vod

BASE = Path(os.environ.get('FUSION_REANALYSIS_ROOT',str(REPO/'outputs/delivery/vod'))).resolve()

SCENES = (0,8,12,18)
CONDS = ('clean','outlier01','outlier05')
MODES = ('A_open','B_cl','C1_cl','C2_cl','T1_frozen','T2_semi','T3b_rad','T3b_full')
HASHES = {}
def record(p):
    p = Path(p).resolve()
    HASHES[str(p)] = hashlib.sha256(p.read_bytes()).hexdigest()
    return p
def read(p): return json.loads(record(p).read_text(encoding='utf-8-sig'))
def write(name, data):
    (HERE/name).write_text(json.dumps(data,indent=2,allow_nan=False),encoding='utf-8')
def csvwrite(name, rows):
    with (HERE/name).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
def git(*args): return subprocess.check_output(['git',*args],cwd=REPO,text=True).strip()
def metric(rows):
    a=np.array([[r[k] for k in ('sq','radial_sq','tangent_sq','nll','area','nees','covered','logdet')] for r in rows])
    if len(a)==0: return {'n':0}
    m=a.mean(0)
    return dict(n=len(a),rmse=float(np.sqrt(m[0])),radial_rmse=float(np.sqrt(m[1])),tangent_rmse=float(np.sqrt(m[2])),nll=m[3],area=m[4],nees=m[5],coverage=m[6],mean_logdet=m[7])

def main():
    start=time.perf_counter()
    HERE.mkdir(parents=True,exist_ok=False)
    paths=[p for directory in ('src','configs','scripts','tests','results') for p in (REPO/directory).rglob('*') if p.is_file() and '__pycache__' not in p.parts]
    before={str(p.relative_to(REPO)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    for p in ['src/score.py','src/infer.py','src/datasets/vod.py','src/fusion/update.py','src/fusion/selective.py','configs/vod.yaml','results/vod_summary.csv']:
        record(REPO/p)
    for p in (vod.ROOT/'evaluation/evaluation_HOTA/trackeval').rglob('*.py'): record(p)
    root=vod.get_vod_root()
    public=root/'view_of_delft_PUBLIC'
    val=record(public/'lidar/ImageSets/val.txt').read_text().split()
    train=record(public/'lidar/ImageSets/train.txt').read_text().split()
    assert len(val)==len(set(val))==1296 and not set(val)&set(train)
    threshold=vod.make_mctrack_kitti_cfg()['THRESHOLD']['INPUT_SCORE']['ONLINE'][0]
    record(vod.MCTRACK_ROOT/'config/kitti.yaml')
    truth={}; geometry={}; scene_frames={}; all_frames=[]
    for scene in SCENES:
        sm=read(vod.ROOT/'VOD_dataset'/f'vod_dataset_info_val_{scene:02d}_smurf.json')
        fids=sm['ordered_frame_info']; scene_frames[scene]=fids; all_frames+=fids
        hist=[]; origins=[]
        for fid in fids:
            record(public/'lidar/training/pose'/f'{fid}.json')
            T=vod.load_pose_odom_to_cam(root,fid)
            C=vod.load_calib_tr_velo_to_cam(record(public/'radar/training/calib'/f'{fid}.txt'))
            lines=record(root/'label_2_with_track_ids/label_2'/f'{fid}.txt').read_text().splitlines()
            hist.append({int(r[1]):(T@np.array([float(r[11]),float(r[12])-float(r[8])/2,float(r[13]),1]))[:2] for r in map(str.split,lines) if r and r[0]=='Car'})
            origins.append((T@C)[:2,3])
            record(public/'radar/training/velodyne'/f'{fid}.bin')
            radar=vod.load_radar_single_scan(root,fid)
            boxes=[b for b in vod.smurf_boxes(sm,fid,T,C) if b.score>threshold]
            for j,b in enumerate(boxes):
                a=vod.associate_radar_points_and_box_arc(b,radar,C,T,0.20)
                geometry[(fid,j)]={'n_radar':len(a['phi_odom']),'d_box_deg':float(np.degrees(a['D_box'])),'raw_spread_deg':float(np.degrees(a['raw_spread_rad']))}
        for i,fid in enumerate(fids):
            vs={}
            for tid,p in hist[i].items():
                a=hist[i-1].get(tid) if i else None
                b=hist[i+1].get(tid) if i+1<len(hist) else None
                if a is not None and b is not None: vs[tid]=(b-a)/.2
                elif a is not None: vs[tid]=(p-a)/.1
                elif b is not None: vs[tid]=(b-p)/.1
            truth[fid]=(hist[i],vs,origins[i])
        print('geometry and scoring truth',scene,len(fids),flush=True)
    assert all_frames==val
    samples={}; rows_all=[]; counts=[]; verification=[]; full_records=[]
    old=list(csv.DictReader((REPO/'results/vod_summary.csv').open()))
    for condition in CONDS:
        manifest=read(BASE/condition/'manifest.json')
        assert manifest['config_sha256']==HASHES[str((REPO/'configs/vod.yaml').resolve())]
        paired=read(BASE/condition/'smurf/paired.json')
        read(BASE/condition/'smurf/tracking.json')
        samples[condition]={}
        for mode in MODES:
            data={}; statuses=Counter(); timing=[]; nframes=0; pred_errors=[]
            for scene in SCENES:
                records=read(BASE/condition/'smurf'/mode/f'{scene:04d}.json')
                assert list(records)==scene_frames[scene]
                nframes+=len(records)
                for fid,rows in records.items():
                    gt,vs,origin=truth[fid]
                    for r in rows:
                        statuses[r['status']]+=1
                        if r['ms']: timing.append(r['ms'])
                        if mode=='T3b_full': full_records.append(dict(condition=condition,scene=scene,fid=fid,det=r['det'],status=r['status'],ms=r['ms'],**geometry[(fid,r['det'])]))
                    if not rows or not gt: continue
                    dist=cdist([r['x'][:2] for r in rows],list(gt.values()))
                    ai,bi=linear_sum_assignment(np.where(dist<=2,dist,1e6))
                    for a,b in zip(ai,bi):
                        if dist[a,b]>2:continue
                        r=rows[a]; tid=list(gt)[b]
                        if r['pred'] is not None:pred_errors.append(float(np.linalg.norm(np.array(r['pred'])-gt[tid])))
                        if tid not in vs or r['status']=='birth': continue
                        e=np.array(r['x'][2:])-vs[tid]; P=np.array(r['P']); np.linalg.cholesky(P)
                        q=float(e@np.linalg.solve(P,e)); ld=float(np.linalg.slogdet(P)[1])
                        u=gt[tid]-origin;u=u/np.linalg.norm(u)
                        key=(scene,fid,tid); assert key not in data
                        row=dict(condition=condition,mode=mode,scene=scene,fid=fid,gt_id=tid,tracker_id=r['id'],det=r['det'],status=r['status'],ex=e[0],ey=e[1],p00=P[0,0],p01=P[0,1],p11=P[1,1],sq=float(e@e),radial_sq=float(e@u)**2,tangent_sq=float(e@[-u[1],u[0]])**2,nees=q,logdet=ld,nll=float(np.log(2*np.pi)+(q+ld)/2),area=float(5.99146*np.pi*np.exp(ld/2)),covered=int(q<=5.99146),ms=r['ms'],**geometry[(fid,r['det'])])
                        data[key]=row; rows_all.append(row)
            samples[condition][mode]=data
            agg=metric(list(data.values())); orig=read(BASE/condition/'smurf'/mode/'metrics.json')
            expected=next(r for r in old if r['condition']==condition and r['mode']==mode)
            errors=np.sqrt([r['sq'] for r in data.values()])
            checks={'n':agg['n']-orig['n'],'rmse':agg['rmse']-orig['rmse'][0],'radial_rmse':agg['radial_rmse']-orig['rmse'][1],'tangent_rmse':agg['tangent_rmse']-orig['rmse'][2],'nees':agg['nees']-orig['nees'],'coverage':agg['coverage']-orig['coverage95'],'mean_ms':float(np.mean(timing))-orig['mean_ms'],'p95':float(np.percentile(errors,95))-orig['p95'],'maximum':float(max(errors))-orig['maximum'],'pred_xy':float(np.mean(pred_errors))-orig['pred_xy'],'summary_rmse':agg['rmse']-float(expected['rmse'])}
            assert statuses==orig['counts'] and nframes==1296
            assert max(abs(v) for k,v in checks.items() if k!='summary_rmse')<1e-8,(condition,mode,checks)
            verification.append(dict(condition=condition,mode=mode,max_abs_error=max(map(abs,checks.values())),checks=checks))
            counts.append(dict(condition=condition,mode=mode,frames=nframes,rows=sum(statuses.values()),statuses=dict(statuses),timed_nonbirth=len(timing),mean_ms=float(np.mean(timing)),median_ms=float(np.median(timing)),p95_ms=float(np.percentile(timing,95)),max_ms=max(timing)))
        common=set.intersection(*(set(d) for d in samples[condition].values()))
        for mode in MODES:
            m=metric([samples[condition][mode][k] for k in sorted(common)])
            for name in ('n','rmse','coverage','area','nll'):
                assert abs(m[name]-paired['all'][mode][name])<1e-9,(condition,mode,name)
        print('verified all eight archived results',condition,'common',len(common),flush=True)
    csvwrite('target_frame_metrics.csv',rows_all)
    csvwrite('full_branch_geometry.csv',full_records)
    write('archive_verification.json',verification); write('branch_and_timing.json',counts)
    summaries=[]; comparisons=[]; draws_out=[]; losses=[]
    metrics=('rmse','radial_rmse','tangent_rmse','nll','area','coverage')
    for condition in CONDS:
        ds=samples[condition]; common=sorted(set.intersection(*(set(d) for d in ds.values())))
        for mode in MODES: losses.append(dict(condition=condition,mode=mode,valid=len(ds[mode]),all_eight_common=len(common),excluded=len(ds[mode])-len(common)))
        subsets={'all':common,'full_dual':[k for k in common if ds['T3b_full'][k]['status']=='socp_2ch'],'full_not_dual':[k for k in common if ds['T3b_full'][k]['status']!='socp_2ch']}
        # Fixed physical bins; no selection of thresholds using outcome quality.
        for lo,hi in ((0,5),(5,10),(10,180)):
            subsets[f'box_angle_{lo}_{hi}_deg']=[k for k in common if lo<=ds['T3b_full'][k]['d_box_deg']<hi]
        for label,keys in subsets.items():
            for scene in (*SCENES,'pooled'):
                kk=keys if scene=='pooled' else [k for k in keys if k[0]==scene]
                for mode in MODES:summaries.append(dict(condition=condition,subset=label,scene=scene,mode=mode,**metric([ds[mode][k] for k in kk])))
            if label not in ('all','full_dual','full_not_dual'):continue
            # Enumerate all 4^4 equally likely ordered resamples of four whole sequences.
            # Empty contributing resamples are explicitly counted and excluded as undefined.
            for other in MODES[:-1]:
                point={m:metric([ds['T3b_full'][k] for k in keys])[m]-metric([ds[other][k] for k in keys])[m] for m in metrics}
                distrib={m:[] for m in metrics}; undefined=0
                for ix,draw in enumerate(itertools.product(SCENES,repeat=4)):
                    kk=[k for s in draw for k in keys if k[0]==s]
                    if not kk: undefined+=1;continue
                    f=metric([ds['T3b_full'][k] for k in kk]);o=metric([ds[other][k] for k in kk])
                    delta={m:f[m]-o[m] for m in metrics}
                    for m in metrics:distrib[m].append(delta[m])
                    draws_out.append(dict(condition=condition,subset=label,comparison='T3b_full-minus-'+other,draw_index=ix,draw=';'.join(map(str,draw)),n=len(kk),**delta))
                for m in metrics:
                    a=np.array(distrib[m]);lo,hi=np.quantile(a,[.025,.975])
                    comparisons.append(dict(condition=condition,subset=label,comparison='T3b_full-minus-'+other,metric=m,point=point[m],percentile_025=lo,percentile_975=hi,valid_draws=len(a),undefined_draws=undefined,nonempty_sequences=sum(any(k[0]==s for k in keys) for s in SCENES)))
    # Some sequence summaries are empty: uniform CSV schema.
    fields=set().union(*(r.keys() for r in summaries))
    summaries=[{k:r.get(k,'') for k in sorted(fields)} for r in summaries]
    csvwrite('sequence_subset_metrics.csv',summaries)
    csvwrite('cluster_paired_intervals.csv',comparisons)
    csvwrite('cluster_bootstrap_all_draws.csv',draws_out)
    csvwrite('common_sample_attrition.csv',losses)
    after={p:hashlib.sha256((REPO/p).read_bytes()).hexdigest() for p in before}
    assert before==after
    assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in HASHES.items())
    write('input_hashes.json',HASHES)
    write('run_metadata.json',dict(command='python -B experiments/round1/analyze_r1.py',python=sys.executable,python_version=platform.python_version(),numpy=np.__version__,external_data_root=str(root),seed='No stochastic sampling: exhaustive 4^4 cluster bootstrap',original_seed=20261225,threads=1,elapsed_seconds=time.perf_counter()-start,train_frames=len(train),val_frames=len(val),train_val_overlap=0,frame_counts={s:len(v) for s,v in scene_frames.items()},tracked_file_count=len(before),tracked_files_unchanged=True,all_read_inputs_unchanged=True,input_file_count=len(HASHES),raw_derived_rows=len(rows_all)))
    print('SUCCESS',time.perf_counter()-start,'seconds',flush=True)

if __name__=='__main__': main()
