import sys,json,math,time
from pathlib import Path
import numpy as np
from scipy.stats import norm
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from src.fusion.selective import angular_gate_and_lower_bound,solve_socp_eq17,geometry_constants
OUT=ROOT/'outputs'/'reproduction'/'round3'/'positive_budget_check'
OUT.mkdir(parents=True,exist_ok=False)
N=100000;n=5;P=np.diag([.2,1.5]);r=.1;s=math.radians(.7);tau=1.5;tA=s*s*(1+tau*tau);tB=s*s*(1+1/(tau*tau));m=np.zeros(2)
design=dict(n=n,N=N,P=P.tolist(),r=r,s_deg=.7,tau=tau,m=m.tolist(),D_degrees=[15,60],clip_sigma=[4,6],seed=20261227,A='fixed to true theta, conditional controlled model, not gate-conditioned draws',noise='e Gaussian N(0,P), eps iid N(0,r), B Gaussian N(theta,tB I), mutually independent',corruption='independent Bernoulli(pi) symmetric bounded +/-1 m/s; pi in [1e-6,1e-4,.01]; budget triangle inequality',directions_degrees=[0,45,90,135])
(OUT/'positive_budget_design.json').write_text(json.dumps(design,indent=2))
rows=[];tic=time.time()
for di,deg in enumerate(design['D_degrees']):
 D=math.radians(deg);theta=np.linspace(-D/2,D/2,n);U=np.column_stack([np.cos(theta),np.sin(theta)])
 A=theta.copy();gate=angular_gate_and_lower_bound(A,tA,D,.005,.05,.10);true_lam=float(np.linalg.eigvalsh(U.T@U)[0])
 for ci,(z,pi) in enumerate([(z,pi) for z in design['clip_sigma'] for pi in [1e-6,1e-4,.01]]):
  k=z*math.sqrt(np.linalg.eigvalsh(P)[-1]+r);R=math.sqrt(n*4*(1.5+r)*norm.pdf(z)/(z**3))+math.sqrt(n*pi)
  opt=solve_socp_eq17(n,gate['x'],P,m,r,tB,D,R)
  rng=np.random.default_rng(np.random.SeedSequence([20261227,di,ci]));e=rng.multivariate_normal(m,P,N);eps=rng.normal(0,math.sqrt(r),(N,n));B=theta+rng.normal(0,math.sqrt(tB),(N,n));d0=e@U.T+eps;corrupt=(rng.random((N,n))<pi)*rng.choice([-1.,1.],size=(N,n));dh=np.clip(d0+corrupt,-k,k)
  Y=np.stack([np.cos(B),np.sin(B)],axis=2)*math.exp(tB/2)
  zm=Y.mean(axis=1)*dh.mean(axis=1)[:,None]
  zd=np.einsum('sni,sn->si',Y,dh-dh.mean(axis=1)[:,None])
  vhat=(opt['g_m']*zm+opt['g_d']*zd)@P
  err=vhat-e; empirical=err.T@err/N;prior=e.T@e/N;bound=P-opt['f']*(P@P)
  dirs=[]
  for angle in design['directions_degrees']:
   u=np.array([math.cos(math.radians(angle)),math.sin(math.radians(angle))]);v=(err@u)**2;v0=(e@u)**2;delta=v-v0
   dirs.append(dict(angle=angle,mse=float(v.mean()),mse_se=float(v.std(ddof=1)/math.sqrt(N)),paired_change=float(delta.mean()),paired_change_se=float(delta.std(ddof=1)/math.sqrt(N)),theoretical_bound=float(u@bound@u)))
  row=dict(D_deg=deg,clip_sigma=z,pi=pi,amplitude=1.,actual_corruptions=int(np.count_nonzero(corrupt)),R=R,k=k,gate=gate,true_lambda=true_lam,L_le_true_lambda=bool(gate['L']<=true_lam),optimization=opt,empirical_mse=empirical.tolist(),empirical_prior=prior.tolist(),risk_bound=bound.tolist(),bound_minus_empirical_min_eig=float(np.linalg.eigvalsh(bound-empirical)[0]),directions=dirs,empirical_clip_budget_sq=float(np.mean(np.sum((dh-d0)**2,axis=1))),valid_budget_sq=R*R)
  rows.append(row);(OUT/'positive_budget_results.json').write_text(json.dumps(rows,indent=2)); print(deg,z,'R',R,'f',opt['f'],'budget',row['empirical_clip_budget_sq'],R*R,'slack',row['bound_minus_empirical_min_eig'],flush=True)
(OUT/'positive_budget_metadata.json').write_text(json.dumps(dict(elapsed_s=time.time()-tic,N_per_case=N,cases=len(rows),total_draws=N*len(rows),positive_cases=int(sum(q['optimization']['f']>0 for q in rows)),not_a_formal_or_population_certificate=True),indent=2))


