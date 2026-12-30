import os,sys,json,math,time,hashlib,platform,importlib.util,itertools
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
import scipy
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from src.fusion.selective import solve_socp_eq17
OUT=ROOT/'outputs'/'reproduction'/'round2'/'joint_solver_check'
OUT.mkdir(parents=True,exist_ok=False)

def parameters(n,deg,frac,R):
 D=math.radians(deg); C=math.cos(D/2)**2; S=n*math.sin(D/2)**2
 return dict(n=n,D=D,x=frac*min(S,n/2),P=np.diag([.2,1.5]),m=np.array([8.,3.]),r=.1,t_B=math.radians(.7)**2*(1+1/1.5**2),R_budget=R)

def independent(a,v):
 n=a['n']; p0,p=np.linalg.eigvalsh(a['P']); TP=np.sum(a['P']**2); C=math.cos(a['D']/2)**2; S=n*math.sin(a['D']/2)**2; ss=math.sqrt(n)*math.sin(a['D']/2)**2
 K=np.array([[p+a['r']/n,p*ss],[p*ss,p*S+a['r']]])
 scale=np.array([2/K[0,0],2/K[1,1],2/K[0,0],2/K[1,1]])
 gm,gd,wm,wd=v*scale; t=a['t_B']; sh=math.sinh(t); ze=math.expm1(t); ps=.25*math.expm1(4*t)-math.sinh(2*t)+sh; va=ze*sh+sh**2
 A2=gm**2/n+S*gd**2;j=gm/n**2+(1-1/n)*gd;l=gd-gm/n
 beta=(p*A2+a['r']*(gm**2/n**2+(n-1)*gd**2))*sh+np.dot(a['m'],a['m'])*((math.sqrt(max(0,n*ps))*j+math.sqrt(sh*A2))**2+(1-1/n)*va*l*l)
 d=a['R_budget']*math.sqrt(gm**2/n*(1+ze/n)+gd**2*(S+(n-1)*ze)); B=(math.sqrt(max(0,beta))+d)**2+2*d/math.sqrt(p0)
 H=wm*wd/(S*wd+C*wm) if wm>0 and wd>0 else 0.
 M=np.diag([2*gm-wm,2*gd-wd])-np.diag([gm,gd])@K@np.diag([gm,gd])
 cons=np.r_[np.linalg.eigvalsh(M),wd-wm/n,p0*p0*C*wm-TP*B]
 return max(C,.5)*a['x']*H-B,cons,scale

def main():
 start=time.time(); rows=[]; attempts=[]
 design=list(itertools.product([2,5,20],[3,15,60],[.01,.5],[0.,.001,.05]))
 (OUT/'solver_design.json').write_text(json.dumps(dict(design=design,starts=['runtime','zero','tiny_equal','small_equal'],solver='scipy.optimize SLSQP',ftol=1e-12,maxiter=500,not_global_certificate=True),indent=2))
 for i,(n,deg,frac,R) in enumerate(design):
  a=parameters(n,deg,frac,R); tic=time.perf_counter(); rt=solve_socp_eq17(**a); rtms=1000*(time.perf_counter()-tic)
  _,_,scale=independent(a,np.zeros(4)); uv=np.array([rt[k] for k in ['g_m','g_d','w_m','w_d']])/scale
  rf,rc,_=independent(a,uv); best=rf; bestv=uv; ok=0
  for name,u0 in [('runtime',uv),('zero',np.zeros(4)),('tiny_equal',np.array([1e-5,1e-5,1e-5,1e-5])),('small_equal',np.array([.01,.01,.01,.01]))]:
   tic=time.perf_counter(); res=minimize(lambda v:-independent(a,v)[0],u0,method='SLSQP',bounds=[(0,1)]*4,constraints={'type':'ineq','fun':lambda v:independent(a,v)[1]},options={'ftol':1e-12,'maxiter':500}); ms=1000*(time.perf_counter()-tic)
   f,c,_=independent(a,res.x); feasible=bool(np.min(c)>=-1e-9); ok+=feasible
   attempts.append(dict(case=i,start=name,success=bool(res.success),message=str(res.message),iterations=int(res.nit),objective=f,min_constraint=float(np.min(c)),constraints=c.tolist(),v=res.x.tolist(),feasible_tol_1e9=feasible,ms=ms))
   if feasible and f>best: best=f;bestv=res.x
  row=dict(case=i,n=n,D_deg=deg,x_fraction=frac,R=R,runtime=rt,runtime_objective_recomputed=rf,runtime_constraints=rc.tolist(),runtime_ms=rtms,best_joint_numerical_objective=best,objective_improvement=best-rf,best_v=bestv.tolist(),feasible_attempts=ok)
  rows.append(row); print(i,n,deg,frac,R,'gain',best-rf,flush=True)
  (OUT/'solver_results.json').write_text(json.dumps(rows,indent=2)); (OUT/'solver_attempts.json').write_text(json.dumps(attempts,indent=2))
 meta=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,elapsed_s=time.time()-start,conic_solver_availability={x:bool(importlib.util.find_spec(x)) for x in ['cvxpy','clarabel','scs','cvxopt','ecos']},source_sha256=hashlib.sha256((ROOT/'src/fusion/selective.py').read_bytes()).hexdigest(),n_cases=len(rows),n_attempts=len(attempts),failures=sum(not x['success'] for x in attempts),infeasible_attempts=sum(not x['feasible_tol_1e9'] for x in attempts),max_objective_improvement=max(x['objective_improvement'] for x in rows))
 (OUT/'solver_summary.json').write_text(json.dumps(meta,indent=2)); print(json.dumps(meta,indent=2))
if __name__=='__main__':main()
