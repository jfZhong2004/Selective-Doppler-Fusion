"""R1 M2 controlled conditional-gate numerical diagnostic, not VoD or a proof."""
import json, math, pathlib, sys, time
import numpy as np
from scipy.stats import ncx2
ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.fusion.selective import angular_gate_and_lower_bound
rng = np.random.default_rng(20261227)
n=5; nu=n-1; D=math.radians(10); s=math.radians(.7); tau=1.5
tA=s*s*(1+tau*tau); ell=.005; alpha=.05; delta=.10
cD=(math.sin(D)/D)**2
h=float(ncx2.ppf(1-alpha,nu,ell/(cD*tA)))
direction=np.array([-1.,1.,0.,0.,0.])/math.sqrt(2)
rows=[]; all_cases=[]; started=time.perf_counter()
def wilson(k,N):
    z=1.95996398454005; ph=k/N; den=1+z*z/N
    center=(ph+z*z/(2*N))/den; half=z*math.sqrt(ph*(1-ph)/N+z*z/(4*N*N))/den
    return [center-half, center+half]
for span in [0., 2., 5., 10.]:
    theta=np.linspace(-math.radians(span)/2,math.radians(span)/2,n)
    U=np.column_stack((np.cos(theta),np.sin(theta)))
    lam=float(np.linalg.eigvalsh(U.T@U)[0]); S=float(np.sum((theta-theta.mean())**2))
    k0=S/tA; acceptance=float(ncx2.sf(h,nu,k0))
    # Draw T from exact conditional T|T>h via inverse survival. Gate depends only on T.
    draws=ncx2.isf(rng.uniform(size=400)*acceptance,nu,k0)
    assert np.all(np.isfinite(draws)) and np.all(draws>h)
    covered=0; zero=0; residuals=[]; caps=0
    for T in draws:
        A=math.sqrt(float(T)*tA)*direction
        result=angular_gate_and_lower_bound(A,tA,D,ell,alpha,delta)
        assert result["passed"] and math.isfinite(result["L"]) and 0<=result["x"]<=n/2
        L=float(result["L"]); x=float(result["x"])
        covered+=int(L<=lam+1e-13); zero+=int(L==0); caps+=int(x<L)
        residual=None
        if L>0:
            k=L/(cD*tA)
            residual=float(ncx2.logsf(T,nu,k)-ncx2.logsf(h,nu,k)-math.log(delta))
            if math.isfinite(residual): residuals.append(residual)
        all_cases.append(dict(span_deg=span,T=float(T),L=L,x=x,lambda_true=lam,residual=residual))
    rows.append(dict(span_deg=span,lambda_true=lam,k0=k0,gate_acceptance_probability=acceptance,weak_geometry=lam<=ell,conditional_samples=400,covered=int(covered),coverage=covered/400,wilson_95=wilson(covered,400),zero_lower_bound=zero,x_capped=caps,max_abs_root_residual=max(map(abs,residuals),default=None),min_root_residual=min(residuals,default=None),max_root_residual=max(residuals,default=None)))
target=ROOT/'outputs'/'reproduction'/'round1'/'gate_conditional_diagnostic'
target.mkdir(parents=True,exist_ok=False)
out=dict(status="complete",model="controlled Gaussian-angle conditional T sampling, fixed n=5, no inference/GT or dataset",seed=20261227,parameters=dict(n=n,D_deg=10,s_deg=.7,tau=tau,t_A=tA,ell=ell,alpha=alpha,delta=delta,threshold_h=h),cases=rows,elapsed_seconds=time.perf_counter()-started,warning="Numerical diagnostic only; finite Monte Carlo is not proof, exact infimum/PIT defines theory, not one-sided floating point root.")
(target/"gate_conditional_diagnostic.json").write_text(json.dumps(out,indent=2,allow_nan=False),encoding="utf-8")
(target/"gate_conditional_cases.json").write_text(json.dumps(all_cases,allow_nan=False),encoding="utf-8")
print(json.dumps(out,indent=2))
