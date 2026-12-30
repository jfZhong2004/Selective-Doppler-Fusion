import json,math,pathlib
from scipy.stats import ncx2,binom
p=pathlib.Path(__file__).resolve().parents[2]/'outputs'/'reproduction'/'round1'/'gate_conditional_diagnostic'
d=json.loads((p/'gate_conditional_diagnostic.json').read_text()); pars=d['parameters']
cases=json.loads((p/'gate_conditional_cases.json').read_text())
nu=pars['n']-1; h=pars['threshold_h']; delta=pars['delta']; D=math.radians(pars['D_deg']); cD=(math.sin(D)/D)**2; tA=pars['t_A']
rs=[]
for row in d['cases']:
    k_lim=row['lambda_true']/(cD*tA)
    Tcrit=float(ncx2.isf(delta*ncx2.sf(h,nu,k_lim),nu,k_lim))
    exact=float(1-ncx2.sf(Tcrit,nu,row['k0'])/row['gate_acceptance_probability'])
    group=[q for q in cases if q['span_deg']==row['span_deg']]
    disagree=sum((q['T']<=Tcrit)!=(q['L']<=row['lambda_true']+1e-13) for q in group)
    rs.append(dict(span_deg=row['span_deg'],exact_conditional_coverage=exact,critical_T=Tcrit,empirical_coverage=row['coverage'],root_classification_disagreements=disagree,binomial_lower_tail=float(binom.cdf(row['covered'],row['conditional_samples'],exact))))
result=dict(source='gate_conditional_diagnostic and cases (same prespecified draws; no resampling)',note='Analytical comparison uses the monotone conditional survival root; finite-precision SciPy numerical value, not additional Monte Carlo/proof.',cases=rs)
(p/'gate_exact_comparison.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
print(json.dumps(result,indent=2))
