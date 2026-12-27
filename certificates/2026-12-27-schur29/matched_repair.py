"""One-step identical repair for all frozen shortlisted LP candidates."""
import sys,json,time
from pathlib import Path
from fractions import Fraction as F
import numpy as np
from scipy.linalg import eigh
from scipy.optimize import minimize
base=Path(__file__).resolve().parent;src=base.parent/'2026-12-26-sparse31'/'root_verify'
sys.path.insert(0,str(src/'replay'));import anchor_compare as a
frozen=json.loads((base/'rank_frozen.json').read_text())['ranking']
step=2e-5
def model(c,free):
    low=[];high=[]
    for b in a.blocks:
        ds=np.array(list(b['D'])+[b['Z']])
        Q=b['A']+np.tensordot(c,ds,axes=(0,0));ev,U=eigh(Q)
        if ev[0]<1e-7:
            if len(ev)>1 and ev[1]<=1e-7:return None,'more than one low mode in sector'
            d=np.array([U[:,0]@ds[j]@U[:,0] for j in free])
            R=np.array([U[:,1:].T@(ds[j]@U[:,0]) for j in free]).T/np.sqrt(ev[1:,None])
            low.append((float(ev[0]),d,R.T@R,[b['spin'],b['refl']]))
            if len(ev)>1:high.append(float(ev[1]))
        else:high.append(float(ev[0]))
    if not low or min(high)<=0:return None,'no low mode or nonpositive high'
    return low,None
done={}
for groups in frozen.values():
 for pair in groups:
    key=tuple(pair)
    if key in done:continue
    doc=json.loads((base/('pair_'+'_'.join(map(str,pair))+'.json')).read_text())
    c=np.array([float(F(x)) for x in doc['coefficients_absolute']]);omit=doc['omit'];free=[i for i in range(35) if i not in omit]
    low,reason=model(c,free)
    if low is None:
        out=dict(pair=pair,status='inapplicable',reason=reason,old=doc['best_eigenvalue'])
    else:
        scale=1e9;N=len(free);evals=np.array([x[0] for x in low]);G=np.array([x[1] for x in low]);K=np.array([x[2] for x in low])
        def constraint(z):
            s=z[:-1]*step;return scale*(evals+G@s-np.einsum('i,kij,j->k',s,K,s))-z[-1]
        def jac(z):
            s=z[:-1]*step;return np.column_stack((scale*step*(G-2*np.einsum('kij,j->ki',K,s)),-np.ones(len(K))))
        res=minimize(lambda z:-z[-1],np.r_[np.zeros(N),scale*min(evals)],jac=lambda z:np.r_[np.zeros(N),-1.],constraints=[{'type':'ineq','fun':constraint,'jac':jac}],method='SLSQP',bounds=[(-1,1)]*N+[(None,None)],options={'maxiter':200,'ftol':1e-10})
        trial=c.copy();trial[free]+=res.x[:-1]*step
        rc=[F(round(float(x)*10**12),10**12) for x in trial];trial=np.array(list(map(float,rc)))
        actual=float(a.spec(trial[:34],trial[34],1)[0][0])
        out=dict(pair=pair,omit=omit,status='numeric candidate' if actual>1e-10 else 'not positive',old=doc['best_eigenvalue'],actual=actual,predicted_min=float(res.x[-1]/scale),slsqp_success=bool(res.success),low_modes=[v[3] for v in low],constraint_min=float(min(constraint(res.x))),coefficients_absolute=list(map(str,rc)))
    done[key]=out;print({k:v for k,v in out.items() if k!='coefficients_absolute'},flush=True)
rows=[done[tuple(pair)] for pair in dict.fromkeys(tuple(g) for groups in frozen.values() for g in groups)]
(base/'matched_repair.json').write_text(json.dumps(dict(rank=frozen,results=rows),indent=2)+'\n')
for method,pairs in frozen.items():
    x=[done[tuple(p)] for p in pairs]
    print(method,'applied',sum(y['status']!='inapplicable' for y in x),'positive',sum(y['status']=='numeric candidate' for y in x),'best',max(y.get('actual',-float('inf')) for y in x),flush=True)
