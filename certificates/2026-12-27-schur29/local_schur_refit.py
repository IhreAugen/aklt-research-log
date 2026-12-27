"""Second-stage trust-region Schur QCQP. Not part of matched ranking budget.
The frozen-high local quadratic is a candidate generator, not a positivity proof.
Full block spectrum after every proposal, exact dyadic factor required on success.
"""
import sys,json,time
from pathlib import Path
from fractions import Fraction as F
import numpy as np
from scipy.linalg import eigh
from scipy.optimize import minimize
base=Path(__file__).resolve().parent;src=base.parent/'2026-12-26-sparse31'/'root_verify'
sys.path.insert(0,str(src/'replay'))
import anchor_compare as a
pair=json.loads((base/'pair_25_31.json').read_text())
c=np.array([float(F(x)) for x in pair['coefficients_absolute']]);omit=pair['omit'];free=[i for i in range(35) if i not in omit]
assert omit==[13,16,17,25,28,31] and len(free)==29
def model(c):
    low=[];mindest=[]
    for b in a.blocks:
        ds=np.array(list(b['D'])+[b['Z']])
        Q=b['A']+np.tensordot(c,ds,axes=(0,0))
        ev,U=eigh(Q)
        if ev[0]<1e-7:
            assert len(ev)==1 or ev[1]>1e-7,(b['spin'],b['refl'],ev[:3])
            d=np.array([U[:,0]@ds[j]@U[:,0] for j in free])
            R=np.array([U[:,1:].T@(ds[j]@U[:,0]) for j in free]).T/np.sqrt(ev[1:,None])
            low.append((float(ev[0]),d,R.T@R,[b['spin'],b['refl']]))
            if len(ev)>1:mindest.append(float(ev[1]))
        else:mindest.append(float(ev[0]))
    assert len(low)==4 and min(mindest)>0
    return low,min(mindest)
history=[];best=float(a.spec(c[:34],c[34],1)[0][0]);bestc=c.copy(); step=2e-5;start=time.monotonic()
for it in range(12):
    low,hmin=model(c)
    # Scaling keeps margin and optimization constraints numerically comparable.
    scale=1e9;N=len(free);evals=np.array([x[0] for x in low]);G=np.array([x[1] for x in low]);K=np.array([x[2] for x in low])
    def constraint(z):
        s=z[:-1]*step;return scale*(evals+G@s-np.einsum('i,kij,j->k',s,K,s))-z[-1]
    def jac(z):
        s=z[:-1]*step
        return np.column_stack((scale*step*(G-2*np.einsum('kij,j->ki',K,s)),-np.ones(len(K))))
    z0=np.r_[np.zeros(N),scale*min(evals)]
    res=minimize(lambda z:-z[-1],z0,jac=lambda z:np.r_[np.zeros(N),-1.],constraints=[{'type':'ineq','fun':constraint,'jac':jac}],
                 method='SLSQP',bounds=[(-1,1)]*N+[(None,None)],options={'maxiter':200,'ftol':1e-10})
    d=res.x[:-1]*step
    trial=c.copy();trial[free]+=d
    rc=[F(round(float(x)*10**12),10**12) for x in trial];trial=np.array(list(map(float,rc)))
    actual=float(a.spec(trial[:34],trial[34],1)[0][0])
    rec=dict(round=it+1,trust=step,predicted_min=float(res.x[-1]/scale),constraint_min=float(min(constraint(res.x))),slsqp_success=bool(res.success),slsqp_message=str(res.message),actual=actual,old=best,hmin=hmin)
    history.append(rec);print(rec,flush=True)
    if actual>best:
        c=trial;best=actual;bestc=trial.copy()
        if actual>1e-10:break
        step=min(4e-5,step*1.5)
    else:step*=.35
    if step<1e-9:break
out=dict(omit=omit,source='pair_25_31.json',history=history,best_eigenvalue=best,coefficients_absolute=[str(F(round(float(x)*10**12),10**12)) for x in bestc],elapsed=time.monotonic()-start)
(base/'schur_refit_29.json').write_text(json.dumps(out,indent=2)+'\n')
print('BEST',best,'elapsed',out['elapsed'],flush=True)
