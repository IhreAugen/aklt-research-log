"""Held-out pilot matched shortlist and exact verification candidates."""
import json,itertools,time
from fractions import Fraction as F
from pathlib import Path
import numpy as np
from scipy.linalg import eigh
from scipy.optimize import minimize
import pilot as p
base=Path(__file__).resolve().parent
doc=json.loads((base/'baseline.json').read_text());C=np.array([float(F(x)) for x in doc['coefficients']])
assert len(C)==12 and np.all(C!=0)
def low_model(c,labels=None):
    cand=[]
    for b in p.blocks:
        ev,U=eigh(b['A']+np.tensordot(c,b['Ds'],axes=1))
        # physical modes only: remove known kernel by exact support and projections.
        pg=p.PG[np.ix_(b['ii'],b['ii'])]
        phys=[i for i,v in enumerate(U.T) if np.linalg.norm(pg@v)<1e-7]
        if not phys:continue
        j=phys[0];v=U[:,j]
        inds=[i for i in phys if i!=j];high=ev[inds]
        d=np.array([v@x@v for x in b['Ds']]);R=np.array([U[:,inds].T@(x@v) for x in b['Ds']]).T
        cand.append(dict(label=b['label'],lo=float(ev[j]),diag=d,R=R,high=high))
    if labels is None:sel=sorted(cand,key=lambda x:x['lo'])[:4]
    else:sel=[next(q for q in cand if q['label']==l) for l in labels]
    other=[v['lo'] for v in cand if v['label'] not in [q['label'] for q in sel]]
    return sel,other
low,_=low_model(C);labels=[r['label'] for r in low]
assert len(low)==4
G=np.array([v['diag'] for v in low]);R=[v['R']/np.sqrt(v['high'][:,None]) for v in low]
rows=[]
for pair in itertools.combinations(range(12),2):
    keep=[i for i in range(12) if i not in pair];dx=np.zeros(12);dx[list(pair)]=-C[list(pair)]
    dx[keep]=np.linalg.lstsq(G[:,keep],-G@dx,rcond=None)[0]
    pen=max(float(np.linalg.norm(r@dx)**2) for r in R)
    rows.append(dict(pair=list(pair),magnitude=float(sum(abs(C[list(pair)]))),diagonal=float(np.linalg.norm(dx[keep])),diag_residual=float(np.max(np.abs(G@dx))),coupling=pen))
ordering={k:[v['pair'] for v in sorted(rows,key=lambda x:(x[k],x['pair']))[:6]] for k in ['magnitude','diagonal','coupling']}
(base/'rank_frozen.json').write_text(json.dumps(dict(labels=labels,rank=ordering,rows=rows),indent=2)+'\n')
print('FROZEN',ordering,labels,flush=True)
def repair(c,keep):
    low,other=low_model(c,labels)
    if any(len(v['high']) and min(v['high'])<=0 for v in low) or min(other)<=0:return dict(status='inapplicable high negative')
    G=np.array([v['diag'][keep] for v in low]);ev=np.array([v['lo'] for v in low])
    R=[v['R'][:,keep]/np.sqrt(v['high'][:,None]) for v in low];K=np.array([r.T@r for r in R])
    step=.02;scale=1e4;N=len(keep)
    def fun(z):
        d=z[:-1]*step;return scale*(ev+G@d-np.einsum('i,kij,j->k',d,K,d))-z[-1]
    def jac(z):
        d=z[:-1]*step;return np.column_stack((scale*step*(G-2*np.einsum('kij,j->ki',K,d)),-np.ones(len(K))))
    bounds=[(max(-1,(-1-c[i])/step),min(1,(1-c[i])/step)) for i in keep]+[(None,None)]
    opt=minimize(lambda z:-z[-1],np.r_[np.zeros(N),scale*min(ev)],jac=lambda z:np.r_[np.zeros(N),-1.],constraints=[dict(type='ineq',fun=fun,jac=jac)],method='SLSQP',bounds=bounds,options={'maxiter':200,'ftol':1e-10})
    v=c.copy();v[keep]+=opt.x[:-1]*step;v=np.round(v,10);lo=p.spec(v,1)[0][0]
    return dict(status='numeric positive' if lo>1e-7 else 'bounded not positive',actual=lo,predicted=float(opt.x[-1]/scale),coefficients=[str(F(round(float(x)*10**10),10**10)) for x in v])
done={}
for groups in ordering.values():
 for pair in groups:
    key=tuple(pair)
    if key in done:continue
    keep=[j for j in range(12) if j not in pair]
    f=p.fit(keep,maxiter=25,start=C);f.update(pair=pair,words=p.words,delta=str(p.delta))
    direct=f['best_eigenvalue']>1e-7
    if direct:f['repair']=dict(status='already positive')
    else:f['repair']=repair(np.array([float(F(x)) for x in f['coefficients']]),keep)
    print(pair,len(f['history']),f['best_eigenvalue'],f['repair']['status'],f['repair'].get('actual'),flush=True)
    if direct or f['repair']['status']=='numeric positive':
        c=f['coefficients'] if direct else f['repair']['coefficients']
        (base/('candidate_'+'_'.join(map(str,pair))+'.json')).write_text(json.dumps(dict(words=p.words,coefficients=c,delta=str(p.delta)),indent=2)+'\n')
    done[key]=f
(base/'comparison.json').write_text(json.dumps(dict(rank=ordering,results=list(done.values())),indent=2)+'\n')
for k,pairs in ordering.items():
    rr=[done[tuple(x)] for x in pairs]
    print(k,'direct',sum(r['best_eigenvalue']>1e-7 for r in rr),'repair',sum(r['repair']['status']=='numeric positive' for r in rr),'LP rounds',sum(len(r['history']) for r in rr),flush=True)
