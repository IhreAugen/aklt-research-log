"""Frozen matched-budget candidate selection; exact final verification separate."""
import sys,json,time,itertools
from pathlib import Path
from fractions import Fraction as F
import numpy as np
from scipy.linalg import eigh
from scipy.optimize import linprog
from scipy.sparse import csr_matrix
base=Path(__file__).resolve().parent; src=base.parent/'2026-12-26-sparse31'/'root_verify'
sys.path.insert(0,str(src/'replay'))
import anchor_compare as a
cert=json.loads((src/'omit13_16_17_28/certificate.json').read_text())
C=np.array([float(F(v)) for v in cert['coefficients'][1:]]+[float(1+F(cert['coefficients'][0]))])
oldzero=np.flatnonzero(C==0).tolist();active=np.flatnonzero(C[:34]!=0).tolist()
assert oldzero==[13,16,17,28] and len(active)==30
D=np.array(a.Ds+[a.Z]); Ds=[M/s for M,s in zip(a.Ms,a.denoms)]+[csr_matrix(a.Z)]
Q=a.A+np.tensordot(C,D,axes=(0,0))
t0=time.monotonic()
active_low=[]; lowv=[]; highmin=[]
for b in a.blocks:
    DD=np.array(list(b['D'])+[b['Z']])
    M=b['A']+np.tensordot(C,DD,axes=(0,0)); ev,U=eigh(M)
    k=int(np.sum(ev<1e-7))
    if len(ev)>k:highmin.append(float(ev[k]))
    if k:
        assert k==1
        v=U[:,0]; r=np.array([U[:,1:].T@(d@v) for d in DD]).T
        lowv.append(b['u']@v)
        active_low.append(dict(label=[b['spin'],b['refl']],low=float(ev[0]),diag=np.array([v@d@v for d in DD]),response=r/np.sqrt(ev[1:,None]),high_min=float(ev[1])))
assert len(active_low)==4
G=np.vstack([v['diag'] for v in active_low]); R=[b['response'] for b in active_low]
rows=[]
for pair in itertools.combinations(active,2):
    free=[j for j in range(35) if j not in oldzero and j not in pair]
    dx=np.zeros(35);dx[list(pair)]=-C[list(pair)]
    target=-G@dx
    dx[free]=np.linalg.lstsq(G[:,free],target,rcond=None)[0]
    residual=float(np.max(np.abs(G@dx))); assert residual<1e-10
    pen=[float((m@dx)@(m@dx)) for m in R]
    rows.append(dict(pair=list(pair),magnitude=float(sum(abs(C[list(pair)]))),diagonal_displacement=float(np.linalg.norm(dx[free])),low_residual=residual,penalty=max(pen),penalties=pen,raw_min=float(min(v['low']-G[i,list(pair)]@C[list(pair)] for i,v in enumerate(active_low))),predicted_dx=dx.tolist()))
keys={'magnitude':lambda r:(r['magnitude'],r['pair']),'diagonal':lambda r:(r['diagonal_displacement'],r['pair']),'coupling':lambda r:(r['penalty'],r['diagonal_displacement'],r['pair'])}
rank={k:[r['pair'] for r in sorted(rows,key=ks)[:6]] for k,ks in keys.items()}
setup=dict(base=cert['coefficients'],delta=cert['delta'],oldzero=oldzero,rows=rows,ranking=rank,low=[dict(label=b['label'],eigenvalue=b['low'],high_min=b['high_min']) for b in active_low],min_reference_high=min(highmin),ranking_seconds=time.monotonic()-t0,methods=list(keys),budget=dict(groups_per_arm=6,max_refit_rounds=36,cut_margin=7.5e-10,threshold=2e-10))
(base/'rank_frozen.json').write_text(json.dumps(setup,indent=2)+'\n')
print('FROZEN rankings',rank,'low',setup['low'],'high_min',min(highmin),'setup',setup['ranking_seconds'],flush=True)
# identical refits per selected pair, reusing deterministic overlap
Vref=np.array([r[3] for r in a.spec(C[:34],C[34],9)])
def refit(pair):
    omit=sorted(oldzero+list(pair));free=[i for i in range(35) if i not in omit]
    K=C.copy();K[omit]=0
    Qdrop=a.A+np.tensordot(K,D,axes=(0,0))
    V=np.vstack((Vref,np.array([r[3] for r in a.spec(K[:34],K[34],9)])))
    def cuts(V):
        G=np.array([np.sum(V*(Ds[i]@V.T).T,axis=1) for i in free]).T
        A=np.sum(V*(V@Qdrop),axis=1)
        return A,G
    A,G=cuts(V);margin=7.5e-10;hist=[];best=-float('inf');bestc=None;start=time.monotonic()
    for it in range(36):
        n=len(free);scale=1e6
        M=np.vstack((np.column_stack((-G,np.zeros(len(G)))),np.column_stack((np.eye(n),-np.ones(n))),np.column_stack((-np.eye(n),-np.ones(n)))))
        b=np.r_[(A-margin)*scale,np.zeros(2*n)]
        fit=linprog(np.r_[np.zeros(n),1.],A_ub=M,b_ub=b,bounds=[(None,None)]*n+[(0,None)],method='highs',options={'primal_feasibility_tolerance':1e-10,'dual_feasibility_tolerance':1e-10})
        if not fit.success:break
        c=K.copy();c[free]+=fit.x[:n]/scale
        rcoeff=[F(round(float(v)*10**12),10**12) for v in c];c=np.array(list(map(float,rcoeff)))
        vals=a.spec(c[:34],c[34],5);lo=vals[0][0]
        if lo>best:best=lo;bestc=rcoeff
        hist.append(dict(it=it+1,cuts=len(G),displacement=float(max(abs(c[free]-K[free]))),min_eig=lo,spin=vals[0][1],reflection=vals[0][2]))
        if lo>2e-10:break
        va,vg=cuts(np.array([r[3] for r in vals]));A=np.r_[A,va];G=np.vstack((G,vg))
    doc=dict(pair=pair,omit=omit,history=hist,best_eigenvalue=best,coefficients_absolute=list(map(str,bestc)) if bestc is not None else [],stop='numeric positive' if best>2e-10 else 'bounded inconclusive',elapsed=time.monotonic()-start,full_oracle_calls=len(hist)+1)
    (base/('pair_'+'_'.join(map(str,pair))+'.json')).write_text(json.dumps(doc,indent=2)+'\n')
    return doc
done={}; comparisons={}
for method,groups in rank.items():
    comp=[]
    for pair in groups:
        key=tuple(pair)
        if key not in done:done[key]=refit(pair)
        d=done[key];comp.append(dict(pair=pair,lo=d['best_eigenvalue'],rounds=len(d['history']),oracle=d['full_oracle_calls'],status=d['stop'],elapsed=d['elapsed']))
        print(method,comp[-1],flush=True)
    comparisons[method]=comp
    (base/'comparisons.json').write_text(json.dumps(dict(rank=rank,comparisons=comparisons,unique=len(done)),indent=2)+'\n')
print('DONE',len(done),flush=True)
