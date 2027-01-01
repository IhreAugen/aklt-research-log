"""Universal fixed-baseline multiplicity-rank obstruction from negative subspaces.

A rank-r cross-parity multiplicity matrix has at most r positive eigenvalues
after compression to any definite total J/reflection block. A certified
(r+1)-dimensional negative subspace of the shifted baseline therefore
prevents *every* such update, even with unbounded coefficients.
"""
from scipy.linalg import eigh
from fractions import Fraction as F
import numpy as np, json, math, sympy as sy

def verify_rank_ceilings(rdir,M0,den0,T,lowkeys,generate):
    path=rdir/'rank_ceiling.json'
    if generate:
        specs=[]
        for rank in range(5):
            possible=[]
            for k in T:
                n=np.sum(T[k]*T[k],axis=0,dtype=np.int64).astype(float)
                count=rank+1 if k in lowkeys else 1
                if count>len(n):continue
                Q=np.asarray(M0[k],float)/float(den0)/np.sqrt(n[:,None]*n[None,:])
                ev,V=eigh(Q,subset_by_index=[0,count-1])
                possible.append((float(ev[-1]),k,n,V,count))
            val,k,n,V,count=min(possible,key=lambda x:x[0])
            prop=np.rint(V/np.sqrt(n[:,None])*2**38).astype(np.int64)
            threshold=F(math.ceil(val*10**12)+1,10**12)
            specs.append(dict(rank=rank,key=list(k),threshold=str(threshold),vectors=prop.tolist(),numerical=val))
    else:specs=json.loads(path.read_text())['specs']
    results=[]
    for rec in specs:
        k=tuple(rec['key']);rank=rec['rank'];th=F(rec['threshold']);v=np.array(rec['vectors'],object)
        d=rank+1 if k in lowkeys else 1
        assert v.shape==(T[k].shape[1],d)
        n=np.sum(T[k]*T[k],axis=0,dtype=np.int64).astype(object)
        metric=v.T@(n[:,None]*v);Q=v.T@M0[k]@v
        den=math.lcm(den0,th.denominator)
        P=metric*int(th*den)-Q*(den//den0)
        leading=[int(sy.Matrix(P[:j,:j].tolist()).det()) for j in range(1,d+1)]
        assert min(leading)>0
        # Positive difference forces the span to have full column rank (or
        # check directly by exact Gram determinant).
        assert sy.Matrix(metric.tolist()).det()>0
        results.append(dict(rank=rank,key=list(k),threshold=str(th),negative_subspace_dimension=d,cleared_positive_principal_minors=list(map(str,leading)),unaffected=k not in lowkeys))
        print('PASS universal multiplicity-rank ceiling',rank,'threshold',float(th),'sector',k,'negative dimension',d,flush=True)
    report=dict(specs=specs,results=results,scope='fixed 29-term AKLT baseline and real reflection-odd j=1 additions; no bound for refitting baseline or adding other j')
    if generate:path.write_text(json.dumps(report,indent=2)+'\n')
    else:assert report==json.loads(path.read_text())
    print('PASS universal finite-rank necessary margins (not sufficient)',flush=True)
