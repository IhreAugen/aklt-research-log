"""Bounded feasibility pilot, full particle-number sectors, not proof by floats."""
from itertools import product,combinations
from fractions import Fraction as F
from pathlib import Path
import numpy as np,json,math,time
from scipy.linalg import eigh
from scipy.optimize import linprog
base=Path(__file__).resolve().parent
N=5;local=3;dim=local**N;lam=[F(1),F(2,3),F(3,2)];delta=F(3,50)
D=math.lcm(*[(lam[j]/lam[i]).numerator**2+(lam[j]/lam[i]).denominator**2 for i,j in combinations(range(3),2)])
h=np.zeros((9,9),np.int64)
for i in [1,2]:h[3*i+i,3*i+i]=D
for i,j in combinations(range(3),2):
    r=lam[j]/lam[i];a,b=r.numerator,r.denominator
    v=np.zeros(9,np.int64);v[3*i+j]=b;v[3*j+i]=-a
    h+=np.outer(v,v)*(D//(a*a+b*b))
assert np.array_equal(h@h,D*h)
def sites(n):
    return [np.kron(np.kron(np.eye(3**i,dtype=np.int64),h),np.eye(3**(n-2-i),dtype=np.int64)) for i in range(n-1)]
hs=sites(N);ys=sites(N-1)
H=sum(hs); words=[]; ints=[];denoms=[];rows=[];p=1000003
for degree in [1,2,3]:
 for word in product(range(3),repeat=degree):
    m=ys[word[0]].copy()
    for j in word[1:]:m=m@ys[j]
    m=m+m.T;diff=np.kron(np.eye(3,dtype=np.int64),m)-np.kron(m,np.eye(3,dtype=np.int64))
    r=diff.ravel()%p
    for pivot,v in rows:r=(r-r[pivot]*v)%p
    nonz=np.flatnonzero(r)
    if len(nonz):
        k=int(nonz[0]);v=(r*pow(int(r[k]),-1,p))%p;rows.append((k,v))
        words.append(list(word));ints.append(diff);denoms.append(2*D**degree)
print('independent directions',len(words),words,flush=True)
config=list(product(range(3),repeat=N));G=np.zeros((dim,4),dtype=np.int64)
for i,state in enumerate(config):
    count=(state.count(1),state.count(2))
    if count in [(0,0),(1,0),(0,1),(1,1)]:
        a=F(1)
        for j,s in enumerate(state):a*=lam[s]**j
        a*=6**(N-1);assert a.denominator==1
        G[i,[(0,0),(1,0),(0,1),(1,1)].index(count)]=int(a)
assert not (H@G).any() and all(not (m@G).any() for m in ints)
PG=G@np.linalg.inv(G.T@G)@G.T
Pnum=hs[0]+hs[-1];Bnum=sum(hs[e]@hs[j]+hs[j]@hs[e] for e in [0,N-2] for j in range(N-1) if j!=e)
A=(1-float(delta))*Pnum/(2*D)+Bnum/(2*D**2)
dirs=np.array([m/d for m,d in zip(ints,denoms)])
assert np.max(abs(A@G))<1e-9
blocks=[]
for n1 in range(N+1):
 for n2 in range(N-n1+1):
    ii=np.array([j for j,x in enumerate(config) if x.count(1)==n1 and x.count(2)==n2])
    if not len(ii):continue
    ix=np.ix_(ii,ii);blocks.append(dict(label=[n1,n2],ii=ii,A=(A+PG*.01)[ix],Ds=dirs[:,ii[:,None],ii]))
def spec(c,k=3):
    out=[]
    for b in blocks:
        q=b['A']+np.tensordot(c,b['Ds'],axes=1)
        es,vs=eigh(q,subset_by_index=[0,min(k,len(q))-1])
        for e,v in zip(es,vs.T):
            # For kernel eigenvectors the artificial lift is exact; leave in all cuts.
            full=np.zeros(dim);full[b['ii']]=v
            out.append((float(e),full,b['label']))
    return sorted(out,key=lambda r:r[0])
def cuts(vs):
    V=np.array([r[1] for r in vs])
    return np.sum(V*(V@(A+PG*.01)),axis=1),np.array([np.sum(V*(V@m),axis=1) for m in dirs]).T
def fit(keep,maxiter=40,start=None,threshold=1e-7):
    c=np.zeros(len(words)) if start is None else start.copy()
    c[[j for j in range(len(words)) if j not in keep]]=0
    B,C=cuts(spec(c));hist=[];best=-1e99;bc=c.copy()
    for k in range(maxiter):
        res=linprog(np.r_[np.zeros(len(keep)),-1],A_ub=np.column_stack((-C[:,keep],np.ones(len(B)))),b_ub=B,bounds=[(-1,1)]*len(keep)+[(None,None)],method='highs')
        if not res.success:break
        c=np.zeros(len(words));c[keep]=np.round(res.x[:-1],10);S=spec(c)
        v=S[0][0]
        if v>best:best=v;bc=c.copy()
        hist.append(dict(round=k+1,lp=float(res.x[-1]),actual=v,sector=S[0][2],cuts=len(B)))
        if v>threshold:break
        B2,C2=cuts(S);B=np.r_[B,B2];C=np.vstack([C,C2])
    return dict(history=hist,best_eigenvalue=best,coefficients=[str(F(round(float(v)*10**10),10**10)) for v in bc])
if __name__=='__main__':
    t=time.monotonic(); result=fit(list(range(len(words))))
    result.update(delta=str(delta),N=N,lambda_=[str(x) for x in lam],words=words,denominator=D,elapsed=time.monotonic()-t)
    (base/'baseline.json').write_text(json.dumps(result,indent=2)+'\n')
    print('baseline',result['best_eigenvalue'],'rounds',len(result['history']), 'elapsed',result['elapsed'],flush=True)
