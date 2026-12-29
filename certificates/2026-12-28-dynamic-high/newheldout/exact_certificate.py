"""Independent integer reconstruction of the 5-site two-species PVBS certificate.
Run --build to generate a candidate dyadic factor, ordinary replay checks only integers.
"""
from fractions import Fraction as F
from itertools import product,combinations
from pathlib import Path
import sys,json,math,hashlib
import numpy as np
base=Path(__file__).resolve().parent
N=5;dim=3**N; lam=[F(1),F(2,3),F(3,2)];delta=F(3,50)
D=1261; h=np.zeros((9,9),np.int64)
h[4,4]=D;h[8,8]=D
for i,j in combinations(range(3),2):
    r=lam[j]/lam[i];a,b=r.numerator,r.denominator
    assert D%(a*a+b*b)==0
    # Fill rank-one projector entries directly.
    k,l=3*i+j,3*j+i;f=D//(a*a+b*b)
    h[k,k]+=f*b*b;h[l,l]+=f*a*a;h[k,l]-=f*a*b;h[l,k]-=f*a*b
assert np.array_equal(h@h,D*h)
def bond(n,j):
    return np.kron(np.kron(np.eye(3**j,dtype=np.int64),h),np.eye(3**(n-2-j),dtype=np.int64))
hs=[bond(N,j) for j in range(N-1)]
H=sum(hs);states=list(product(range(3),repeat=N))
G=np.zeros((dim,4),dtype=object)
for j,s in enumerate(states):
    n1,n2=s.count(1),s.count(2)
    if n1<=1 and n2<=1:
        x=F(6**(N-1))
        for k,a in enumerate(s):
            x*=lam[a]**k
        assert x.denominator==1;G[j,n1+2*n2]=x.numerator
G=G.astype(object)
assert not (H@G).any(); norms=[int(G[:,j]@G[:,j]) for j in range(4)]
assert all(x>0 for x in norms) and np.array_equal(G.T@G,np.diag(norms))
def modrank(A,p=1000003):
    A=np.asarray(A,dtype=np.int64)%p;A=A.copy();r=0
    for j in range(A.shape[1]):
        t=np.flatnonzero(A[r:,j])
        if not len(t):continue
        k=r+int(t[0]);A[[r,k]]=A[[k,r]];A[r]=A[r]*pow(int(A[r,j]),-1,p)%p
        A[r+1:]=(A[r+1:]-A[r+1:,j,None]*A[r])%p;r+=1
        if r==A.shape[0]:break
    return r
assert modrank(H)==dim-4
def assemble(words,c):
    pieces=[(F(1-delta,2*D),hs[0]+hs[3])]
    pieces += [(F(1,2*D**2),hs[e]@hs[j]+hs[j]@hs[e]) for e in [0,3] for j in range(4) if e!=j]
    for w,v in zip(words,c):
        assert len(w) in [1,2,3] and all(i in [0,1,2] for i in w)
        m=bond(N-1,w[0])
        for j in w[1:]:m=m@bond(N-1,j)
        m=m+m.T;diff=np.kron(np.eye(3,dtype=np.int64),m)-np.kron(m,np.eye(3,dtype=np.int64))
        pieces.append((v/(2*D**len(w)),diff))
    den=math.lcm(*[v.denominator for v,_ in pieces])
    M=sum(np.array(A,dtype=object)*int(v*den) for v,A in pieces)
    assert np.array_equal(M,M.T) and not (M@G).any()
    # Lift exact orthogonal ground projector.
    newden=math.lcm(den,*[100*n for n in norms])
    M=M*(newden//den)+sum(np.outer(G[:,i],G[:,i])*(newden//(100*norms[i])) for i in range(4))
    return M,newden
def build(inputpath,out):
    from scipy.linalg import cholesky,eigh
    d=json.loads(inputpath.read_text());words=d['words'];c=list(map(F,d['coefficients']))
    M,den=assemble(words,c);Q=np.asarray(M,dtype=float)/den
    ev=float(eigh(Q,subset_by_index=[0,0],eigvals_only=True)[0]);assert ev>1e-7
    tau=F(str(ev/2)).limit_denominator(10**12);sd=2**40
    L=np.rint(cholesky(Q-float(tau)*np.eye(dim),lower=True)*sd).astype(np.int64)
    out.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(out/'factor.npz',L=L)
    cert=dict(delta=str(delta),lambda_=[str(x) for x in lam],N=N,words=words,coefficients=[str(v) for v in c],shift=str(tau),factor_denominator=sd,ground_rank=4,numerical_min=ev)
    (out/'certificate.json').write_text(json.dumps(cert,indent=2)+'\n')
def verify(out):
    d=json.loads((out/'certificate.json').read_text());assert F(d['delta'])==delta and d['lambda_']==[str(x) for x in lam] and d['N']==N
    c=list(map(F,d['coefficients']));assert len(c)==len(d['words'])
    M,den=assemble(d['words'],c);tau=F(d['shift']);sd=int(d['factor_denominator'])
    assert tau>0 and sd>0
    with np.load(out/'factor.npz',allow_pickle=False) as f:L=f['L']
    assert L.shape==(dim,dim) and L.dtype==np.int64 and np.abs(L).max()<2**48
    radix=2**12;digits=[np.sign(L)*((np.abs(L)//radix**i)%radix) for i in range(4)]
    assert np.array_equal(L,sum(v*radix**i for i,v in enumerate(digits))) and dim*(radix-1)**2<2**53
    gram=np.zeros((dim,dim),dtype=object)
    for i,u in enumerate(digits):
        for j in range(i,4):
            v=digits[j];x=(u.astype(float)@v.T.astype(float)).astype(np.int64).astype(object)
            if i!=j:x=x+x.T
            gram+=x*radix**(i+j)
    common=math.lcm(den,tau.denominator)
    num=(M*(common//den)-np.eye(dim,dtype=object)*int(tau*common))*sd**2-gram*common
    err=F(int(np.abs(num).sum(axis=1).max()),common*sd**2)
    assert err<tau
    return dict(status='PASS exact held-out PVBS primal',delta=str(delta),active=sum(v!=0 for v in c),word_slots=len(c),dimension=dim,exact_open_kernel_dimension=4,row_error=str(err),row_error_decimal=float(err),lifted_margin=str(tau-err),lifted_margin_decimal=float(tau-err))
if __name__=='__main__':
    if sys.argv[1]=='--build':
        out=Path(sys.argv[3]);build(Path(sys.argv[2]),out)
    else:out=Path(sys.argv[1])
    print(json.dumps(verify(out),indent=2))
