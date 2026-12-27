"""Exact one-species PVBS acceptance fixture for endpoint-averaged gap certificates.
This is a known-solvable second model, NOT evidence of cross-model sparsification.
Requires numpy and sympy. All sign/identity decisions are integer or rational.
"""
from fractions import Fraction as F
from itertools import combinations
import json,math
import numpy as np
import sympy as sp
eye=lambda n:np.eye(2**n,dtype=np.int64)
def hnum(a,b):
    d=a*a+b*b
    return np.array([[0,0,0,0],[0,b*b,-a*b,0],[0,-a*b,a*a,0],[0,0,0,d]],np.int64)
def hsites(h,N):
    return [np.kron(np.kron(eye(i),h),eye(N-2-i)) for i in range(N-1)]
def anti(A,B):return A@B+B@A
def modrank(A,p=1000003):
    A=np.asarray(A)%p; A=A.copy(); n,m=A.shape;r=0
    for j in range(m):
        ii=np.flatnonzero(A[r:,j])
        if not len(ii):continue
        k=r+int(ii[0]);A[[r,k]]=A[[k,r]]
        A[r]=(A[r]*pow(int(A[r,j]),-1,p))%p
        A[r+1:]=(A[r+1:]-A[r+1:,j,None]*A[r])%p
        r+=1
        if r==n:break
    return r
def parttrace(R,N,side):
    a=R.reshape(2,2**(N-1),2,2**(N-1)) if side=='first' else R.reshape(2**(N-1),2,2**(N-1),2)
    return np.trace(a,axis1=0 if side=='first' else 1,axis2=2 if side=='first' else 3)
def bit_operator(h,N,i,j):
    out=np.zeros((2**N,2**N),dtype=np.int64);si=1<<(N-1-i);sj=1<<(N-1-j)
    for c in range(2**N):
        loc=2*bool(c&si)+bool(c&sj)
        base=c&~(si|sj)
        for r in range(4):
            if h[r,loc]:
                out[base|((r//2)*si)|((r%2)*sj),c]+=h[r,loc]
    return out
def ring_check(a,b,N):
    h=hnum(a,b);d=a*a+b*b;ab=a*b
    H=sum(bit_operator(h,N,i,(i+1)%N) for i in range(N))
    ni=np.diag([0,1]);lo=np.array([[0,1],[0,0]],np.int64)
    ns=[np.kron(np.kron(eye(i),ni),eye(N-1-i)) for i in range(N)]
    bs=[np.kron(np.kron(eye(i),lo),eye(N-1-i)) for i in range(N)]
    rhs=(d-2*ab)*sum(ns)+ab*sum((bs[i]-bs[(i+1)%N]).T@(bs[i]-bs[(i+1)%N]) for i in range(N))
    assert np.array_equal(H,rhs)
    u=np.zeros(2**N,np.int64);u[[1<<i for i in range(N)]]=1
    assert np.array_equal(H@u,(d-2*ab)*u)
    # One-particle exact circulant verifies dispersion, also at critical lambda=1.
    inds=[1<<(N-1-i) for i in range(N)]
    mat=H[np.ix_(inds,inds)]
    expected=d*np.eye(N,dtype=np.int64)
    for i in range(N):expected[i,(i+1)%N]-=ab;expected[(i+1)%N,i]-=ab
    assert np.array_equal(mat,expected)
    return dict(N=N,periodic_gap=str(F(d-2*ab,d)) if a!=b else None,uniform_one_particle_energy=str(F(d-2*ab,d)),uniform_one_particle_is_excited=a!=b,spectrum_formula='1-2s*cos(2*pi*m/N) (one-particle)')
def open_check(a,b,N):
    h=hnum(a,b);d=a*a+b*b;ab=a*b
    H=sum(hsites(h,N));vac=np.zeros(2**N,np.int64);vac[0]=1
    edge=np.zeros(2**N,np.int64)
    inds=[1<<(N-1-i) for i in range(N)]
    edge[inds]=[a**i*b**(N-1-i) for i in range(N)]
    assert not (H@vac).any() and not (H@edge).any()
    D=np.zeros((N-1,N),np.int64)
    for i in range(N-1):D[i,i:i+2]=[-a,b]
    assert np.array_equal(H[np.ix_(inds,inds)],D.T@D)
    assert np.array_equal(D@D.T,d*np.eye(N-1,dtype=np.int64)-ab*(np.eye(N-1,k=1,dtype=np.int64)+np.eye(N-1,k=-1,dtype=np.int64)))
    rank=modrank(H)
    assert rank==2**N-2 # modular lower bound + two exact independent null vectors gives exact rank.
    return dict(N=N,exact_kernel_dimension=2,modular_rank=rank,gap_formula='1-2s*cos(pi/N)')
def case(a,b):
    d=a*a+b*b;ab=a*b;h=hnum(a,b);s=F(ab,d);delta=1-2*s
    assert np.array_equal(h@h,d*h)
    P,Q=hsites(h,3)
    T=anti(P,Q)+ab*(P+Q) # d² S(P/d,Q/d)
    mins=0;zero=0
    mat=sp.Matrix(T.tolist())
    for k in range(1,9):
        for I in combinations(range(8),k):
            val=mat.extract(I,I).det();assert val>=0,(a,b,I,val)
            mins+=1;zero+=val==0
    hs=hsites(h,8)
    endpoint=hs[0]+hs[6]
    all_pairs=sum(anti(hs[e],hs[j]) for e in (0,6) for j in range(7) if j!=e)
    # exact 2d² times q(delta*) with Y=s(h0-h5)/2 on 7 sites.
    Y=d*0+ab*(hs[1]-hs[6]-hs[0]+hs[5])
    qnum=2*ab*endpoint+all_pairs+Y
    pos=anti(hs[0],hs[1])+ab*(hs[0]+hs[1])+anti(hs[6],hs[5])+ab*(hs[6]+hs[5])
    disjoint=[]
    for e in (0,6):
        for j in range(7):
            if j==e or abs(j-e)==1:continue
            assert np.array_equal(hs[e]@hs[j],hs[j]@hs[e])
            pos+=2*(hs[e]@hs[j]);disjoint.append([e,j])
    assert np.array_equal(qnum,pos)
    # Red. density of translation invariant one-particle vector on length-14 ring.
    N=14;u=np.zeros(256,np.int64);u[[1<<i for i in range(8)]]=1
    R=np.outer(u,u);R[0,0]=N-8
    assert np.trace(R)==N and np.array_equal(parttrace(R,8,'first'),parttrace(R,8,'last'))
    expectation=F(int(np.sum(R*qnum)),2*d*d*N)
    pval=F(int(np.sum(R*endpoint)),2*d*N)
    assert expectation==0 and pval==delta/N
    eps=F(1,1000)
    above=-eps*pval;below=eps*pval
    # Direct rational shift in q from endpoint including same telescope.
    qabove_num=qnum*eps.denominator-eps.numerator*d*endpoint
    qbelow_num=qnum*eps.denominator+eps.numerator*d*endpoint
    assert F(int(np.sum(R*qabove_num)),2*d*d*N*eps.denominator)==above
    assert F(int(np.sum(R*qbelow_num)),2*d*d*N*eps.denominator)==below
    if a!=b:assert above<0<below
    else:assert above==below==0
    # Negative control: wrong orientation of Y cannot be assumed equivalent at lambda!=1.
    # The physical single-bond swap is not the same as reversal of oriented bond labels.
    SW=np.eye(4,dtype=np.int64)[[0,2,1,3]]
    if a!=b:assert not np.array_equal(SW@h@SW,h)
    return dict(lambda_=str(F(a,b)),delta_star=str(delta),adjacent_principal_minors=mins,zero_minors=int(zero),
                exact_8site_identity=True,disjoint_terms=len(disjoint),endpoint_modular_rank=modrank(qnum),
                dual_marginal_match=True,dual_N=N,dual_endpoint_expectation=str(pval),dual_delta_star=str(expectation),
                dual_delta_star_plus_1_over_1000=str(above),dual_delta_star_minus_1_over_1000=str(below),
                ring=[ring_check(a,b,k) for k in [3,4,7,8]],open=[open_check(a,b,k) for k in [2,3,5,8]])
if __name__=='__main__':
    rows=[case(a,b) for a,b in [(1,2),(2,3),(3,2),(9,10),(1,1)]]
    print(json.dumps({'cases':rows,'status':'PASS all exact fixture checks'},indent=2))
