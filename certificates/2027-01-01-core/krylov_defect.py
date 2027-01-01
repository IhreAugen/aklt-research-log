"""Exact finite-ring, momentum-pi MPS-defect Krylov controls.
No global diagonalization and no numerical sign used for the final quotient.
Basis arrays are primitive integer vectors in the M=0 sector of N=14.
"""
import math,json, argparse
from pathlib import Path
from fractions import Fraction as F
import numpy as np
import scipy.sparse as sp
import mpmath as mp

P6=np.array([[6,0,0,0,0,0,0,0,0],
             [0,3,0,3,0,0,0,0,0],
             [0,0,1,0,2,0,1,0,0],
             [0,3,0,3,0,0,0,0,0],
             [0,0,2,0,4,0,2,0,0],
             [0,0,0,0,0,3,0,3,0],
             [0,0,1,0,2,0,1,0,0],
             [0,0,0,0,0,3,0,3,0],
             [0,0,0,0,0,0,0,0,6]],dtype=np.int64)

def maxabs(a):return int(np.abs(a).max())
def dot(a,b):
    # Integer splitting: each digit dot fits signed int64 by row count.
    if len(a)*maxabs(a)*maxabs(b)<2**62:return int(a@b)
    radix=2**20; assert len(a)*(radix-1)**2<2**62
    def split(x):
        sign=np.sign(x);u=np.abs(x);res=[]
        while u.any():
            res.append((u%radix)*sign);u=u//radix
        return res
    A,B=split(a),split(b)
    return sum(int(x@y)*radix**(i+j) for i,x in enumerate(A) for j,y in enumerate(B))

def make_model(N):
    D=3**N;ids=np.arange(D,dtype=np.int32);s=ids.copy();ms=np.zeros(D,dtype=np.int8)
    for i in range(N):ms+=(s%3).astype(np.int8);s//=3
    ids=ids[ms==N].copy(); del s,ms
    K=len(ids);lookup=np.full(D,-1,dtype=np.int32);lookup[ids]=np.arange(K,dtype=np.int32)
    pow3=[3**(N-1-i) for i in range(N)]
    digits=[(ids//p%3).astype(np.int8) for p in pow3]
    mats=[]
    # Explicit pair index transitions in spin product basis.
    for i in range(N):
        j=(i+1)%N; a,b=digits[i],digits[j];pair=3*a+b
        rows=[];cols=[];vals=[]
        for old in range(9):
            ix=np.flatnonzero(pair==old)
            for new in np.flatnonzero(P6[old]):
                ne=ids[ix]+(int(new//3)-old//3)*pow3[i]+(int(new%3)-old%3)*pow3[j]
                jj=lookup[ne];assert np.all(jj>=0)
                rows.append(ix);cols.append(jj);vals.append(np.full(len(ix),P6[old,new],dtype=np.int64))
        M=sp.csr_matrix((np.concatenate(vals),(np.concatenate(rows),np.concatenate(cols))),shape=(K,K))
        assert (M-M.T).nnz==0
        mats.append(M)
    H=sum(mats[1:],mats[0]);H.sum_duplicates()
    # AKLT ground, gauge Aplus=2 e12 and Aminus=-e21 gives identical
    # M=0 trace to standard sqrt(2) matrices. A0=-sigma_z.
    A=np.array([[[0,2],[0,0]],[[-1,0],[0,1]],[[0,0],[-1,0]]],dtype=np.int64)
    def partial(m):
        B=np.eye(2,dtype=np.int64)[None]
        for _ in range(m):B=np.einsum('aij,bjk->abik',B,A).reshape(-1,2,2)
        return B
    m=N//2;B,C=partial(m),partial(N-m)
    g=np.einsum('aij,aji->a',B[ids//3**(N-m)],C[ids%3**(N-m)])
    assert maxabs(g)>0 and not (H@g).any()
    orbit=lookup[ids//3+(ids%3)*3**(N-1)];assert (orbit>=0).all()
    assert np.array_equal(g[orbit],g)
    stagger=sum(((-1)**i)*(1-d.astype(np.int64)) for i,d in enumerate(digits))
    v=g*stagger;v//=np.gcd.reduce(np.abs(v))
    assert maxabs(v)>0 and np.array_equal(v[orbit],-v)
    # S+ = sqrt(2) R for spin one, so at M=0 the Casimir is 2 R^T R.
    # Verify the ground singlet and exact excited total spin one directly.
    def raise_row(x):
        a=np.zeros(D,np.int64)
        for d,p in zip(digits,pow3):
            ix=np.flatnonzero(d>0);np.add.at(a,ids[ix]-p,x[ix])
        return a
    assert not raise_row(g).any()
    raised=raise_row(v);back=np.zeros(len(v),np.int64)
    for d,p in zip(digits,pow3):
        ix=np.flatnonzero(d>0);back[ix]+=raised[ids[ix]-p]
    assert np.array_equal(back,v)
    rev=sum(d.astype(np.int64)*3**i for i,d in enumerate(digits));jrev=lookup[rev]
    assert np.array_equal(v[jrev],-v)
    return ids,lookup,H,mats[0],mats[N//2],v,orbit

def quad(A,c):return sum(int(a)*int(b)*int(A[i][j]) for i,a in enumerate(c) for j,b in enumerate(c))
def cross(A,B):
    return [[dot(v,w) for w in B] for v in A]

def optimize(A,B,k):
    # Scale exact entries by diagonal B norms before high-precision solve.
    mp.mp.dps=100
    d=[mp.sqrt(B[i][i]) for i in range(k)]
    left=mp.matrix([[mp.mpf(A[i][j])/(d[i]*d[j]) for j in range(k)] for i in range(k)])
    right=mp.matrix([[mp.mpf(B[i][j])/(d[i]*d[j]) for j in range(k)] for i in range(k)])
    L=mp.cholesky(right);inv=L**-1;M=inv*left*inv.T
    ev,U=mp.eigsy((M+M.T)/2)
    y=inv.T*U[:,0];c=[y[i]/d[i] for i in range(k)];fac=mp.mpf(10)**75/max(abs(a) for a in c)
    ci=[int(mp.nint(t*fac)) for t in c];d0=math.gcd(*map(abs,ci));ci=[x//d0 for x in ci]
    num,den=quad(A[:k],ci),quad(B[:k],ci);assert den>0 and num>0
    bound=F(num,den);return dict(krylov_dimension=k,max_defect_width=k,coefficient=[str(x) for x in ci],proposal=str(ev[0]),exact_ratio=str(bound),decimal=float(bound))

def modular_schmidt(ids,vs,c,N,w=8,prime=100019):
    # Rank lower over a prime; exact upper is separately given by locality.
    var=np.zeros(len(ids),dtype=np.int64)
    for v,a in zip(vs,c):var=(var+(v%prime)*(int(a)%prime))%prime
    D=3**(N-w);B=np.zeros((3**w,D),np.int64);B[ids//D,ids%D]=var
    def mags(n):
        ids=np.arange(3**n);d=ids.copy();s=np.zeros(len(ids),np.int16)
        for _ in range(n):s+=1-d%3;d//=3
        return s
    m1,m2=mags(w),mags(N-w)
    def rank(x):
        z=x.copy();r=0
        for j in range(z.shape[1]):
            ix=np.flatnonzero(z[r:,j])
            if not len(ix):continue
            a=r+int(ix[0]);z[[r,a]]=z[[a,r]];z[r]=z[r]*pow(int(z[r,j]),-1,prime)%prime
            z[r+1:]=(z[r+1:]-z[r+1:,j,None]*z[r])%prime;r+=1
            if r==z.shape[0]:break
        return r
    by={str(m):rank(B[np.ix_(m1==m,m2==-m)]) for m in range(-min(w,N-w),min(w,N-w)+1)}
    return by,sum(by.values())

def run(N=14,max_order=12,old=None):
    assert N==14, 'opposite-pair identity used here is specific to N=14'
    assert np.array_equal(P6@P6,6*P6)
    ids,lookup,H,h0,h7,v,orbit=make_model(N);rowsum=int(np.abs(H).sum(axis=1).max())
    V=[v];factors=[]
    for i in range(max_order+1):
        if maxabs(V[-1])*rowsum>=2**62:
            print('stop before overflow',i,flush=True);break
        x=H@V[-1];g=int(np.gcd.reduce(np.abs(x)));assert g>0;x//=g
        assert np.array_equal(x[orbit],-x)
        V.append(x);factors.append(g)
        print('power',i+1,'max',maxabs(x),'gcd',g,flush=True)
    k=len(V)-1; assert k>=3
    # Basis V_0..V_{k-1} and known exact H V_i=g_i V_{i+1}.
    H1=[[factors[j]*dot(V[i],V[j+1]) for j in range(k)] for i in range(k)]
    H2=[[factors[i]*factors[j]*dot(V[i+1],V[j+1]) for j in range(k)] for i in range(k)]
    assert np.array_equal(H1,np.array(H1,dtype=object).T) and np.array_equal(H2,np.array(H2,dtype=object).T)
    l=[h0@x for x in V[:k]];r=[h7@x for x in V[:k]]
    O=[[14*dot(x,y) for y in r] for x in l]
    assert np.array_equal(O,np.array(O,dtype=object).T)
    A=[[H2[i][j]-O[i][j] for j in range(k)]for i in range(k)]
    B=[[6*u for u in row]for row in H1]
    results=[]
    for j in range(1,k+1):
        if old is None:
            try:r=optimize(A,B,j)
            except (ValueError,ZeroDivisionError) as e:print('stop at exact/precision dependence',j,str(e),flush=True);break
        else:
            if j>len(old['results']):break
            r=dict(old['results'][j-1])
            ci=list(map(int,r['coefficient']))
            assert quad(B,ci)>0 and F(quad(A,ci),quad(B,ci))==F(r['exact_ratio'])
        # Valid explicit Schmidt-rank ceiling if l<=min(block, complement).
        L=j
        rank_by,rank_lower=modular_schmidt(ids,V[:j],r['coefficient'],N)
        ceiling=min(3**6,8+8*sum(3**min(t,L-t) for t in range(1,L))) if L<=6 else 3**6
        assert rank_lower<=ceiling
        r.update(pre_twirl_schmidt_modular_lower=rank_lower,pre_twirl_schmidt_by_m=rank_by,
                 pre_twirl_schmidt_upper=ceiling,twirled_physical_rank_upper=min(3**8,3*ceiling))
        results.append(r);print('dimension',j,'ratio',r['decimal'],'rank',rank_lower,ceiling,flush=True)
    return dict(N=N,exact_global_spin=1,exact_reflection_parity=-1,magnetization_zero_dim=len(ids),row_bound=rowsum,factors=factors,
                H1=[[str(x) for x in r]for r in H1],H2=[[str(x) for x in r]for r in H2],O=[[str(x) for x in r]for r in O],
                results=results,scope='Exact projective Rayleigh upper for fixed local certificate architecture, not physical infinite gap. Numeric eigensolve chooses integer coefficients; all stated quotients use exact integer quadratic forms. Modular rank is lower only; locality/MPS gives independent rank upper.')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--generate',action='store_true');p.add_argument('--order',type=int,default=12);a=p.parse_args()
    path=Path(__file__).with_suffix('.json')
    if a.generate:
        r=run(max_order=a.order);path.write_text(json.dumps(r,indent=2)+'\n')
    else:
        # Independent rebuild and re-evaluate all integer data; do not rely on
        # agreeing floating point eigenvectors for exact certificate validity.
        old=json.loads(path.read_text());r=run(max_order=a.order,old=old)
        for z in ('N','exact_global_spin','exact_reflection_parity','magnetization_zero_dim','row_bound','factors','H1','H2','O'):assert r[z]==old[z],z
        A=[[int(a)-int(b) for a,b in zip(x,y)]for x,y in zip(old['H2'],old['O'])]
        B=[[6*int(x) for x in y] for y in old['H1']]
        for x in old['results']:
            c=list(map(int,x['coefficient']));assert F(quad(A,c),quad(B,c))==F(x['exact_ratio'])
        # Rank checks for recomputed proposals agree in the deterministic
        # high precision build, but not required to certify old ratio.
        assert len(r['results'])==len(old['results'])
        for x,y in zip(r['results'],old['results']):
            assert x['pre_twirl_schmidt_modular_lower'] == y['pre_twirl_schmidt_modular_lower']
            assert x['pre_twirl_schmidt_upper'] == y['pre_twirl_schmidt_upper']
        print('PASS independently rebuilt exact integer Gram moments and all saved Rayleigh quotients')
