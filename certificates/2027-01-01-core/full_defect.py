"""Exact finite momentum-pi local AKLT defect tensor spaces, widths 1--4.
Construct all integer 2x2 replacement tensors, impose global S=1 and
reflection odd by actual exact orbit-coordinate linear constraints, then
quotient out gauge/dependence. Compare with same maximal support Krylov.
No inferential use of the variational numerical optimum; rational quotient
is evaluated exactly from integer Gram moments. No unbounded search.
"""
import math,json,argparse
from pathlib import Path
from fractions import Fraction as F
import numpy as np,scipy.sparse as sp
from flint import fmpz_mat
from scipy.linalg import eigh
from krylov_defect import make_model,modular_schmidt,quad
from range_exclusion import fl

def arr(A):return np.array([[int(A[i,j])for j in range(A.ncols())]for i in range(A.nrows())],object)
def primes_piv(A):
    from range_exclusion import rank_mod
    # Return independent columns over one finite field, exact rank checked.
    r0=fl(A).rank()
    for p in (100019,100043,100049):
        B=(np.asarray(A,object)%p).astype(np.int64);r=0;piv=[]
        for j in range(B.shape[1]):
            ix=np.flatnonzero(B[r:,j])
            if not len(ix):continue
            i=r+int(ix[0]);B[[r,i]]=B[[i,r]];B[r]=B[r]*pow(int(B[r,j]),-1,p)%p
            B[r+1:]=(B[r+1:]-B[r+1:,j,None]*B[r])%p;r+=1;piv.append(j)
            if r==B.shape[0]:break
        if r==r0:return piv
    raise AssertionError('modular pivots failed')

def sym(A):return (A-A.T).nnz==0
def safeprod(A,B):
    # Conservative signed int64 bound: max abs row-sum times max entry.
    a=int(np.abs(A).sum(axis=1).max());b=int(np.abs(B.data).max())if B.nnz else 0
    assert a*b<2**62,(a,b)
    C=(A@B).tocsr();C.eliminate_zeros();return C
def safegram(A,B):return safeprod(A.T.tocsr(),B)

def setup():
    N=14;ids,lookup,H,h0,h7,_,rot=make_model(N);K=len(ids)
    seen=np.zeros(K,bool);orb=np.full(K,-1,np.int32);phase=np.zeros(K,np.int64)
    reps=[];period=[]
    for i in range(K):
        if seen[i]:continue
        o=[i];j=int(rot[i])
        while j!=i:o.append(j);j=int(rot[j])
        seen[o]=True
        if len(o)%2:continue
        orb[o]=len(reps);phase[o]=(-1)**np.arange(len(o));reps.append(i);period.append(len(o))
    reps=np.array(reps,np.int32);period=np.array(period,np.int64);nr=len(reps)
    ix=np.flatnonzero(orb>=0);E=sp.csr_matrix((phase[ix],(ix,orb[ix])),shape=(K,nr))
    W=sp.diags(period,format='csr',dtype=np.int64)
    assert (E.T@E-W).nnz==0
    Hred=safeprod(H[reps,:],E);assert sym(safeprod(W,Hred))
    # O=14 h0 h7 in the alternating translation eigen-subspace.
    O=safegram(safeprod(h0,E),safeprod(h7,E))*14;assert sym(O)
    D=3**N;allids=np.arange(D,dtype=np.int32);s=allids.copy();mag=np.zeros(D,np.int8)
    for _ in range(N):mag+=(s%3).astype(np.int8);s//=3
    upids=allids[mag==N-1];ulook=np.full(D,-1,dtype=np.int32);ulook[upids]=np.arange(len(upids),dtype=np.int32)
    pp=[3**(N-1-i)for i in range(N)]
    digits=[(ids//p%3).astype(np.int8)for p in pp]
    rows=[];cols=[];vals=[]
    for d,p in zip(digits,pp):
        a=np.flatnonzero((d>0)&(orb>=0));r=ulook[ids[a]-p];assert (r>=0).all()
        rows.append(r);cols.append(orb[a]);vals.append(phase[a])
    R=sp.csr_matrix((np.concatenate(vals),(np.concatenate(rows),np.concatenate(cols))),shape=(len(upids),nr))
    # R is normalized spin raising divided by sqrt 2. C=R^T R in
    # orthogonal orbit coordinates (divide each row by orbit length).
    C=safegram(R,R);co=C.tocoo();assert not (co.data%period[co.row]).any()
    C=sp.csr_matrix((co.data//period[co.row],(co.row,co.col)),shape=(nr,nr))
    rev=sum(d[reps].astype(np.int64)*3**i for i,d in enumerate(digits));ri=lookup[rev]
    assert np.all(orb[ri]>=0)
    Ref=sp.csr_matrix((phase[ri],(np.arange(nr),orb[ri])),shape=(nr,nr))
    assert (Ref@Ref-sp.eye(nr,format='csr',dtype=np.int64)).nnz==0
    assert sym(safeprod(W,Ref))
    print('orbit basis dimension',nr,'even orbits, H/O/Casimir built exactly',flush=True)
    return ids,orb,phase,E,W,Hred,O,C,Ref,period

def defects(ids,orb,phase,period,l):
    a=np.array([[[0,2],[0,0]],[[-1,0],[0,1]],[[0,0],[-1,0]]],np.int64)
    C=np.eye(2,dtype=np.int64)[None]
    for _ in range(14-l):C=np.einsum('aij,bjk->abik',C,a).reshape(-1,2,2)
    nr=len(period);m=3**(14-l);w=ids//m;rest=C[ids%m]
    rows=[];cols=[];val=[]
    for x in range(2):
        for y in range(2):
            ix=np.flatnonzero((orb>=0)&(rest[:,y,x]!=0))
            rr=orb[ix];rows.append(rr);cols.append(4*w[ix]+2*x+y)
            # Exact sum over all 14 translates, including short even orbits.
            val.append(phase[ix]*(14//period[rr])*rest[ix,y,x])
    D=sp.csr_matrix((np.concatenate(val),(np.concatenate(rows),np.concatenate(cols))),shape=(nr,4*3**l))
    D.eliminate_zeros()
    return D

def form(D,W,H,O,C,Ref):
    # Only columns actually present in the M=0 momentum-projected family.
    active=np.flatnonzero(np.asarray(np.abs(D).sum(axis=0)).ravel()>0)
    D=D[:,active].tocsr()
    K=safeprod(C-sp.eye(C.shape[0],format='csr',dtype=np.int64),D)
    L=safeprod(Ref+sp.eye(Ref.shape[0],format='csr',dtype=np.int64),D)
    constraint=safegram(K,K)+safegram(L,L);assert sym(constraint)
    E=fl(constraint.toarray());r=E.rank();Z,d=E.nullspace();assert d+r==len(active)
    Z=fmpz_mat([[Z[i,j]for j in range(d)]for i in range(len(active))])
    assert (E*Z).is_zero() and Z.rank()==d
    # Exact H/O moments before restricting. Constrain the actual
    # variational states, not approximate expectation of total spin.
    U=safeprod(H,D);H1=safegram(D,safeprod(W,U));H2=safegram(U,safeprod(W,U));O0=safegram(D,safeprod(O,D))
    assert sym(H1) and sym(H2) and sym(O0)
    A=fl((H2-O0).toarray());B=fl((H1*6).toarray());assert d>0
    Ar=Z.transpose()*A*Z;Br=Z.transpose()*B*Z
    piv=primes_piv(arr(Br));assert piv
    # Gram positivity has model proof H>=0, no ground at momentum pi.
    R=fmpz_mat([[Z[i,j]for j in piv]for i in range(len(active))])
    A0=arr(R.transpose()*A*R);B0=arr(R.transpose()*B*R)
    return D,active,constraint.toarray(),R,A0,B0,A,B,d

def propose(A,B):
    # Use exact Gram scale and numeric eigenvector only to propose a
    # rational coefficient, high precision fallback for ill-conditioning.
    import mpmath as mp
    n=len(B);assert all(B[i,i]>0 for i in range(n))
    scale=np.array([math.sqrt(float(B[i,i]))for i in range(n)])
    # Ratios calculated with high precision to avoid overflow/underflow.
    mp.mp.dps=80
    da=[mp.sqrt(int(B[i,i]))for i in range(n)]
    aa=np.array([[float(mp.mpf(int(A[i,j]))/(da[i]*da[j]))for j in range(n)]for i in range(n)])
    bb=np.array([[float(mp.mpf(int(B[i,j]))/(da[i]*da[j]))for j in range(n)]for i in range(n)])
    e,V=eigh((bb+bb.T)/2);good=e>max(e)*1e-12;assert good.any()
    T=V[:,good]/np.sqrt(e[good]);a=T.T@aa@T
    vals,Vs=eigh((a+a.T)/2);y=T@Vs[:,0]
    c=[mp.mpf(float(x))/s for x,s in zip(y,da)]
    # 80-digit coefficient precision eliminates rounding as an issue;
    # actual eigensolve accuracy is still floating point.
    fac=mp.mpf(10)**75/max(abs(x)for x in c);ci=[int(mp.nint(x*fac))for x in c]
    g=math.gcd(*map(abs,ci));ci=[a//g for a in ci]
    return ci,float(vals[0]),int(good.sum()),float(e[0]),float(e[-1])

def run(max_width=4,old=None):
    ids,orb,phase,E,W,H,O,C,Ref,period=setup();out=[]
    for l in range(1,max_width+1):
        D0=defects(ids,orb,phase,period,l)
        D,active,K,R,A,B,Araw,Braw,d=form(D0,W,H,O,C,Ref)
        rank=len(A);print('width',l,'active',len(active),'kernel dimension',d,'physical independent',rank,flush=True)
        if old is None:
            ci,pr,good,e0,e1=propose(A,B)
            ci=[int(x)for x in ci]
        else:
            r=next(x for x in old['results']if x['width']==l);ci=list(map(int,r['reduced_coefficients']))
            pr,good,e0,e1=r['numerical_proposal'],r['numerical_retained_gram_directions'],r['numeric_scaled_gram_min'],r['numeric_scaled_gram_max']
            # FLINT nullspace bases are deterministic by version; directly
            # compare the recorded full defect coefficient below too.
        val=F(quad(A,ci),quad(B,ci));assert val>0
        cc=R*fmpz_mat([[x]for x in ci]);c=[int(cc[i,0])for i in range(cc.nrows())]
        # Verify the exact actual spin/reflection constraints, not just
        # null eigenvalues of numerical projected Casimir.
        assert (fl(K)*fmpz_mat([[x]for x in c])).is_zero()
        assert val==F(quad(arr(Araw),c),quad(arr(Braw),c))
        mod=100019;cm=np.array([x%mod for x in c],np.int64)
        assert int(np.abs(D).sum(axis=1).max())*(mod-1)<2**62
        z=(D@cm)%mod;v=np.zeros(len(ids),np.int64);ix=orb>=0
        v[ix]=(phase[ix]*z[orb[ix]])%mod
        by,ranklo=modular_schmidt(ids,[v],[1],14,prime=mod)
        ceiling=min(3**6,8+8*sum(3**min(t,l-t)for t in range(1,l)))
        assert ranklo<=ceiling
        result=dict(width=l,active_columns=active.tolist(),raw_nonzero_count=len(active),
                    exact_constraint_kernel_dimension=d,exact_physical_variational_dimension=rank,
                    reduced_coefficients=[str(x)for x in ci],exact_defect_coefficients=[str(x)for x in c],
                    exact_ratio=str(val),decimal=float(val),numerical_proposal=pr,
                    numerical_retained_gram_directions=good,numeric_scaled_gram_min=e0,numeric_scaled_gram_max=e1,
                    pre_twirl_schmidt_modular_lower=ranklo,pre_twirl_schmidt_upper=ceiling,rank_by_m=by,
                    exact_A=[[str(x)for x in a]for a in A],exact_B=[[str(x)for x in b]for b in B])
        print('width',l,'exact ratio',float(val),'rank',ranklo,ceiling,flush=True);out.append(result)
    return dict(N=14,scope='All replacement tensors with given width, projected exact global spin one, reflection odd, momentum pi. Integer Gram arithmetic; rational trial only, not proof of variational optimum. Local certificate dual quotient, not infinite gap.',results=out)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--generate',action='store_true');p.add_argument('--max-width',type=int,default=4);a=p.parse_args()
    f=Path(__file__).with_suffix('.json')
    if a.generate:r=run(a.max_width);f.write_text(json.dumps(r,indent=2)+'\n')
    else:
        old=json.loads(f.read_text());r=run(max(x['width']for x in old['results']),old=old);assert r==old
    print('PASS full exact defect-space constraint and quotient audit')
