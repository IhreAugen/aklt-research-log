"""Exact multi-site extension countercheck: rank scales with fusion multiplicity.

For an SU(2)-scalar local j=1 correction, projection to fixed global J has
one copy per exterior spin s such that j⊗s contains J. A mixed exterior
representation can have several such branches. We exhibit actual spin and
global reflection eigenstates where the pure Rayleigh response has rank
strictly greater than one when two exterior spin-1 sites are used.
"""
from itertools import product
from fractions import Fraction as F
import numpy as np,scipy.sparse as sp,math,json

def make_C(ws):
    n=len(ws[0]);lookup={w:i for i,w in enumerate(ws)}
    row=[];col=[];vals=[]
    for i,w in enumerate(ws):
        row.append(i);col.append(i);vals.append(2*n+2*sum(w[a]*w[b] for a in range(n) for b in range(a+1,n)))
        for a in range(n):
            for b in range(n):
                if a==b or w[a]>=1 or w[b]<=-1:continue
                x=list(w);x[a]+=1;x[b]-=1;j=lookup[tuple(x)]
                row.append(j);col.append(i);vals.append(2)
    C=sp.csr_matrix((np.array(vals,np.int64),(row,col)),shape=(len(ws),len(ws)))
    assert (C-C.T).nnz==0
    return C
def primitive(v):
    g=math.gcd(*map(int,v));assert g
    return v//g
def exact_apply(C,v,shift):
    mx=max(abs(int(x)) for x in v);bound=int(np.abs(C).sum(axis=1).max())+abs(shift)
    if mx*bound<2**62:
        vn=C@v.astype(np.int64)-shift*v.astype(np.int64)
        return vn.astype(object)
    out=np.empty(len(v),object)
    for i in range(len(v)):
        a,b=C.indptr[i:i+2]
        out[i]=sum(int(x)*int(v[j]) for x,j in zip(C.data[a:b],C.indices[a:b]))-shift*int(v[i])
    return out
def rank_mod(Z,p=100019):
    B=(Z%p).astype(np.int64);r=0
    for i in range(B.shape[1]):
        loc=np.flatnonzero(B[r:,i])
        if not len(loc):continue
        j=r+int(loc[0]);B[[r,j]]=B[[j,r]];B[r]=B[r]*pow(int(B[r,i]),-1,p)%p
        B[r+1:]=(B[r+1:]-B[r+1:,i,None]*B[r])%p;r+=1
        if r==B.shape[0]:break
    return r

def run_fusion_multiplicity(rdir,E,O,local7,generate):
    loc7={w:i for i,w in enumerate(local7)};records=[]
    for ext in (1,2):
        N=7+ext
        ws=[w for w in product((1,0,-1),repeat=N) if sum(w)==0];lookup={w:i for i,w in enumerate(ws)}
        rv=np.array([lookup[w[::-1]] for w in ws])
        C=make_C(ws)
        assert (C[rv][:,rv]-C).nnz==0
        ex=list(product((1,0,-1),repeat=ext));exloc={w:i for i,w in enumerate(ex)}
        Cp=make_C(ex).toarray().astype(object);Id=np.eye(len(ex),dtype=object)
        splist=[1] if ext==1 else [0,1,2]
        Ps={}
        for spin in splist:
            P=Id.copy();den=1
            for t in splist:
                if t==spin:continue
                P=P@(Cp-t*(t+1)*Id);den*=spin*(spin+1)-t*(t+1)
            if den<0:P=-P;den=-den
            assert np.array_equal(P@P,den*P) and np.array_equal(Cp@P,spin*(spin+1)*P)
            Ps[spin]=(P,den)
        dc=math.lcm(*[den for _,den in Ps.values()])
        assert np.array_equal(sum((P*(dc//den) for P,den in Ps.values()),np.zeros_like(Id)),dc*Id)
        def response(L):
            A=np.zeros((48,42),object)
            for ip,p in enumerate(ex):
                m=-sum(p)
                if abs(m)>1:continue
                vec=L[:,ip]
                a=E[m].astype(object).T@vec;b=O[m].astype(object).T@vec
                A+=np.outer(a,b)
            return A
        for J in range(0,2+ext):
            allowed=[spin for spin in splist if abs(1-spin)<=J<=1+spin]
            if not allowed:continue
            for eps in (-1,1):
                # Frozen deterministic product seed; no spectral numerical data.
                v=np.array([((i*i*13+i*73+11)%97)-48 for i in range(len(ws))],object)
                v=v+eps*v[rv]
                for ell in range(N+1):
                    if ell!=J:v=primitive(exact_apply(C,v,ell*(ell+1)))
                assert not exact_apply(C,v,J*(J+1)).any() and np.array_equal(v[rv],eps*v)
                L=np.zeros((len(local7),len(ex)),object)
                for i,w in enumerate(ws):
                    if w[:7] in loc7:L[loc7[w[:7]],exloc[w[7:]]]=v[i]
                A=response(L);branch=[];denA=math.lcm(*[den**2 for _,den in Ps.values()]);total=np.zeros_like(A)
                for spin,(P,den) in Ps.items():
                    As=response(L@P)
                    if spin not in allowed:assert not As.any()
                    rs=rank_mod(As);assert rs<=1
                    if spin in allowed:assert rs==1
                    # All 2x2 minors zero iff rows proportional; exact full
                    # cross-product identity, not merely modular rank upper.
                    if As.any():
                        i,j=next((i,j) for i in range(48) for j in range(42) if As[i,j])
                        assert np.array_equal(As*As[i,j],np.outer(As[:,j],As[i,:]))
                    total+=As*(denA//den**2)
                    branch.append(dict(exterior_spin=spin,rank=rs,allowed=spin in allowed))
                assert np.array_equal(total,A*denA)
                r=rank_mod(A);assert r==len(allowed)
                # Exact right/left reflection sign for cross-parity response:
                R=np.zeros_like(L)
                for i,w in enumerate(ws):
                    if w[ext:] in loc7:R[loc7[w[ext:]],exloc[w[:ext]]]=v[i]
                assert np.array_equal(response(R),-A)
                records.append(dict(exterior_sites=ext,site_count=N,magnetization_zero_dimension=len(ws),total_spin=J,reflection=eps,fusion_multiplicity=len(allowed),branch_ranks=branch,
                    response_rank_lower_mod_100019=r,response_rank_upper_by_exact_branch_sum=len(allowed),exact_reflection_sign=True,vector_norm2=str(int(v@v))))
                print('PASS fusion multiplicity',ext,J,eps,'exact response rank',r,flush=True)
    result=dict(records=records,scope='selected exact definite J/reflection pure states; a two-site exterior has fusion multiplicity 3 at J=1, so the one-site rank-one theorem does not extend unchanged')
    f=rdir/'fusion_multiplicity_result.json'
    if generate:f.write_text(json.dumps(result,indent=2)+'\n')
    else:assert result==json.loads(f.read_text())
    print('PASS exact one-site and two-site fusion-multiplicity countercheck',flush=True)
