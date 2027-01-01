"""Exact SU(2)/reflection-twirled, ground-projected sector ranks of
structured translation-eigenstate AKLT deflect-Krylov duals.
The local dual feasibility is an algebraic consequence of translation
invariance; allowed Y kills both embedded local ground supports. The
columns of each positive reduced covariance sum give its exact range.
"""
import math,json
from itertools import product
from fractions import Fraction as F
import numpy as np
import scipy.sparse as sp
from flint import fmpz_mat
from range_exclusion import rank_mod,fl
from krylov_defect import make_model,maxabs,dot,quad

def hstack(blocks,d):
    total=sum(x.ncols() for x in blocks)
    C=fmpz_mat(d,total)
    pos=0
    for a in blocks:
        for i in range(d):
            for j in range(a.ncols()):C[i,pos+j]=a[i,j]
        pos+=a.ncols()
    return C

def exact_rank(C,p=100019):
    d,b=C.nrows(),C.ncols()
    r=C.rank()
    A=np.array([[int(C[i,j])%p for j in range(b)]for i in range(d)],np.int64)
    lo=rank_mod(A,p)
    if lo<r:lo=max(lo,rank_mod(np.array([[int(C[i,j])%100043 for j in range(b)]for i in range(d)],np.int64),100043))
    assert lo<=r
    # Independent exact upper witness: left null space dimension d-r
    # and verify exact multiplication and independence. Full-row-rank
    # case upper is dimension alone.
    if r<d:
        U,s=C.transpose().nullspace();assert s==d-r
        K=fmpz_mat([[U[i,j] for j in range(s)]for i in range(d)])
        assert (C.transpose()*K).is_zero()
        assert K.rank()==s
    else:s=0
    return r,lo,s

def run(rdir, T,G,metric,generate):
    data_dir=rdir.parent/'2027-01-01-core'
    source=json.loads((data_dir/'krylov_defect.json').read_text())
    assert source['N']==14 and source['exact_global_spin']==1
    path=data_dir/'krylov_profile.json'
    ks=[1,3,5,6,7,9,13]
    if not generate:old=json.loads(path.read_text());ks=[x['krylov_dimension'] for x in old['results']]
    ids,lookup,H,h0,h7,v,orbit=make_model(14);rowsum=int(np.abs(H).sum(axis=1).max())
    V=[v]
    for f in source['factors'][:max(ks)-1]:
        assert maxabs(V[-1])*rowsum<2**62
        x=H@V[-1];assert int(np.gcd.reduce(np.abs(x)))==f
        x//=f;assert np.array_equal(x[orbit],-x)
        V.append(x)
    ws={n:list(product((1,0,-1),repeat=n))for n in (8,6)}
    by={n:{m:[i for i,w in enumerate(ws[n])if sum(w)==m]for m in range(-n,n+1)}for n in (8,6)}
    arms={}
    for sg in (-1,1):
        for a in range(6):
            m=sg*a;src=[ws[8][i] for i in by[8][m]];tar={ws[8][i]:k for k,i in enumerate(by[8][m+sg])}
            rr=[];cc=[]
            for i,w in enumerate(src):
                for b in range(8):
                    if -1<=w[b]+sg<=1:
                        z=list(w);z[b]+=sg;rr.append(tar[tuple(z)]);cc.append(i)
            arms[m,sg]=sp.csr_matrix((np.ones(len(rr),np.int64),(rr,cc)),shape=(len(tar),len(src)))
    # Store the exact left spin projections, row normalization is a common
    # invertible diagonal matrix and does not affect range dimension.
    projections={};ground={};dims={}
    for k,t in T.items():
        J,eps=k;n,P,Q,B=metric(k);d=t.shape[1];dims[k]=d
        proj={0:fl(t.T)}
        for sg in (-1,1):
            U=t.copy();rj=1
            for a in range(min(J,6)):
                m=sg*a;U=arms[m,sg]@U
                rj*= (J*(J+1)-a*(a+1))//2
                assert all(int(x)==int(y)*rj for x,y in zip(np.sum(U.astype(object)**2,axis=0),n))
                proj[m+sg]=fl(U.T)
        projections[k]=proj
        L=math.lcm(*map(int,n));h=np.array([L//int(x)for x in n],object)
        g=t.astype(object).T@G.astype(object);gg=[g[:,i]for i in range(g.shape[1])if g[:,i].any()]
        if gg:
            vv=gg[0];assert all(not(np.outer(vv,w)-np.outer(w,vv)).any() for w in gg)
            z=h*vv;D=int(vv@z);assert D>0
            R=np.eye(d,dtype=object)*D-np.outer(vv,z)
            assert not(R@vv).any()
            ground[k]=fl(R)
        else:ground[k]=None
    results=[]
    for kn in ks:
        rec=next(x for x in source['results']if x['krylov_dimension']==kn);c=list(map(int,rec['coefficient']))
        assert len(c)==kn
        A=[[int(a)-int(b)for a,b in zip(x,y)]for x,y in zip(source['H2'],source['O'])]
        B=[[6*int(x)for x in row]for row in source['H1']]
        assert F(quad(A,c),quad(B,c))==F(rec['exact_ratio'])
        v=np.zeros(len(ids),object)
        for a,x in zip(c,V):v+=a*x.astype(object)
        # Exact translation sign of complete integer state (not rounded).
        assert np.array_equal(v[orbit],-v)
        wf=np.zeros(3**14,object);wf[ids]=v;wf=wf.reshape(3**8,3**6)
        X={m:fl(wf[np.ix_(by[8][m],by[6][-m])])for m in range(-6,7)}
        sector=[]
        for k,P in projections.items():
            d=dims[k];L=[U*X[m]for m,U in P.items()]
            C=hstack(L,d)
            R=ground[k]
            if R is not None:C=R*C
            r,lo,nul=exact_rank(C)
            sector.append(dict(key=list(k),dimension=d,rank=r,modular_rank_lower=lo,exact_left_null_dimension=nul))
        supp=[x['key']for x in sector if x['rank']]
        mult=sum(x['rank']for x in sector)
        phys=sum((2*x['key'][0]+1)*x['rank']for x in sector)
        assert phys<=rec['twirled_physical_rank_upper']
        results.append(dict(krylov_dimension=kn,exact_ratio=rec['exact_ratio'],decimal=rec['decimal'],
                            support=supp,sector_count=len(supp),multiplicity_rank=mult,twirled_physical_rank=phys,sectors=sector))
        print('Krylov profile',kn,'ratio',rec['decimal'],'sector count',len(supp),'multiplicity',mult,'physical',phys,'support',supp,flush=True)
    report=dict(source='krylov_defect.json',scope='exact integer N=14 momentum-pi spin-1 reflection-odd Krylov vector; SU2/reflection-twirled, ground-projected local covariance; ranks via exact integer range and checked left-nullspace',results=results)
    if generate:path.write_text(json.dumps(report,indent=2)+'\n')
    else:assert report==old
    print('PASS all structured Krylov support/rank profiles',flush=True)
