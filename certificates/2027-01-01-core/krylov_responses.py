"""Exact channel responses and rigidity under proportional sector reweighting.
Uses the structured integer Krylov vectors; no rounding of reduced states.
A full support-minus-one rank of channel response columns proves that the
only cancellation-preserving proportional reweights are common scaling.
"""
from fractions import Fraction as F
import math,json
from itertools import product
import numpy as np,scipy.sparse as sp
from flint import fmpz_mat,fmpq_mat
from range_exclusion import fl,rank_mod
from krylov_defect import make_model,maxabs,quad
from krylov_profile import hstack

def arr(C):return np.array([[int(C[i,j])for j in range(C.ncols())]for i in range(C.nrows())],object)
def prop(A,B):
    ix=np.flatnonzero(B)
    if not len(ix):assert not A.any();return F(0)
    i=int(ix[0]);q=F(int(A.flat[i]),int(B.flat[i]))
    assert np.array_equal(A*q.denominator,B*q.numerator);return q

def run(rdir,blocks,T,M0,den0,delta,metric,G,lefts,generate):
    data_dir=rdir.parent/'2027-01-01-core';path=data_dir/'krylov_responses.json'
    cbound=json.loads((data_dir/'cancellation_bound.json').read_text());response_floor=F(cbound['response_over_endpoint_weight_lower'])
    source=json.loads((data_dir/'krylov_defect.json').read_text())
    ks=[1,3,5,6,7,9]
    if not generate:old=json.loads(path.read_text());ks=[x['krylov_dimension']for x in old['results']]
    ids,lookup,H,_,_,v,orbit=make_model(14);V=[v];rowsum=int(np.abs(H).sum(axis=1).max())
    for f in source['factors'][:max(ks)-1]:
        assert maxabs(V[-1])*rowsum<2**62
        x=H@V[-1];assert int(np.gcd.reduce(np.abs(x)))==f
        x//=f;assert np.array_equal(x[orbit],-x);V.append(x)
    ws={n:list(product((1,0,-1),repeat=n))for n in (8,6)}
    by={n:{m:[i for i,w in enumerate(ws[n])if sum(w)==m]for m in range(-n,n+1)}for n in (8,6)}
    arms={}
    for sg in (-1,1):
        for a in range(6):
            m=sg*a;src=[ws[8][i]for i in by[8][m]];tar={ws[8][i]:k for k,i in enumerate(by[8][m+sg])};rr=[];cc=[]
            for i,w in enumerate(src):
                for b in range(8):
                    if -1<=w[b]+sg<=1:
                        z=list(w);z[b]+=sg;rr.append(tar[tuple(z)]);cc.append(i)
            arms[m,sg]=sp.csr_matrix((np.ones(len(rr),np.int64),(rr,cc)),shape=(len(tar),len(src)))
    shapes={j:(b['E']['mults'][0].shape[1],b['O']['mults'][0].shape[1])for j,b in blocks.items() if all(b[s]['mults'][0].shape[1]for s in ('E','O'))}
    pdata={}
    for k,t in T.items():
        J,eps=k;n,P,Q,B=metric(k);d=t.shape[1];L=math.lcm(*map(int,n));h=np.array([L//int(x)for x in n],object)
        proj={0:(fl(t.T),1)}
        for sg in (-1,1):
            U=t.copy();rj=1
            for a in range(min(J,6)):
                m=sg*a;U=arms[m,sg]@U;rj*= (J*(J+1)-a*(a+1))//2
                assert all(int(x)==int(y)*rj for x,y in zip(np.sum(U.astype(object)**2,axis=0),n))
                proj[m+sg]=(fl(U.T),rj)
        g=t.astype(object).T@G.astype(object);gg=[g[:,i]for i in range(g.shape[1])if g[:,i].any()];R=None;gd=1
        if gg:
            v0=gg[0];assert all(not(np.outer(v0,w)-np.outer(w,v0)).any()for w in gg)
            z=h*v0;gd=int(v0@z);R=fl(np.eye(d,dtype=object)*gd-np.outer(v0,z))
        ch=[]
        for j in shapes:
            if not(abs(j-1)<=J<=j+1):continue
            raw={s:{m:t.astype(object).T@U[lefts,:].astype(object)for m,U in blocks[j][s]['mults'].items()}for s in ('E','O')}
            if not all(any(A.any()for A in raw[s].values())for s in ('E','O')):continue
            m0=next(m for m in raw['E']if raw['E'][m].any() and raw['O'][m].any())
            E,O=raw['E'][m0],raw['O'][m0];c=F(0)
            for m in raw['E']:
                a=prop(raw['E'][m],E);b=prop(raw['O'][m],O);assert a==b
                c+=a*b/(blocks[j]['E']['norm_multiplier']if m else 1)
            assert c>0
            ch.append((j,fl(E.T),fl(O),c))
        pdata[k]=dict(proj=proj,R=R,gd=gd,n=n,P=P,M=M0[k],L=L,h=h,ch=ch,d=d)
    results=[]
    # Physical (rather than raw-coordinate) norm of the J2+ responses.
    # Cache exact local Gram inverses; all denominator scales are retained.
    gram_inv={}
    for j in (1,2,3):
        E=fl(blocks[j]['E']['mults'][0]);O=fl(blocks[j]['O']['mults'][0])
        gram_inv[j]=(fmpq_mat(E.transpose()*E).inv(),fmpq_mat(O.transpose()*O).inv())
    for kn in ks:
        rec=next(x for x in source['results']if x['krylov_dimension']==kn);c=list(map(int,rec['coefficient']))
        vv=np.zeros(len(ids),object)
        for a,x in zip(c,V):vv+=a*x.astype(object)
        assert np.array_equal(vv[orbit],-vv)
        wf=np.zeros(3**14,object);wf[ids]=vv;wf=wf.reshape(3**8,3**6)
        X={m:fl(wf[np.ix_(by[8][m],by[6][-m])])for m in range(-6,7)}
        store={};Qsum=F(0);Psum=F(0);sector=[]
        for k,dat in pdata.items():
            d=dat['d'];proj=dat['proj'];sd=math.lcm(*[r for _,r in proj.values()])
            S=fmpz_mat(d,d)
            for m,(U,rm)in proj.items():
                C=U*X[m]
                S+=(C*C.transpose())*(sd//rm)
            if dat['R'] is not None:S=dat['R']*S*dat['R'].transpose();sd*=dat['gd']**2
            if S.is_zero():continue
            a=arr(S);h=dat['h'];sx=a*h[:,None]*h[None,:];L=dat['L'];den=sd*L*L
            q=F(int(np.sum(sx*dat['M'])),den*den0)
            p=F(int(np.sum(sx*dat['P'])),den*12);assert p>=0
            Qsum+=q;Psum+=p
            # channel j in exact rational coordinates; factor -4 common.
            C=fl(sx);entry={}
            for j,E,O,c0 in dat['ch']:
                M=arr(E*C*O)*c0.numerator;md=den*c0.denominator
                entry[j]=(M,md)
            store[k]=entry
            sector.append(dict(key=list(k),weighted_P=str(p),weighted_q_base=str(q),
                               nonzero_channels=[j for j,(a,_)in entry.items()if a.any()]))
        assert Psum>0
        bound=delta+Qsum/Psum;assert bound==F(rec['exact_ratio']),(kn,bound,rec['exact_ratio'])
        # Compare actual witness to our universal lower bound using an
        # entirely different exact calculation of the dual Frobenius norm.
        normsq=F(0);per=[]
        for j,(M,md) in store.get((2,1),{}).items():
            GI,HI=gram_inv[j];Z=fmpq_mat(fl(M))
            mat=GI*Z*HI*Z.transpose()
            trace=sum(F(str(mat[i,i]))for i in range(mat.nrows()))
            ans=16*trace/(md*md*Psum*Psum);assert ans>=0
            per.append(dict(j=j,squared_response_over_weight=str(ans)))
            normsq+=ans
        if bound<=F(cbound['assumed_dual_quotient_upper']):
            assert normsq>response_floor*response_floor
        normrec=dict(per_channel=per,physical_response_over_weight_squared=str(normsq),decimal=math.sqrt(float(normsq)),qualifies_for_universal_bound=bound<=F(cbound['assumed_dual_quotient_upper']))
        print('response norm J2+',kn,normrec['decimal'],flush=True)
        supp=list(store);n=len(supp);parts=[];jstats=[]
        # Each channel gets a common exact denominator before concatenating.
        # Row rescaling by this denominator preserves the rank, and imposes
        # exact cancellation in the original rational coordinates.
        for j,sh in shapes.items():
            dd=math.lcm(*[store[k].get(j,(None,1))[1]for k in supp])
            M=np.zeros((sh[0]*sh[1],n),object)
            for i,k in enumerate(supp):
                if j in store[k]:
                    a,d=store[k][j];M[:,i]=a.ravel()*(dd//d)
            assert not M.sum(axis=1).any(),(kn,j)
            # Primitive row scaling reduces arbitrary common integer factors.
            for i in range(M.shape[0]):
                g=math.gcd(*map(int,M[i]))
                if g:M[i]//=g
            parts.append((j,M))
            lower=max(rank_mod(M,p)for p in (100019,100043,100049))
            r=fl(M).rank();assert lower<=r<=n-1
            jstats.append(dict(j=j,rank=r,rank_mod_lower=lower,nonzero_sectors=[list(k)for i,k in enumerate(supp)if M[:,i].any()]))
        A=np.concatenate([M for _,M in parts],axis=0);assert not A.sum(axis=1).any()
        rr=fl(A).rank();lo=max(rank_mod(A,p)for p in (100019,100043,100049))
        assert lo<=rr<=n-1
        # Minimal channel subsets (on this witness) that already imply
        # all proportional weights must coincide.
        from itertools import combinations
        active=[(j,M)for j,M in parts if M.any()]
        minimal=[]
        for s in range(1,len(active)+1):
            for co in combinations(active,s):
                mat=np.concatenate([M for _,M in co],axis=0)
                rk=max(rank_mod(mat,p)for p in (100019,100043,100049))
                if rk==n-1:minimal.append([j for j,_ in co])
            if minimal:break
        # For the one-dimensional response case, solve the entire nonnegative
        # proportional-weight cone: its extreme rays are single zero-response
        # columns or pairs of opposite signs. This is an exact closed control,
        # unlike the general low-rank variational search.
        rankone=None
        if rr==1:
            row=next(a for a in A if a.any())
            rays=[]
            def add(w):
                assert not(A@np.array(w,object)).any()
                q=sum((int(a)*F(x['weighted_q_base'])for a,x in zip(w,sector)),F(0))
                p=sum((int(a)*F(x['weighted_P'])for a,x in zip(w,sector)),F(0))
                if p<=0:
                    assert q>0
                    rays.append(dict(weights=list(map(str,w)),support=[list(t)for t,a in zip(supp,w)if a],status='zero_P_positive_numerator'))
                else:
                    z=delta+q/p
                    rays.append(dict(weights=list(map(str,w)),support=[list(t)for t,a in zip(supp,w)if a],ratio=str(z),decimal=float(z),status='exact_ray'))
            for i in range(n):
                if row[i]==0:
                    w=[0]*n;w[i]=1;add(w)
                for j in range(i+1,n):
                    if row[i]*row[j]<0:
                        w=[0]*n;w[i]=abs(int(row[j]));w[j]=abs(int(row[i]));g=math.gcd(w[i],w[j]);w[i]//=g;w[j]//=g;add(w)
            best=min((x for x in rays if x['status']=='exact_ray'),key=lambda x:F(x['ratio']))
            rankone=dict(balance_row=list(map(str,row)),all_extreme_rays=rays,best=best)
            print('exact rank-one proportional optimum',kn,best['decimal'],best['support'],flush=True)
        results.append(dict(krylov_dimension=kn,exact_ratio=str(bound),decimal=float(bound),sector_count=n,
                           sector_data=sector,channel_ranks=jstats,full_response_rank=rr,
                           full_rank_mod_lower=lo,response_nullity=n-rr,
                           minimal_channel_sets_modular_full_rank=minimal,rigid_proportional_weights=(rr==n-1),
                           exact_rankone_reweight_optimum=rankone,exact_response_norm_audit=normrec))
        print('response',kn,'sectors',n,'rank',rr,'nullity',n-rr,'minimal channel sets',minimal,flush=True)
    report=dict(scope='exact unnormalized ring density spin/reflection twirl, ground-projected; all local j cancellation exact, ratio independently contracted. Rank rigidity applies only to sector-proportional scaling of this selected witness, not arbitrary sector density matrices.',results=results)
    if generate:path.write_text(json.dumps(report,indent=2)+'\n')
    else:assert report==old
    print('PASS exact structured response coordinates, independent ratio, cancellation, and rigidity',flush=True)
