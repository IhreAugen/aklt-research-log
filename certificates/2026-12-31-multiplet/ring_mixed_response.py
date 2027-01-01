"""Exact spin/reflection-twirled sector support and local channel responses
of the archived Dec24 integer 14-site ring mixed dual.

Reconstruct every magnetic slice; compressed M=0 spin multiplicity data
includes the sum over *all* magnetic levels. No discarded small weights.
Ground projection is exact and all channel matrix responses must cancel.
"""
from fractions import Fraction as F
from itertools import product
import numpy as np, scipy.sparse as sp, math,json

def mm(A,B):
    # exact integer multiplication, int64 only with a verified uniform bound
    a=int(np.max(np.abs(A))) if A.size else 0;b=int(np.max(np.abs(B))) if B.size else 0
    if a<2**62 and b<2**62 and A.shape[1]*a*b<2**62:
        return (np.asarray(A,np.int64)@np.asarray(B,np.int64)).astype(object)
    return A.astype(object)@B.astype(object)

def rank_mod(A,p=100019):
    B=(np.asarray(A,object)%p).astype(np.int64);r=0
    for j in range(B.shape[1]):
        hit=np.flatnonzero(B[r:,j])
        if not len(hit):continue
        i=r+int(hit[0]);B[[r,i]]=B[[i,r]];B[r]=B[r]*pow(int(B[r,j]),-1,p)%p
        B[r+1:]=(B[r+1:]-B[r+1:,j,None]*B[r])%p
        r+=1
        if r==B.shape[0]:break
    return r

def add_rational(A,d,B,e):
    f=math.lcm(d,e);return A*(f//d)+B*(f//e),f

def ring_mixed_response(rdir,blocks,T,M0,den0,delta,metric,G,lefts,rights,generate):
    out=rdir/'ring_mixed_response.json'
    vecfile=rdir.parent/'2026-12-24-dual-profile/vector.json'
    vals=json.loads(vecfile.read_text())
    N=14;dim=3**N;arr=np.zeros(dim,dtype=np.int64);seen=np.zeros(dim,bool)
    ids=np.arange(dim,dtype=np.int32);ts=ids.copy();sums=np.zeros(dim,np.uint8)
    for _ in range(N):sums+=(ts%3).astype(np.uint8);ts//=3
    ct=0
    for i0 in ids[sums==N]:
        i=int(i0)
        if seen[i]:continue
        orbit=[];j=i
        while True:
            orbit.append(j);j=j//3+(j%3)*3**(N-1)
            if j==i:break
        seen[orbit]=True
        if len(orbit)%2==0:
            arr[orbit]=np.array([vals[ct]*(-1)**k for k in range(len(orbit))],np.int64);ct+=1
    assert ct==len(vals)
    S=sum(int(x)**2 for x in arr[arr!=0]);assert S==99999989206224 and S<2**62
    assert np.array_equal(arr.reshape(-1,3).T.ravel(),-arr)
    ws={n:list(product((1,0,-1),repeat=n)) for n in (8,6)}
    by={n:{m:[i for i,w in enumerate(ws[n]) if sum(w)==m] for m in range(-n,n+1)} for n in (8,6)}
    wave=arr.reshape(3**8,3**6)
    X={m:wave[np.ix_(by[8][m],by[6][-m])] for m in range(-6,7)}
    assert sum(int((a*a).sum()) for a in X.values())==S
    arms={}
    for sg in (-1,1):
        for a in range(6):
            m=sg*a;src=[ws[8][i] for i in by[8][m]];tar={ws[8][i]:k for k,i in enumerate(by[8][m+sg])}
            r=[];c=[]
            for i,w in enumerate(src):
                for b in range(8):
                    if -1<=w[b]+sg<=1:
                        z=list(w);z[b]+=sg;r.append(tar[tuple(z)]);c.append(i)
            arms[m,sg]=sp.csr_matrix((np.ones(len(r),np.int64),(r,c)),shape=(len(tar),len(src)))
    for m in range(-6,7):assert sum(t.shape[1] for k,t in T.items() if k[0]>=abs(m))==len(by[8][m])
    sector=[];channels={j:(np.zeros((blocks[j]['E']['mults'][0].shape[1],blocks[j]['O']['mults'][0].shape[1]),object),1) for j in range(8)}
    masses=F(0);pgmass=F(0);Qsum=F(0);Psum=F(0)
    gain_by_j={j:[] for j in range(8)}
    def prop(A,B):
        idx=np.flatnonzero(B)
        if not len(idx):assert not A.any();return F(0)
        i=int(idx[0]);q=F(int(A.flat[i]),int(B.flat[i]));assert np.array_equal(A*q.denominator,B*q.numerator);return q
    for k,t in T.items():
        J,eps=k;n,P,Q0,B0=metric(k);d=t.shape[1];sn=np.zeros((d,d),object);sd=1
        for sg in (-1,1):
            U=t.copy();rj=1
            for a in range(min(J,6)+1):
                m=sg*a
                if a or sg==1:
                    C=mm(U.T,X[m]);R=mm(C,C.T)
                    sn,sd=add_rational(sn,sd,R,rj)
                if a<min(J,6):
                    A=arms[m,sg];assert int(np.max(np.abs(U)))*int(np.max(np.asarray(A.sum(axis=1))))<2**62
                    U=A@U
                    rj*= (J*(J+1)-a*(a+1))//2
                    # Exact ladder norm relation, independent of the inner
                    # products being used later. Squares use Python integers.
                    norms=np.sum(U.astype(object)**2,axis=0)
                    assert all(int(x)==int(y)*rj for x,y in zip(norms,n))
                    assert rj>0
        # The normalized orthogonal M=0 basis is T / sqrt(n); sn/sd
        # carries the contractions in the raw dual coordinates T^T X.
        tr=sum(F(int(sn[i,i]),sd*int(n[i])*S) for i in range(d));masses+=tr
        L=math.lcm(*map(int,n));h=np.array([L//int(x) for x in n],object)
        g=t.astype(object).T@G.astype(object)
        gg=[g[:,i] for i in range(g.shape[1]) if g[:,i].any()]
        pg=F(0);rd=sd;snx=sn
        if gg:
            v=gg[0];assert all(not np.any(np.outer(v,w)-np.outer(w,v)) for w in gg)
            z=h*v;D=int(v@z);assert D>0
            R=np.eye(d,dtype=object)*D-np.outer(v,z)
            snx=mm(mm(R,sn),R.T);rd=sd*D*D
            pg=tr-sum(F(int(snx[i,i]),rd*int(n[i])*S) for i in range(d));assert pg>=0
        mass=tr-pg;pgmass+=pg;assert mass>=0
        # Exact weighted trace of Q0 and endpoint energy P, after ground projection.
        sx=snx*h[:,None]*h[None,:]
        q=F(int(np.sum(sx*M0[k])),rd*L*L*den0*S)
        p=F(int(np.sum(sx*P)),rd*L*L*12*S)
        Qsum+=q;Psum+=p
        rr=rank_mod(snx);assert (rr==0)==(not snx.any()) or rr==0
        row=dict(key=list(k),dimension=d,rank_lower_mod100019=rr,rank_upper=d-(1 if gg else 0),total_mass=str(tr),ground_mass=str(pg),excited_mass=str(mass),mass_decimal=float(mass),normalized_q0=str(q),normalized_weight=str(p),channel_response=[])
        if not snx.any():row['rank_upper']=0
        for j,fac in blocks.items():
            if not(abs(j-1)<=J<=j+1) or not all(fac[s]['mults'][0].shape[1] for s in ('E','O')):continue
            raw={}
            for s,b in fac.items():
                raw[s]={m:t.astype(object).T@U[lefts,:].astype(object) for m,U in b['mults'].items()}
            if not all(any(A.any() for A in raw[s].values()) for s in ('E','O')):continue
            m0=next(m for m in raw['E'] if raw['E'][m].any() and raw['O'][m].any())
            E,O=raw['E'][m0],raw['O'][m0];c=F(0)
            for m in raw['E']:
                a=prop(raw['E'][m],E);b=prop(raw['O'][m],O);assert a==b
                nu=fac['E']['norm_multiplier'] if m else 1;c+=a*b/nu
            # D(Y) response = -4 times this cross-matrix (common factor
            # follows from D=right-left and Hermitian cross parity).
            mat=mm(mm(E.T,sx),O)*c.numerator;md=rd*L*L*S*c.denominator
            A0,d0=channels[j];channels[j]=add_rational(A0,d0,mat,md)
            # Physical Frobenius norm, for interpretation only: convert
            # from the original nonorthogonal local multiplicity bases.
            _,Re=np.linalg.qr(fac['E']['mults'][0].astype(float),mode='reduced')
            _,Ro=np.linalg.qr(fac['O']['mults'][0].astype(float),mode='reduced')
            # Avoid float overflow of large exact numerators.
            Bf=np.array([[float(F(int(x),md)) for x in rr0] for rr0 in mat])
            Bf=np.linalg.solve(Re.T,Bf)@np.linalg.inv(Ro)
            fn=float(4*np.linalg.norm(Bf,'fro'))
            row['channel_response'].append(dict(j=j,frobenius_physical_numeric=fn,rank_lower_mod100019=rank_mod(mat)))
            gain_by_j[j].append((fn,k))
        sector.append(row)
        print('ring mixed block',k,'mass',float(mass),'rank lower',rr,'of',row['rank_upper'],flush=True)
    assert masses==1 and pgmass>=0 and Psum>0
    assert all(not M.any() for M,d in channels.values())
    bound=delta+Qsum/Psum
    ref=F(441311862167932-120559768,6*210074218513656);assert bound==ref,(bound,ref)
    assert sum(F(x['excited_mass']) for x in sector)==1-pgmass
    channel_summary=[dict(j=j,physical_norm_sum_numeric=sum(x[0] for x in arr0),top_blocks=[dict(key=list(k),norm=fn) for fn,k in sorted(arr0,reverse=True)[:3]],exact_total_response_zero=True) for j,arr0 in gain_by_j.items()]
    report=dict(source='2026-12-24-dual-profile/vector.json',norm2=S,exact_total_mass=str(masses),ground_mass=str(pgmass),
                total_excited_mass=str(1-pgmass),physical_weight=str(Psum),normalized_q0=str(Qsum),exact_delta_upper=str(bound),decimal=float(bound),sectors=sector,channels=channel_summary,
                scope='full 14-ring reduced state, SU(2)/reflection twirled and ground projected; all magnetic levels; modular rank lower bounds, numeric physical norms only')
    if generate:out.write_text(json.dumps(report,indent=2)+'\n')
    else:
        old=json.loads(out.read_text())
        # Numeric display norms are not proof; compare all exact fields.
        for r in (report,old):
            for x in r['sectors']:
                for y in x['channel_response']:del y['frobenius_physical_numeric']
            for x in r['channels']:del x['physical_norm_sum_numeric'];del x['top_blocks']
        assert report==old
    print('PASS exact ring sector masses/ground removal and every channel matrix cancellation',float(bound),flush=True)
