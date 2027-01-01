"""Exact pricing of neighbouring total-spin channels against the pure j=1 annihilator."""
import numpy as np,scipy.sparse as sp,math,json
from fractions import Fraction as F
from fusion_multiplicity import rank_mod

def price_channels(rdir,T,C7,local7,g7,rev7local,lefts,rights,rev,generate):
    witness=json.loads((rdir/'pure_annihilator.json').read_text());spec=witness['spec']
    k=tuple(spec['key']);assert k==(1,-1) and spec['side']=='O'
    v0=np.array(list(map(int,spec['v'])),object);v=T[k].astype(object)@v0;N=int(v@v);assert N>0 and np.array_equal(v[rev],-v)
    loc={w:i for i,w in enumerate(local7)};D=len(local7);zero=np.flatnonzero([sum(w)==0 for w in local7])
    zr={local7[i]:j for j,i in enumerate(zero)};zr0=np.array([zr[local7[i][::-1]] for i in zero])
    I=sp.eye(D,dtype=np.int64,format='csr')
    def rownorm(M):return int(np.abs(M).sum(axis=1).max())
    def primitive(M):
        d=int(np.gcd.reduce(np.abs(M.data))) if M.nnz else 1
        M=M.copy();M.data//=d;return M
    def compose(A,B):
        assert rownorm(A)*rownorm(B)<2**62
        M=(A@B).tocsr();M.eliminate_zeros();return primitive(M)
    def pivots(M,r):
        a=(M%100019).astype(np.int64);rr=0;ps=[]
        for j in range(a.shape[1]):
            q=np.flatnonzero(a[rr:,j])
            if not len(q):continue
            i=rr+int(q[0]);a[[rr,i]]=a[[i,rr]];a[rr]=a[rr]*pow(int(a[rr,j]),-1,100019)%100019
            a[rr+1:]=(a[rr+1:]-a[rr+1:,j,None]*a[rr])%100019;ps.append(j);rr+=1
            if rr==a.shape[0]:break
        assert rr==r;return ps
    output=rdir/'channel_price.json';fs=rdir/'channel_price_congruence.npz'
    saved={} if generate else json.loads(output.read_text());factors={} if generate else dict(np.load(fs,allow_pickle=False))
    rec=[];channels={}
    for j,dimlook in [(0,(15,20)),(2,(51,54))]:
        P=I
        for l in range(8):
            if l!=j:P=compose(P,C7-l*(l+1)*I)
        assert rownorm(C7)*rownorm(P)<2**62
        assert (C7@P-j*(j+1)*P).nnz==0
        P0=P[zero,:][:,zero].toarray().astype(object)
        Bs=[]
        for parity,want in zip((1,-1),dimlook):
            M=P0+parity*P0[zr0,:]
            if j==0 and parity==-1:
                g=g7[zero,0].astype(object);M=int(g@g)*M-np.outer(g,g@M)
            for i in range(M.shape[1]):
                gg=math.gcd(*map(int,M[:,i]))
                if gg:M[:,i]//=gg
            ps=pivots(M,want);U=np.zeros((D,want),object);U[zero]=M[:,ps]
            assert np.array_equal(U[rev7local],parity*U) and not (g7.astype(object).T@U).any()
            assert max(abs(int(x)) for x in U.flat)<2**31
            U=U.astype(np.int64);assert rownorm(C7)*int(np.abs(U).max())<2**62
            assert np.array_equal(C7@U,j*(j+1)*U)
            terms={0:U}
            if j==2:
                for sg in (-1,1):
                    r=[];c=[]
                    for i in zero:
                        w=local7[i]
                        for a in range(7):
                            if -1<=w[a]+sg<=1:
                                z=list(w);z[a]+=sg;r.append(loc[tuple(z)]);c.append(int(i))
                    R=sp.csr_matrix((np.ones(len(r),np.int64),(r,c)),shape=(D,D))
                    assert rownorm(R)*int(np.abs(U).max())<2**62
                    W=R@U;assert rownorm(C7)*int(np.abs(W).max())<2**62
                    assert np.array_equal(W[rev7local],parity*W) and np.array_equal(C7@W,6*W)
                    assert np.array_equal(W.astype(object).T@W.astype(object),3*U.astype(object).T@U.astype(object))
                    terms[sg]=W
            Bs.append((ps,terms))
        E,O=(x[1] for x in Bs);ms=list(E);scale=3 if j==2 else 1
        A=np.zeros(dimlook,object);check=np.zeros(dimlook,object)
        for m in ms:
            ex=v@E[m][lefts,:].astype(object);ox=v@O[m][lefts,:].astype(object)
            er=v@E[m][rights,:].astype(object);orr=v@O[m][rights,:].astype(object)
            assert np.array_equal(er,-ex) and np.array_equal(orr,ox)
            fn=scale if m==0 else 1
            A+=-4*fn*np.outer(ex,ox)
            check+=2*fn*(np.outer(er,orr)-np.outer(ex,ox))
        assert np.array_equal(A,check) and A.any()
        # Pure state and multiplicity-free coupling: exact rank-one identity.
        ii,jj=next((i,b) for i in range(dimlook[0]) for b in range(dimlook[1]) if A[i,b])
        assert np.array_equal(A*A[ii,jj],np.outer(A[:,jj],A[ii,:])) and rank_mod(A)==1
        common=scale*N;ge=E[0].astype(object).T@E[0].astype(object);go=O[0].astype(object).T@O[0].astype(object)
        _,re=np.linalg.qr(E[0].astype(float));_,ro=np.linalg.qr(O[0].astype(float));ire=np.linalg.inv(re);iro=np.linalg.inv(ro)
        G=ire.T@(np.asarray(A,float)/float(common))@iro;us,sv,vt=np.linalg.svd(G,full_matrices=False)
        tag=f'j{j}'
        if generate:
            def rnd(v):return np.rint(v/np.max(np.abs(v))*10**9).astype(np.int64).tolist()
            ue=rnd(ire@us[:,0]);vo=rnd(iro@vt[0]);upper=F(math.ceil(float(sv[0])*1.00001*10**12),10**12)
            # Exact upper price by positivity of 2x2 Gram block.
            Bw=np.block([[float(upper)*np.eye(dimlook[0]),G],[G.T,float(upper)*np.eye(dimlook[1])]])
            _,U=np.linalg.eigh(Bw);Q=np.block([[ire,np.zeros(dimlook)],[np.zeros(dimlook[::-1]),iro]])@U
            Q=np.rint(Q/np.max(np.abs(Q))*2**50).astype(np.int64);factors[tag]=Q
        else:
            old=next(x for x in saved['channels'] if x['j']==j);ue,vo=old['even'],old['odd'];upper=F(old['sigma_upper']);Q=factors[tag]
        cd=math.lcm(upper.denominator,common)
        block=np.block([[ge*int(upper*cd),A*(cd//common)],[A.T*(cd//common),go*int(upper*cd)]])
        q=Q.astype(object);M=q.T@block@q
        marg=min(int(2*a-b) for a,b in zip(np.diag(M),np.abs(M).sum(axis=1)));assert marg>0
        u=np.array(ue,object);o=np.array(vo,object);ne=int(u@ge@u);no=int(o@go@o);dn=math.isqrt(ne*no);dn+=dn**2<ne*no;dn*=2
        price=F(int(u@A@o),common*dn)
        if price<0:o=-o;vo=[-x for x in vo];price=-price
        assert F(9999,10000)<price/(upper/2)<=1
        row=dict(j=j,dimensions=list(dimlook),basis_pivots=[x[0] for x in Bs],exact_rank=1,even=ue,odd=vo,normalization=str(dn),norm_even2=str(ne),norm_odd2=str(no),
                 exact_price=str(price),sigma_upper=str(upper),exact_upper_congruence_margin=str(marg),price_decimal=float(price),fraction_of_upper=float(price/(upper/2)))
        rec.append(row);channels[j]=(E,O,row)
        print('PASS adjacent-channel rank-one price',j,float(price),'fraction upper',row['fraction_of_upper'],flush=True)
    report=dict(witness='pure_annihilator.json',j1_response_exactly_zero=True,j3_and_above_forbidden_by_coupling=True,channels=rec)
    if generate:np.savez_compressed(fs,**factors);output.write_text(json.dumps(report,indent=2)+'\n')
    else:assert report==saved
    print('PASS exact adjacent-channel escape pricing (not yet full feasibility)',flush=True)
    return channels
