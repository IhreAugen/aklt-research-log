"""Full real-pure-state dual subspace enumeration, fixed exterior spin one.

Within fixed global J/reflection for real vectors, the j response is an outer product of even
and odd allowed multiplicity factors. It vanishes for every matrix M_j iff
at least one factor is zero. Thus the pure marginal-consistency problem in
that sector is a union of at most 2^3 simultaneous linear kernels. Numeric
generalized eigenvectors propose exact rational dual witnesses; a mixed-state
dual SDP may still be strictly stronger.
"""
from itertools import product
from fractions import Fraction as F
from scipy.linalg import eigh,null_space,solve_triangular
import numpy as np,scipy.sparse as sp,sympy as sy,math,json

def build_bases(C7,local7,g7,rev7local):
    dims=[(15,20),(48,42),(51,54),(45,39),(24,25),(12,9),(3,3),(1,0)]
    loc={w:i for i,w in enumerate(local7)};D=len(local7);zero=np.flatnonzero([sum(w)==0 for w in local7]);zr={local7[i]:k for k,i in enumerate(zero)}
    r0=np.array([zr[local7[i][::-1]] for i in zero]);I=sp.eye(D,dtype=np.int64,format='csr')
    def rn(M):return int(np.abs(M).sum(axis=1).max())
    def pprod(A,B):
        assert rn(A)*rn(B)<2**62
        M=(A@B).tocsr();M.eliminate_zeros();g=int(np.gcd.reduce(np.abs(M.data))) if M.nnz else 1;M.data//=g;return M
    def piv(A,p=100019):
        M=(np.asarray(A,object)%p).astype(np.int64);r=0;out=[]
        for j in range(M.shape[1]):
            z=np.flatnonzero(M[r:,j])
            if not len(z):continue
            i=r+int(z[0]);M[[r,i]]=M[[i,r]];M[r]=M[r]*pow(int(M[r,j]),-1,p)%p
            M[r+1:]=(M[r+1:]-M[r+1:,j,None]*M[r])%p;r+=1;out.append(j)
            if r==M.shape[0]:break
        return out
    arms={}
    for sg in (-1,1):
        rs=[];cs=[]
        for i in zero:
            for a in range(7):
                w=local7[i]
                if -1<=w[a]+sg<=1:
                    z=list(w);z[a]+=sg;rs.append(loc[tuple(z)]);cs.append(int(i))
        arms[sg]=sp.csr_matrix((np.ones(len(rs),np.int64),(rs,cs)),shape=(D,D))
    blocks={}
    for j,(re,ro) in enumerate(dims):
        P=I
        for l in range(8):
            if l!=j:P=pprod(P,C7-l*(l+1)*I)
        assert rn(C7)*rn(P)<2**62 and (C7@P-j*(j+1)*P).nnz==0
        P0=P[zero,:][:,zero].toarray().astype(object)
        factors={}
        for parity,dim,name in [(1,re,'E'),(-1,ro,'O')]:
            M=P0+parity*P0[r0,:]
            if (j,parity)==(0,-1) or (j,parity)==(1,1):
                g=g7[zero,j].astype(object);M=int(g@g)*M-np.outer(g,g@M)
            for i in range(M.shape[1]):
                gg=math.gcd(*map(int,M[:,i]))
                if gg:M[:,i]//=gg
            ps=piv(M);assert len(ps)==dim,(j,parity,len(ps),dim)
            U=np.zeros((D,dim),object);U[zero]=M[:,ps]
            assert np.array_equal(U[rev7local],parity*U) and not(g7.astype(object).T@U).any()
            if not dim:
                factors[name]=dict(mults={0:U.astype(np.int64)},pivots=[],norm_multiplier=0);continue
            assert max(abs(int(x)) for x in U.flat)<2**31
            U=U.astype(np.int64);assert rn(C7)*int(np.abs(U).max())<2**62
            assert np.array_equal(C7@U,j*(j+1)*U)
            mults={0:U};nm=j*(j+1)//2
            if j:
                for sg,R in arms.items():
                    assert rn(R)*int(np.abs(U).max())<2**62
                    W=R@U;assert rn(C7)*int(np.abs(W).max())<2**62
                    assert np.array_equal(C7@W,j*(j+1)*W) and np.array_equal(W[rev7local],parity*W)
                    assert np.array_equal(W.astype(object).T@W.astype(object),nm*U.astype(object).T@U.astype(object))
                    mults[sg]=W
            factors[name]=dict(mults=mults,pivots=ps,norm_multiplier=nm)
        blocks[j]=factors
        print('all-spin basis',j,re,ro,flush=True)
    return blocks

def scan_pure_dual(rdir,M0,den0,T,hs,G,C7,local7,g7,rev7local,lefts,rights,delta,generate,separation=False,ranktwo=False,crossranktwo=False,sectorprimal=False,groupprimal=False,nonaligned=False,paircover=False,ringresponse=False,triplecover=False,massmode=False,rankthree=False,supportrefine=False,energymode=False,corerefine=False,necessary=False,newtoncore=False,rangeexclusion=False,krylovprofile=False,eliminatecore=False,krylovresponses=False,certifycore=False,cancelbound=False,completecore=False,fourcore=False,completefour=False,j3minus=False,masswarm=False,leafscan=None):
    blocks=build_bases(C7,local7,g7,rev7local)
    Pphys=hs[0]+hs[6]
    resultfile=rdir/'all_spin_pure_dual.json'
    factor_cache={}
    def factors(k,j,side):
        key=(k,j,side)
        if key in factor_cache:return factor_cache[key]
        t=T[k];t0=t.astype(object);nm=np.sum(t*t,axis=0,dtype=np.int64).astype(float)
        b=blocks[j][side];U=b['mults'][0];dim=U.shape[1]
        if not dim:return (np.zeros((len(nm),0),object),np.zeros((len(nm),0)))
        _,R=np.linalg.qr(U.astype(float),mode='reduced');inv=np.linalg.inv(R)
        raw=[];num=[]
        for m,A in b['mults'].items():
            B=t0.T@A[lefts,:].astype(object)
            # Include all magnetic contractions, not an assumed reference ratio.
            raw.append(B)
            factor=math.sqrt(b['norm_multiplier']) if m else 1.
            num.append(np.asarray(B,float)@inv/(factor*np.sqrt(nm[:,None])))
        z=(np.concatenate(raw,axis=1),np.concatenate(num,axis=1));factor_cache[key]=z;return z
    def full_constraints(k,choices):
        t=T[k];n=np.sum(t*t,axis=0,dtype=np.int64).astype(float)
        raw=[t.astype(object).T@G.astype(object)];num=[np.asarray(raw[0],float)/np.sqrt(n[:,None])]
        for j,side in choices:
            a,b=factors(k,j,side);raw.append(a);num.append(b)
        A=np.concatenate(raw,axis=1);B=np.concatenate(num,axis=1)
        norms=np.linalg.norm(B,axis=0);good=norms>1e-10
        return A,B[:,good]/norms[good]
    def metric(k):
        t=T[k];n=np.sum(t*t,axis=0,dtype=np.int64)
        P=t.astype(object).T@(Pphys@t).astype(object)
        Q=np.asarray(M0[k],float)/float(den0)/np.sqrt(n[:,None]*n[None,:])
        B=np.asarray(P,float)/12/np.sqrt(n[:,None]*n[None,:])
        return n,P,Q,B
    if cancelbound:
        import sys
        sys.path.insert(0,str(rdir.parent/"2027-01-01-core"))
        from cancellation_bound import run
        run(rdir,blocks,generate)
        return
    if krylovresponses:
        import sys
        sys.path.insert(0,str(rdir.parent/"2027-01-01-core"))
        from krylov_responses import run
        run(rdir,blocks,T,M0,den0,delta,metric,G,lefts,generate)
        return
    if krylovprofile:
        import sys
        sys.path.insert(0,str(rdir.parent/"2027-01-01-core"))
        from krylov_profile import run
        run(rdir,T,G,metric,generate)
        return
    if rangeexclusion:
        import sys
        sys.path.insert(0,str(rdir.parent/"2027-01-01-core"))
        from range_exclusion import run
        run(rdir,blocks,T,G,full_constraints,generate)
        return
    if rankthree:
        from rank_three_core import rank_three_core
        rank_three_core(rdir,blocks,T,M0,den0,delta,metric,G,lefts,rights,generate,necessary=necessary)
        return
    if ringresponse:
        from ring_mixed_response import ring_mixed_response
        ring_mixed_response(rdir,blocks,T,M0,den0,delta,metric,G,lefts,rights,generate)
        return
    if groupprimal:
        from group_primal import group_primal
        group_primal(rdir,blocks,T,M0,den0,delta,metric,lefts,rights,generate,paircover=paircover,triplecover=triplecover,massmode=massmode,supportrefine=supportrefine,energymode=energymode,corerefine=corerefine,newtoncore=newtoncore,eliminatecore=eliminatecore,certifycore=certifycore,completecore=completecore,fourcore=fourcore,completefour=completefour,j3minus=j3minus,masswarm=masswarm,leafscan=leafscan)
        return
    if sectorprimal:
        from sector_primal import sector_primal
        sector_primal(rdir,blocks,T,M0,den0,delta,metric,lefts,rights,generate)
        return
    if crossranktwo:
        from cross_rank_two_dual import scan_cross_rank_two
        scan_cross_rank_two(rdir,blocks,T,M0,den0,delta,metric,G,lefts,rights,generate)
        return
    if ranktwo:
        from rank_two_dual import scan_rank_two
        scan_rank_two(rdir,blocks,T,M0,den0,delta,factors,metric,G,lefts,rights,generate,nonaligned=nonaligned)
        return
    if separation:
        from pure_separation import pure_separation
        pure_separation(rdir,blocks,T,M0,den0,delta,full_constraints,metric,generate)
        return
    if generate:
        cases=[];top=[]
        for k in T:
            J,eps=k;n,P,Q,B=metric(k)
            js=[j for j in range(8) if abs(j-1)<=J<=j+1]
            choices=[['E','O'] if all(blocks[j][s]['mults'][0].shape[1] for s in ['E','O']) else [next(s for s in ['E','O'] if not blocks[j][s]['mults'][0].shape[1])] for j in js]
            for sides in product(*choices):
                ch=list(zip(js,sides));raw,D0=full_constraints(k,ch)
                N=null_space(D0.T,rcond=1e-11)
                if not N.shape[1]:
                    cases.append(dict(key=list(k),choices=ch,null_dimension=0,status='numerically_empty'));continue
                Aq=N.T@Q@N;Bq=N.T@B@N
                try:L=np.linalg.cholesky((Aq+Aq.T)/2)
                except np.linalg.LinAlgError:
                    cases.append(dict(key=list(k),choices=ch,null_dimension=N.shape[1],status='numerical_base_factor_fail'));continue
                V=solve_triangular(L,Bq,lower=True);V=solve_triangular(L,V.T,lower=True).T
                ev,U=eigh((V+V.T)/2,subset_by_index=[len(V)-1,len(V)-1])
                if ev[0]<=1e-15:
                    cases.append(dict(key=list(k),choices=ch,null_dimension=N.shape[1],status='no_numeric_positive_P'));continue
                val=1/float(ev[0]);vec=N@solve_triangular(L.T,U[:,0],lower=False);vec/=np.linalg.norm(vec)
                case=dict(key=list(k),choices=ch,null_dimension=N.shape[1],delta_upper_numeric=float(delta)+val,status='proposal')
                cases.append(case);top.append((val,k,ch,vec/np.sqrt(n.astype(float))))
            print('pure dual sector',k,'cases',len(cases),flush=True)
        assert top
        top.sort(key=lambda x:x[0]);chosen=[]
        # Preserve numerical survey before exact projection, so a failed
        # integer reconstruction is not mistaken for an empty survey.
        (rdir/'all_spin_pure_numeric_scan.json').write_text(json.dumps(dict(cases=cases,first_proposals=[dict(key=list(k),choices=ch,delta_upper_numeric=float(delta)+val) for val,k,ch,_ in top[:10]]),indent=2)+'\n')
        print('pure dual best numerical upper proposals',[(float(delta)+x[0],x[1],x[2]) for x in top[:5]],flush=True)
        for val,k,ch,v in top[:3]:
            raw,_=full_constraints(k,ch)
            # Select modular independent columns, then exact Gram projection.
            mm=(raw%100019).astype(np.int64);r=0;piv=[]
            for j in range(mm.shape[1]):
                z=np.flatnonzero(mm[r:,j])
                if not len(z):continue
                i=r+int(z[0]);mm[[r,i]]=mm[[i,r]];mm[r]=mm[r]*pow(int(mm[r,j]),-1,100019)%100019
                mm[r+1:]=(mm[r+1:]-mm[r+1:,j,None]*mm[r])%100019;r+=1;piv.append(j)
                if r==mm.shape[0]:break
            BM=sy.Matrix(raw[:,piv].tolist());q=sy.Matrix(np.rint(v*2**44).astype(np.int64).tolist())
            if BM.cols:
                gram=BM.T*BM;rhs=BM.T*q
                from sympy.polys.matrices import DomainMatrix
                from sympy import ZZ
                num,den=DomainMatrix.from_Matrix(gram).convert_to(ZZ).solve_den(DomainMatrix.from_Matrix(rhs).convert_to(ZZ))
                sol=num.to_Matrix()/int(den);assert gram*sol==rhs;vq=q-BM*sol
            else:vq=q
            assert sy.Matrix(raw.tolist()).T*vq==sy.zeros(raw.shape[1],1)
            dd=math.lcm(*(int(t.q) for t in vq));vint=[int(t*dd) for t in vq];g=math.gcd(*vint);assert g;vint=[t//g for t in vint]
            chosen.append(dict(key=list(k),choices=ch,v=list(map(str,vint)),delta_upper_numeric=float(delta)+val))
    else:
        prev=json.loads(resultfile.read_text());cases=prev['numerical_cases'];chosen=prev['specs']
    rec=[]
    for case in chosen:
        k=tuple(case['key']);ch=case['choices'];v=np.array(list(map(int,case['v'])),object);t=T[k]
        raw,_=full_constraints(k,ch);assert v.shape==(t.shape[1],) and not(v@raw).any()
        # Check BOTH endpoint contractions using full integer product coordinates.
        w=t.astype(object)@v;assert not(w@G.astype(object)).any()
        for j,side in ch:
            for m,U in blocks[j][side]['mults'].items():
                assert not(w@U[lefts,:].astype(object)).any() and not(w@U[rights,:].astype(object)).any()
        assert {int(j) for j,_ in ch}=={j for j in range(8) if abs(j-1)<=k[0]<=j+1}
        n,P,Q,B=metric(k);norm=int(v@(n.astype(object)*v));assert norm>0
        ray=F(int(v@M0[k]@v),den0*norm)
        weight=F(int(v@P@v),12*norm);assert weight>0
        upper=delta+ray/weight
        rec.append(dict(key=list(k),choices=ch,exact_delta_upper=str(upper),decimal=float(upper),rayleigh=str(ray),weight=str(weight),norm2=str(norm),all_corrections_annihilated=True))
        print('PASS full pure dual witness',k,ch,'physical delta upper',float(upper),flush=True)
    report=dict(specs=chosen,numerical_cases=cases,exact_witnesses=rec,scope='pure fixed J/reflection dual witnesses annihilating complete real spin-scalar reflection-odd seven-site ground-kernel correction family; not mixed dual optimum or actual gap bound')
    if generate:resultfile.write_text(json.dumps(report,indent=2)+'\n')
    else:assert report==prev
    print('PASS full-family pure subspace dual exact witness subset',flush=True)
