"""Independent-sector primal certificates, a stronger control than pure-dual separation.

All allowed local correction matrices may be chosen independently for each
global block. Such certificates at delta=0.38 do NOT telescope collectively,
but rule out *any rank* dual supported entirely in a single successful block.
Numeric negative-part minimization proposes coefficients; exact integer
factors test strict positivity and representation of each correction.
"""
from fractions import Fraction as F
import numpy as np,math,json
from scipy.linalg import qr,eigh
from scipy.optimize import minimize

TARGET=F(19,50)

def sector_primal(rdir,blocks,T,M0,den0,delta,metric,lefts,rights,generate):
    out=rdir/'sector_independent_primal.json';npz=rdir/'sector_independent_primal_factors.npz'
    old={} if generate else json.loads(out.read_text())
    arrays={} if generate else dict(np.load(npz,allow_pickle=False))
    result=[]
    def prop(A,B):
        ii=np.flatnonzero(B)
        if not len(ii):assert not A.any();return F(0)
        i=int(ii[0]);q=F(int(A.flat[i]),int(B.flat[i]));assert np.array_equal(A*q.denominator,B*q.numerator);return q
    def jchannels(k,n):
        J,eps=k;t=T[k].astype(object);ch=[]
        for j in range(8):
            if not(abs(j-1)<=J<=j+1):continue
            raw={}
            for s,b in blocks[j].items():
                raw[s]={}
                for m,U in b['mults'].items():
                    A=t.T@U[lefts,:].astype(object);R=t.T@U[rights,:].astype(object)
                    assert np.array_equal(R,eps*(1 if s=='E' else -1)*A)
                    raw[s][m]=A
            if not all(any(A.any() for A in raw[s].values()) for s in ('E','O')):continue
            m0=next(m for m in raw['E'] if raw['E'][m].any() and raw['O'][m].any())
            E,O=raw['E'][m0],raw['O'][m0];c=F(0)
            for m in raw['E']:
                a=prop(raw['E'][m],E);b=prop(raw['O'][m],O);assert a==b
                nu=blocks[j]['E']['norm_multiplier'] if m else 1;c+=a*b/nu
            assert c>0
            ch.append((j,m0,c,E,O))
        return ch
    def whiten(A,n,tag,record=None):
        if generate:
            Ap=np.asarray(A,float)/np.sqrt(n[:,None].astype(float));norms=np.linalg.norm(Ap,axis=0)
            ids=np.flatnonzero(norms>0)
            if not len(ids):raise AssertionError('zero factor')
            U,R,pi=qr(Ap[:,ids]/norms[ids],mode='economic',pivoting=True)
            r=int(sum(abs(np.diag(R))>1e-10));piv=ids[pi[:r]].tolist()
            inv=np.linalg.inv(R[:r,:r])/norms[piv,None]
            mx=float(np.max(np.abs(inv)));shift=max(8,min(62,58-math.ceil(math.log2(max(mx,1e-20)))))
            W=np.rint(inv*2**shift).astype(np.int64);arrays[tag]=W
        else:
            piv=record['pivots'];shift=record['shift'];W=arrays[tag]
        assert W.dtype==np.int64 and W.shape==(len(piv),len(piv))
        C=A[:,piv]@W.astype(object)
        Cnum=np.asarray(C,float)/float(2**shift)/np.sqrt(n[:,None].astype(float))
        return C,Cnum,shift,dict(pivots=piv,shift=shift)
    for k in T:
        J,eps=k;tag=f'J{J}R{eps:+d}';n,P,Q,B=metric(k);dim=len(n)
        b=Q-float(TARGET-delta)*B
        channels=[];meta=[];jlist=jchannels(k,n);off=0
        prev=None if generate else next(x for x in old['sectors'] if x['key']==list(k))
        if not generate and prev['status']!='exact_positive':
            result.append(prev);print('skip stored failed proposal',k,flush=True);continue
        for j,m,c,E,O in jlist:
            oldj=None if generate else next(x for x in prev['channels'] if x['j']==j)
            F1,A,s1,p1=whiten(E,n,tag+f'_E{j}',None if generate else oldj['E'])
            F2,D,s2,p2=whiten(O,n,tag+f'_O{j}',None if generate else oldj['O'])
            n1,n2=A.shape[1],D.shape[1];length=n1*n2
            channels.append(dict(j=j,E=F1,O=F2,A=A,B=D,sE=s1,sO=s2,sl=slice(off,off+length),shape=(n1,n2)))
            meta.append(dict(j=j,reference=m,positive_magnetic_scale=str(c),E=p1,O=p2,shape=[n1,n2]))
            off+=length
        def calc(x):
            H=b.copy()
            for ch in channels:
                A,D=ch['A'],ch['B'];X=x[ch['sl']].reshape(ch['shape'])
                R=A@X@D.T;H+=R+R.T
            return (H+H.T)/2
        if generate:
            mu=1e-5;log=[];best=[-1e99,None]
            def fun(x):
                H=calc(x);eig,U=eigh(H,check_finite=False)
                mn=float(eig[0])
                if mn>best[0]:best[:]=[mn,x.copy()]
                en=np.minimum(eig-mu,0.)
                N=(U*en)@U.T
                grad=np.concatenate([(2*ch['A'].T@N@ch['B']).reshape(-1) for ch in channels]) if channels else np.empty(0)
                f=float(en@en)/2
                log.append((mn,f,float(np.linalg.norm(grad))))
                return f,grad
            x=np.zeros(off)
            if off:
                fun(x)
                if not best[0]>mu/2:
                    opt=minimize(fun,x,method='L-BFGS-B',jac=True,options={'maxiter':500,'ftol':1e-19,'gtol':1e-12,'maxcor':20})
                    x=best[1]
                    message=str(opt.message);iterations=int(opt.nit)
                else:message='base already positive';iterations=0;x=best[1]
            else:fun(x);message='no channels';iterations=0
            proposal=dict(base_min=float(eigh(b,subset_by_index=[0,0],eigvals_only=True)[0]),minimum=float(best[0]),
                          evaluations=len(log),iterations=iterations,solver_message=message,last=list(log[-1]),variables=off)
            print('sector independent search',k,'min',best[0],'vars',off,'iters',iterations,flush=True)
            if best[0]<=1e-7:
                # Preserve only the numerical reason; do not infer dual feasibility.
                result.append(dict(key=list(k),status='bounded_search_no_certificate',proposal=proposal,channels=meta));continue
            shift=max(16,min(55,58-math.ceil(math.log2(max(float(np.max(np.abs(x))) if len(x) else 0.,1e-20)))))
            Xnum=np.rint(x*2**shift).astype(np.int64);arrays[tag+'_X']=Xnum
        else:proposal=prev['proposal'];shift=prev['coeff_shift'];Xnum=arrays[tag+'_X']
        assert Xnum.dtype==np.int64 and Xnum.shape==(off,)
        diff=TARGET-delta;d0=math.lcm(den0,12*diff.denominator)
        q0=M0[k]*(d0//den0)-P*int(diff*F(d0,12))
        den=math.lcm(d0,*[2**(ch['sE']+ch['sO']+shift) for ch in channels])
        Qnum=q0*(den//d0)
        for ch in channels:
            X=Xnum[ch['sl']].reshape(ch['shape']).astype(object)
            R=ch['E']@X@ch['O'].T
            Qnum+=(R+R.T)*(den//2**(ch['sE']+ch['sO']+shift))
        assert np.array_equal(Qnum,Qnum.T)
        # Scale raw coordinates by exact powers of two, then a full dyadic
        # Cholesky residual check (never a numeric eigenvalue as proof).
        sh=np.array([(int(a).bit_length()-1)//2 for a in n]);km=int(max(sh));mult=np.array([2**(km-int(s)) for s in sh],object)
        q=Qnum*mult[:,None]*mult[None,:];d1=den*2**(2*km)
        shift0=F(1,10**11);cd=math.lcm(d1,shift0.denominator);S=q*(cd//d1)-np.eye(dim,dtype=object)*int(shift0*cd);sf=2**47
        if generate:
            L=np.linalg.cholesky(np.asarray(S,float)/float(cd));fa=np.rint(L*sf).astype(np.int64);arrays[tag+'_L']=fa
        else:fa=arrays[tag+'_L']
        assert fa.shape==(dim,dim) and fa.dtype==np.int64
        fi=fa.astype(object);r=S*sf**2-(fi@fi.T)*cd
        err=F(max(int(a) for a in np.abs(r).sum(axis=1)),cd*sf**2);assert err<shift0,(k,float(err))
        result.append(dict(key=list(k),status='exact_positive',target_delta=str(TARGET),coeff_shift=shift,proposal=proposal,
                           channels=meta,exact_scaled_margin=str(shift0-err),exact_row_error=str(err)))
        print('PASS independent-sector primal positivity',k,float(shift0-err),flush=True)
    report=dict(target_delta=str(TARGET),scope='sector-specific unrelated correction coefficients, all allowed j channels, not a telescoping global primal, bounds any-rank dual supported entirely in any independently certified sector',sectors=result,success_count=sum(x['status']=='exact_positive' for x in result))
    if generate:
        np.savez_compressed(npz,**arrays);out.write_text(json.dumps(report,indent=2)+'\n')
    else:assert report==old
    print('PASS independent-sector certificates',report['success_count'],'of',len(result),flush=True)
