"""Semismooth spectral Newton method for full correction matrices.
Every proposal is numeric until group_primal's exact dyadic Gram check succeeds.
The Hessian of 1/2 ||min(Q-mu I,0)||_F^2 is the Loewner divided-difference map.
No coefficient box or hand-picked dictionary is used; damping is numerical only.
"""
from fractions import Fraction as F
import math,json
import numpy as np
from scipy.linalg import eigh,cho_factor,cho_solve
from scipy.sparse.linalg import LinearOperator,cg
from scipy.optimize import minimize

def run_core(out,npz,old,arrays,keys,base,chans,offset,calc,exact_group,target,whitemeta,generate,groups_override=None,iterations=(250,80),scope=None,direct=False,resume_prefix=None):
    core=[(1,-1),(1,1),(2,1)]
    groups=[('unique_core',core),('omit_J0R+1',[k for k in keys if k!=(0,1)])]
    # Only search the unique necessary triple before testing the large group.
    if groups_override is not None:groups=groups_override
    if generate:groups=groups[:1]
    else:groups=[(r['tag'],list(map(tuple,r['group']))) for r in old['trials']]
    rows=[]
    for tag,group in groups:
        # Matrix-free forward and adjoint for *all* active local channels.
        active=np.zeros(offset,bool)
        for k in group:
            for ch in chans[k]:active[ch['sl']]=True
        ids=np.flatnonzero(active)
        nvars=len(ids)
        def expand(y):
            x=np.zeros(offset);x[ids]=y;return x
        def lin(k,y):
            x=expand(y);H=np.zeros_like(base[k]['A'])
            for ch in chans[k]:
                R=float(ch['multiplier'])*ch['A']@x[ch['sl']].reshape(ch['shape'])@ch['B'].T
                H+=R+R.T
            return H
        def adj(k,N,g):
            for ch in chans[k]:
                g[ch['sl']]+=(2*float(ch['multiplier'])*(ch['A'].T@N@ch['B'])).ravel()
        mu=3e-8
        def ev(y,need_hess=False):
            x=expand(y);g=np.zeros(offset);f=0.;mn=1e99;steps=[]
            for k in group:
                e,U=eigh(calc(k,x),check_finite=False);mn=min(mn,float(e[0]));z=np.minimum(e-mu,0)
                N=(U*z)@U.T;adj(k,N,g);f+=float(z@z)/2
                if need_hess:
                    de=e[:,None]-e[None,:];dz=z[:,None]-z[None,:]
                    K=np.divide(dz,de,out=np.zeros_like(de),where=abs(de)>1e-13)
                    K[abs(de)<=1e-13]=np.broadcast_to((e<mu)[:,None],de.shape)[abs(de)<=1e-13]
                    K=(K+K.T)/2
                    steps.append((k,U,K,e,z))
            return f,g[ids],mn,steps
        if generate:
            y=np.zeros(nvars);history=[];best=[-np.inf,None]
            if resume_prefix is not None:
                seedfile=out.parent/(resume_prefix+'_progress.npz')
                factors=out.parent/(resume_prefix+'_factors.npz')
                if seedfile.exists() and factors.exists():
                    with np.load(factors,allow_pickle=False) as oldf:
                        # All local coordinates must be exactly identical.
                        same=all(np.array_equal(arrays[name],oldf[name]) for name in arrays if name.startswith('W'))
                    if same:
                        with np.load(seedfile,allow_pickle=False) as se:
                            y=np.asarray(se['x'],float)[ids]
                        print(tag,'warm seed',resume_prefix,ev(y)[2],flush=True)
            # Warm start by negative-part L-BFGS, equal to existing method but
            # shorter. Preserve the best minimum at every evaluation.
            def fun(y):
                f,g,mn,_=ev(y)
                if mn>best[0]:best[:]=[mn,y.copy()]
                return f,g
            o=minimize(fun,y,method='L-BFGS-B',jac=True,options=dict(maxiter=iterations[0],ftol=1e-20,gtol=1e-12,maxcor=30))
            y=o.x.copy();f,g,mn,_=ev(y)
            history.append(dict(method='LBFGS',iterations=int(o.nit),minimum=float(mn),best=float(best[0]),loss=f,grad=float(np.linalg.norm(g))))
            print(tag,'LBFGS',history[-1],flush=True)
            np.savez_compressed(out.parent/(out.stem+'_progress.npz'),x=expand(best[1]),current=expand(y))
            damp=1e-9 if direct else 1e-6
            for it in range(iterations[1]):
                f,g,mn,steps=ev(y,True)
                if mn>best[0]:best[:]=[mn,y.copy()]
                if best[0]>2e-9:break
                if not steps or np.linalg.norm(g)<1e-13: break
                call=[0]
                def hv(v):
                    a=np.zeros(offset)
                    for k,U,K,e,z in steps:
                        D=U.T@lin(k,v)@U
                        adj(k,U@(K*D)@U.T,a)
                    call[0]+=1
                    return a[ids]+damp*v
                # Numerical damping is in physical-whitened coordinates.
                if direct:
                    # Exact numerical Hessian factorization in the active
                    # spectral-pair row space. The full divided differences
                    # retain the high-eigenspace Schur curvature, unlike
                    # an active-diagonal-only linearized model.
                    mats=[];res=[]
                    for k,U,K,e,z in steps:
                        ii,jj=np.where(np.triu(K)>1e-14)
                        if not len(ii):continue
                        wt=np.sqrt(K[ii,jj]*(1+(ii!=jj)))
                        J=np.zeros((len(ii),offset))
                        for ch in chans[k]:
                            A=U.T@ch['A'];B=U.T@ch['B']
                            J[:,ch['sl']]=(float(ch['multiplier'])*wt[:,None,None]*
                                (A[ii,:,None]*B[jj,None,:]+A[jj,:,None]*B[ii,None,:])).reshape(len(ii),-1)
                        q=np.zeros(len(ii));mask=ii==jj;q[mask]=z[ii[mask]]/wt[mask]
                        mats.append(J[:,ids]);res.append(q)
                    J=np.concatenate(mats);r=np.concatenate(res)
                    # Confirm the signed gradient, not only Hessian diagonal.
                    gg=J.T@r
                    assert np.linalg.norm(gg-g)<=1e-10+1e-8*np.linalg.norm(g)
                    S=J@J.T;S.flat[::len(S)+1]+=damp
                    d=-J.T@cho_solve(cho_factor(S,lower=True,check_finite=False),r,check_finite=False)
                    info=0;call[0]=len(r)
                else:
                    d,info=cg(LinearOperator((nvars,nvars),matvec=hv,dtype=float),-g,rtol=2e-3,atol=0.,maxiter=120)
                dd=float(g@d)
                if not dd<0: d=-g;dd=-float(g@g)
                t=1.
                for j in range(18):
                    yy=y+t*d;ff,gg,mm,_=ev(yy)
                    if mm>best[0]:best[:]=[mm,yy.copy()]
                    if ff<=f+1e-4*t*dd:break
                    t*=.5
                else:
                    damp=min(1e-1,damp*10);continue
                y=yy
                history.append(dict(method='Newton',iteration=it,minimum=float(mm),best=float(best[0]),loss=ff,grad=float(np.linalg.norm(gg)),step=t,damping=damp,hvp=call[0],cg_status=int(info),negative_modes=[int((e<mu).sum()) for k,U,K,e,z in steps]))
                print(tag,'Newton',history[-1],flush=True)
                damp=max(1e-11,damp*(.35 if t>=.5 else 2.))
                # Save candidate throughout bounded search.
                np.savez_compressed(out.parent/(out.stem+'_progress.npz'),x=expand(best[1]),current=expand(y))
                (out.parent/(out.stem+'_trace.json')).write_text(json.dumps(history,indent=2)+'\n')
                if best[0]>2e-9:break
            x=expand(best[1]);v=float(best[0])
            # Final negative-part potential determines a diagnostic dual; it
            # is NOT feasible until all exact affine constraints are repaired.
            f,g,mn,steps=ev(y,True)
            mass=sum(float(-z.sum()) for _,_,_,_,z in steps)
            endpoint=sum(float(np.sum(base[k]['B']*((U*(-z))@U.T))) for k,U,_,_,z in steps)
            gnorm=float(np.linalg.norm(g))
            test= dict(gradient_norm=gnorm,negative_trace=mass,endpoint_weight=endpoint,
                       residual_per_endpoint=gnorm/endpoint if endpoint>0 else None)
            proposal=dict(minimum=v,active_variables=nvars,history=history,numeric_dual_diagnostic=test)
            if v<=2e-9:
                rows.append(dict(tag=tag,group=[list(k) for k in group],status='bounded_search_no_certificate',proposal=proposal));continue
            shift=max(16,min(55,58-math.ceil(math.log2(max(float(np.max(np.abs(x))),1e-20)))))
            xi=np.rint(x*2**shift).astype(np.int64);arrays[tag+'_X']=xi
        else:
            row=next(r for r in old['trials'] if r['tag']==tag);proposal=row['proposal']
            if row['status']!='exact_positive':
                rows.append(row);continue
            shift=row['coeff_shift'];xi=arrays[tag+'_X']
        try:
            checks=exact_group(group,xi,shift,tag)
        except (AssertionError,np.linalg.LinAlgError):
            if not generate:raise
            rows.append(dict(tag=tag,group=[list(k) for k in group],status='rounding_failed_no_certificate',proposal=proposal))
            continue
        rows.append(dict(tag=tag,group=[list(k) for k in group],status='exact_positive',coeff_shift=shift,blocks=checks,proposal=proposal))
        print('PASS Newton exact group',tag,flush=True)
    report=dict(target_delta=str(target),scope=scope or 'common full local correction coefficient matrices, unique necessary triple; no claim about global optimum or physical gap; numerical failure is not exclusion',whitening=whitemeta,trials=rows)
    if generate:
        np.savez_compressed(npz,**arrays);out.write_text(json.dumps(report,indent=2)+'\n')
    else: assert report==old
    print('PASS core Newton record',[(x['tag'],x['status']) for x in rows],flush=True)
