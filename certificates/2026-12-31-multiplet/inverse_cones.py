"""Rank-one proposals guided by inverse quadratic cones rather than Rayleigh slopes.

Floating searches construct candidates only. The calling exact checker accepts
the selected rational correction only after all 17 PSD blocks pass.
"""
from itertools import product
from fractions import Fraction as F
import json, numpy as np
from scipy.linalg import eigh
from scipy.optimize import minimize, minimize_scalar

def cone_candidate(candidate,rdir,T,Pexact,lowkeys,low_slices,cg,base,ire,iro,director,generate,tau=1e-8,filename='inverse_cone_candidate.json'):
    fp=rdir/filename;gate=max(2e-8,1.05*tau)
    if not generate:
        rec=json.loads(fp.read_text())
        if rec.get('minimum',0.)<gate:return None
        return dict(candidate,selected='inverse_cone_rank_one',minimum=rec['minimum'],selected_directions=[rec['direction']],coefficients=[rec['coefficient']])
    active=[];Z={};ps={}
    for k in lowkeys:
        dim=base[k].shape[0];ev,U=eigh(base[k]-tau*np.eye(dim))
        if ev[0]<0:active.append(k)
        assert sum(ev<0)<=1
        Ai=(U/ev[None,:])@U.T
        m,gamma=cg[k[0]];sl=low_slices[k]
        n=np.sum(T[k]*T[k],axis=0,dtype=np.int64).astype(float)
        E0=np.asarray(Pexact['L','E',m][sl],float)@ire/np.sqrt(n[:,None])
        O0=np.asarray(Pexact['L','O',m][sl],float)@iro/np.sqrt(n[:,None])
        ps[k]=(E0,O0,gamma)
        Z[k]=(E0.T@Ai@E0,O0.T@Ai@O0,E0.T@Ai@O0)
    assert len(active)==4
    def candidates(side):
        B=[];a=[];stats=[];sol=[]
        for k in active:
            ev,U=eigh(Z[k][side])
            if ev[0]>=0:
                return [],[dict(accepted=False,reason='nonnegative smallest numerical inverse-form eigenvalue',key=list(k),numerical_minimum=float(ev[0]))]
            a.append(U[:,0]*np.sqrt(-ev[0]))
            good=ev>1e-9
            B.append(U[:,good].T*np.sqrt(ev[good,None]))
        a=np.array(a)
        for opt in product((-1,1),repeat=len(a)-1):
            signs=np.array([1,*opt]);sa=a*signs[:,None]
            x0=np.linalg.lstsq(sa,np.ones(len(sa))*10,rcond=None)[0]
            def cons(x):return sa@x-np.array([np.linalg.norm(b@x) for b in B])-1
            def jac(x):return sa-np.array([b.T@(b@x)/max(1e-20,np.linalg.norm(b@x)) for b in B])
            rr=minimize(lambda x:x@x/2,x0,jac=lambda x:x,method='SLSQP',
                        constraints=[dict(type='ineq',fun=cons,jac=jac)],options=dict(maxiter=300,ftol=1e-11))
            slack=float(min(cons(rr.x)));ok=slack>-1e-6
            stats.append(dict(signs=signs.tolist(),solver_success=bool(rr.success),minimum_slack=slack,accepted=ok))
            if ok:sol.append((signs.tolist(),rr.x/np.linalg.norm(rr.x)))
        return sol,stats
    Es,Estats=candidates(0);Os,Ostats=candidates(1)
    print('inverse cone feasible numerical sign patterns',len(Es),len(Os),flush=True)
    def intervals(u,v):
        ints=[]
        for k in active:
            ee=u@Z[k][0]@u;oo=v@Z[k][1]@v;eo=u@Z[k][2]@v;gamma=ps[k][2]
            if ee>=0 or oo>=0:return None
            sd=np.sqrt(ee*oo);l,h=sorted([-gamma*(-eo-sd),-gamma*(-eo+sd)]);ints.append((l,h))
        return max(x[0] for x in ints),min(x[1] for x in ints)
    pairs=[]
    for se,u in Es:
        for so,v0 in Os:
            for sg in (1,-1):
                v=v0*sg;lh=intervals(u,v)
                if lh is None:continue
                l,h=map(float,lh)
                if h>l and (l>0 or h<0):
                    pairs.append((h-l,l,h,se,so,sg,u,v))
    # Deterministic selection: the eight widest candidate reciprocal intervals.
    pairs.sort(key=lambda x:x[0],reverse=True);tests=[];best=None
    for i,pr in enumerate(pairs[:8]):
        width,l,h,se,so,sg,u,v=pr
        a,b=ire@u,iro@v
        e=np.rint(a/np.max(np.abs(a))*10**9).astype(np.int64).tolist()
        o=np.rint(b/np.max(np.abs(b))*10**9).astype(np.int64).tolist()
        d=director(dict(kind='inverse_cone',index=i,even=e,odd=o))
        lo,hi=sorted([1/l,1/h])
        # Keep the original physical coefficient budget, including both signs.
        lo=max(lo,-.01);hi=min(hi,.01)
        if lo>=hi:continue
        def amin(x):return min(float(eigh(base[k]+x*d[2][k],subset_by_index=[0,0],eigvals_only=True)[0]) for k in lowkeys)
        proposal=minimize_scalar(lambda x:-amin(x),bounds=(lo,hi),method='bounded',options={'xatol':1e-12})
        x=F(int(round(float(proposal.x)*1e12)),10**12);val=amin(float(x))
        rec=dict(direction=d[0],coefficient=str(x),minimum=val,even_pattern=se,odd_pattern=so,sign=sg,
                 reciprocal_interval_numerical=[l,h],proposals_tried=int(proposal.nfev))
        tests.append(rec)
        print('inverse cone pair',i,'coefficient',float(x),'minimum',val,flush=True)
        if best is None or val>best['minimum']:best=rec
    if best is None:
        fp.write_text(json.dumps(dict(status='bounded_search_failure',target=tau,minimum=0.,active=[list(k) for k in active],even_sign_patterns=Estats,odd_sign_patterns=Ostats,overlapping_pairs=len(pairs),tests=tests),indent=2)+'\n')
        print('no jointly feasible candidate interval in this bounded search',flush=True);return None
    rec=dict(**best,active=[list(k) for k in active],even_sign_patterns=Estats,odd_sign_patterns=Ostats,overlapping_pairs=len(pairs),tests=tests)
    fp.write_text(json.dumps(rec,indent=2)+'\n')
    if rec.get('minimum',0.)<gate:return None
    return dict(candidate,selected='inverse_cone_rank_one',minimum=rec['minimum'],selected_directions=[rec['direction']],coefficients=[rec['coefficient']])
