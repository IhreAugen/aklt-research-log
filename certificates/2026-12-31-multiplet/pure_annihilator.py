"""Construct a pure Rayleigh witness annihilating the *entire* j=1 correction space.

For a definite J/reflection witness, the dual cross-parity response is an
outer product. It is zero iff one factor is zero. A vector in the exact
nullspace of that parity contraction therefore gives an upper bound on the
fixed-baseline margin for all multiplicity ranks, not just rank one.
"""
from scipy.linalg import eigh,null_space
from fractions import Fraction as F
import numpy as np,sympy as sy,math,json

def pure_annihilator(rdir,M0,den0,T,lowkeys,low_slices,cg,Pexact,ire,iro,generate):
    path=rdir/'pure_annihilator.json'
    if generate:
        numeric=[];best=None
        for k in lowkeys:
            n=np.sum(T[k]*T[k],axis=0,dtype=np.int64).astype(float)
            Q=np.asarray(M0[k],float)/float(den0)/np.sqrt(n[:,None]*n[None,:])
            m,_=cg[k[0]];sl=low_slices[k]
            for side,inv in (('E',ire),('O',iro)):
                B=Pexact['L',side,m][sl];Bp=np.asarray(B,float)@inv/np.sqrt(n[:,None])
                N=null_space(Bp.T,rcond=1e-11)
                if not N.shape[1]:continue
                ev,U=eigh(N.T@Q@N,subset_by_index=[0,0]);val=float(ev[0])
                numeric.append(dict(key=list(k),parity_factor=side,null_dimension_numerical=N.shape[1],minimum_numerical=val))
                if best is None or val<best[0]:best=(val,k,side,B,(N@U[:,0])/np.sqrt(n))
        val,k,side,B,v=best
        # This winning fixture has full column rank (verified exactly); the
        # projection is an exact rational linear solve in raw integer coordinates.
        BM=sy.Matrix(B.tolist())
        q=sy.Matrix(np.rint(v*2**44).astype(np.int64).tolist())
        gram=BM.T*BM;rhs=BM.T*q
        sol=gram.inv()*rhs;assert gram*sol==rhs
        vq=q-BM*sol;assert BM.T*vq==sy.zeros(BM.cols,1)
        dd=math.lcm(*(int(t.q) for t in vq));vx=[int(t*dd) for t in vq];g=math.gcd(*vx);vx=[t//g for t in vx]
        spec=dict(key=list(k),side=side,v=list(map(str,vx)),numerical_minimum=val,numerical_scan=numeric)
    else:spec=json.loads(path.read_text())['spec']
    k=tuple(spec['key']);side=spec['side'];v=np.array(list(map(int,spec['v'])),object)
    sl=low_slices[k];assert len(v)==T[k].shape[1]
    zeros=0
    for end in ('L','R'):
        for m0 in (-1,0,1):
            assert not (v@Pexact[end,side,m0][sl]).any()
            zeros+=Pexact[end,side,m0][sl].shape[1]
    n=np.sum(T[k]*T[k],axis=0,dtype=np.int64).astype(object)
    norm=int(v@(n*v));assert norm>0
    ray=F(int(v@M0[k]@v),den0*norm)
    threshold=F(1252632,10**12);assert 0<ray<threshold
    # Exactly all 2016 matrix units vanish because one factor vanishes
    # independently at both endpoints and every magnetic component.
    report=dict(spec=spec,exact_rayleigh=str(ray),threshold=str(threshold),rayleigh_decimal=float(ray),exact_zero_contractions=zeros,
        scope='all real symmetric reflection-odd j=1 multiplicity corrections, all ranks and coefficients, frozen 29-term baseline; no other j or old-coefficient refit')
    if generate:path.write_text(json.dumps(report,indent=2)+'\n')
    else:assert report==json.loads(path.read_text())
    print('PASS pure exact all-j1 annihilator',k,side,'Rayleigh',float(ray),'strict upper threshold',float(threshold),flush=True)
