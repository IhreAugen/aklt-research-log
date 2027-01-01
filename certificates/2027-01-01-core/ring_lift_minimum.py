"""Exact minimum ground trace to lift a symmetry-averaged 8-site ring dual.

The 57 invariant reflection-odd ground/excited coboundary directions on
7 sites span all constraints lost by ground compression. Their weighted
Gram is computed in exact unnormalized 14-ring Schmidt coordinates.
Analytical Schur-complement argument proves the resulting minimum, not
just a lower bound from a restricted set.
"""
import argparse,json,math
from pathlib import Path
from fractions import Fraction as F
import numpy as np
from flint import fmpz_mat,fmpq_mat
from krylov_defect import make_model,maxabs,quad
from sewing_obstruction import fl,matprod
from ring_lift_control import trace_q

def mats(n):
    A0=np.array([[[0,2],[0,0]],[[-1,0],[0,1]],[[0,0],[-1,0]]],np.int64)
    A=np.eye(2,dtype=np.int64)[None]
    for _ in range(n):A=np.einsum('aij,bjk->abik',A,A0).reshape(-1,2,2)
    return A.reshape(-1,4)

def gnd_local_directions():
    n=7;N=3**n;ids=np.arange(N);dig=np.stack([ids//3**i%3 for i in range(n)],axis=1)
    mag=n-dig.sum(axis=1);z=ids[mag==0];rev=ids.reshape([3]*n).transpose(list(reversed(range(n)))).ravel()
    # In magnetization 0, S+ /sqrt(2) and S- /sqrt(2) are integer.
    def raising(sg):
        tar=ids[mag==sg];look=np.full(N,-1,np.int64);look[tar]=np.arange(len(tar))
        R=np.zeros((len(tar),len(z)),np.int64)
        for ix,w in enumerate(z):
            for j in range(n):
                if 0<=dig[w,j]-sg<=2:
                    k=look[w-sg*3**j];assert k>=0;R[k,ix]+=1
        return tar,R
    tp,Rp=raising(1);tm,Rm=raising(-1)
    C=2*(Rp.T@Rp);assert np.array_equal(C,2*(Rm.T@Rm))
    loc=np.full(N,-1,np.int64);loc[z]=np.arange(len(z))
    re=loc[rev[z]];assert (re>=0).all()
    P=np.eye(len(z),dtype=np.int64)[re];A=mats(n)
    ground=[A[z,0]+A[z,3],A[z,0]-A[z,3]]
    gdirs=[];udirs=[];meta=[]
    for j,eps,dim in [(0,1,15),(1,-1,42)]:
        g=ground[j];assert np.array_equal(C@g,j*(j+1)*g)
        assert np.array_equal(g[re],-eps*g) and g.any()
        K0,dk=fl(np.vstack([C-j*(j+1)*np.eye(len(z),dtype=np.int64),P-eps*np.eye(len(z),dtype=np.int64)])).nullspace()
        assert dk==dim
        K=fmpz_mat([[K0[i,k]for k in range(dk)]for i in range(len(z))]).transpose().lll().transpose()
        assert K.rank()==dim
        U=np.array([[int(K[i,k])for k in range(dk)]for i in range(len(z))],np.int64)
        assert np.array_equal(C@U,j*(j+1)*U) and np.array_equal(U[re],eps*U)
        assert not(g@U).any()
        gs=np.zeros((N,2*j+1),np.int64);gs[z,0]=g
        us=np.zeros((N,2*j+1,dim),np.int64);us[z,0]=U
        if j:
            for col,(tar,R)in enumerate([(tp,Rp),(tm,Rm)],1):
                gs[tar,col]=R@g;us[tar,col]=R@U
                assert int(gs[:,col]@gs[:,col])==int(g@g)
                assert np.array_equal(us[:,col,:].T@us[:,col,:],U.T@U)
        for a in range(dim):gdirs.append(gs);udirs.append(us[:,:,a]);meta.append(dict(j=j,reflect_u=eps,index=a))
        print('exact ground-excited invariant block',j,dim,'max integer',int(np.abs(U).max()),flush=True)
    return gdirs,udirs,meta

def local_actions(A,gs,us):
    d=3**7
    def apply(M):
        # Every product is explicitly bounded before integer contraction.
        assert maxabs(M)*max(maxabs(gs),maxabs(us))*d<2**62
        x=matprod(gs.T,M);y=matprod(us.T,M)
        return matprod(us,x)+matprod(gs,y)
    r=A.reshape(3,d,4)
    l=A.reshape(d,3,4)
    R=np.stack([apply(r[i])for i in range(3)],axis=0).reshape(-1,4)
    L=np.stack([apply(l[:,i])for i in range(3)],axis=1).reshape(-1,4)
    return R-L

def run():
    d=Path(__file__).parent;src=json.loads((d/'krylov_defect.json').read_text())
    ids,lookup,H,_,_,v,orbit=make_model(14)
    V=[v];kn=9
    for f in src['factors'][:kn-1]:
        assert maxabs(V[-1])*int(np.abs(H).sum(axis=1).max())<2**62
        x=H@V[-1];assert int(np.gcd.reduce(np.abs(x)))==f;V.append(x//f)
    rec=next(x for x in src['results']if x['krylov_dimension']==kn);c=list(map(int,rec['coefficient']))
    vv=np.zeros(len(ids),object)
    for a,x in zip(c,V):vv+=a*x.astype(object)
    assert np.array_equal(vv[orbit],-vv)
    A=mats(8);G=fmpq_mat(fl(A.T@A)).inv()
    left=ids//729;right=ids%729
    b=np.zeros((4,729),object)
    for i in range(4):
        vals=A[left,i];nz=vals!=0
        np.add.at(b[i],right[nz],vv[nz]*vals[nz].astype(object))
    bf=fl(b);r=trace_q(G*fmpq_mat(bf*bf.transpose()))
    p=F(quad(src['H1'],c),6*14);assert p>0
    gs,us,meta=gnd_local_directions()
    Es=[]
    for l,(g,u)in enumerate(zip(gs,us)):
        LA=local_actions(A,g,u)
        assert not matprod(A.T,LA).any()
        e=np.zeros((4,729),object)
        for i in range(4):
            vals=LA[left,i];nz=vals!=0
            np.add.at(e[i],right[nz],vv[nz]*vals[nz].astype(object))
        Es.append(fl(e))
        if (l+1)%10==0:print('exact ground/excited cross response',l+1,'of',len(gs),flush=True)
    Cs=[trace_q(G*fmpq_mat(e*bf.transpose()))for e in Es]
    K=[[None]*len(Es)for _ in Es]
    for i in range(len(Es)):
        for j in range(i+1):K[i][j]=K[j][i]=trace_q(G*fmpq_mat(Es[i]*Es[j].transpose()))
        if (i+1)%10==0:print('Gram rows',i+1,flush=True)
    def fm(x):return fmpq_mat([[str(a)for a in row]for row in x])
    KK=fm(K);rank=KK.rank();ind=[]
    print('exact full Gram rank',rank,flush=True)
    if rank==len(Es):ind=list(range(rank))
    else:
        for i in range(len(Es)):
            ii=ind+[i]
            if fm([[K[a][b]for b in ii]for a in ii]).det()>0:ind=ii
        assert len(ind)==rank
    K0=fm([[K[a][b]for b in ind]for a in ind]);cc=fm([[Cs[i]]for i in ind]);w=K0.solve(cc)
    assert K0*w==cc
    for j in range(len(Es)):
        assert sum(K[j][i]*F(str(w[t,0]))for t,i in enumerate(ind))==Cs[j]
    optimum=F(str((cc.transpose()*w)[0,0]))
    old=json.loads((d/'ring_lift_control.json').read_text())['results'][-1]
    assert F(old['swap_space_optimum_lower'])*p<=optimum<=r
    caplo=F(227161,10000);caphi=F(113581,5000)
    assert caplo<optimum/p<caphi
    # The bordered Gram LMI has rank-compatible c (normal equations
    # checked above). Its Schur complement is precisely p*cap-optimum.
    caps=[dict(cap=str(h),sign='positive'if h*p>optimum else 'negative',PSD=bool(h*p>=optimum))for h in (caplo,optimum/p,caphi)]
    caps[1]['sign']='zero' 
    print('minimum exact ground trace/endpoint',float(optimum/p),'actual',float(r/p),'rank',rank,flush=True)
    return dict(scope='Exact minimum over all raw PSD LTI lifts of this fixed fully symmetry-averaged W (not minimization over other W or a physical spectral-gap upper). All 57 lost constraint directions span invariant reflection-odd ground/excited local matrices. Minimum follows from analytical weighted least-squares and invariant ground block.',
                N=14,krylov_dimension=9,local_sites=8,local_quotient=rec['exact_ratio'],direction_count=len(Es),exact_gram_rank=rank,
                block_counts=[15,42],directions=meta,coefficients=[dict(direction=i,coefficient=str(w[t,0]))for t,i in enumerate(ind)],
                actual_raw_ground_trace_over_P=str(r/p),minimum_raw_ground_trace_over_P=str(optimum/p),decimal_actual=float(r/p),decimal_minimum=float(optimum/p),
                prior_21_swap_lower=str(old['swap_space_optimum_lower']),exact_normal_equations=True,bordered_lift_LMI_dimension=58,bordered_LMI_cap_controls=caps)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--generate',action='store_true');a=p.parse_args()
    f=Path(__file__).with_suffix('.json');r=run()
    if a.generate:f.write_text(json.dumps(r,indent=2)+'\n')
    else:assert r==json.loads(f.read_text())
    print('PASS complete invariant raw lift minimum',flush=True)
