"""Explicit projected-LTI witnesses with no positive raw marginal lift.

All v and local separating observables below are integer. At even n>=6
the separator is SU(2)-invariant (linear combination of site swaps),
so nonliftability survives SU(2), reflection and real averaging.
The general proof is in PROJECTED_LIFT.md. No near-optimality is claimed.
"""
import argparse,json,math,itertools
from fractions import Fraction as F
from pathlib import Path
import numpy as np
from flint import fmpq_mat
from sewing_obstruction import V,P0,P1,fl,matprod,psd_rational,trace

def ginv(n):
    z=F((-1)**n,3**n)
    return F(2,3**n)*(P0/(1+3*z)+P1/(1-z))

def family(n):
    assert n>=4 and n%2==0
    d=3**(n-1);N=3**n
    A=V(n);Ar=V(n-1)
    f=np.zeros(N,np.int64);f[:d]=(Ar[:,0]+Ar[:,3])//2
    assert not ((Ar[:,0]+Ar[:,3])%2).any()
    ti=np.array([i%d*3+i//d for i in range(N)])
    sg=np.array([-1 if i//d==2 else 1 for i in range(N)])
    v=f.copy();q=f.copy()
    for _ in range(1,n):
        q=sg*q[ti];v+=q
    assert not(v%2).any();v//=2
    assert np.array_equal(sg*q[ti],-f)
    assert np.array_equal(v-sg*v[ti],f)
    assert v.any() and not(matprod(A.T,v[:,None])).any()
    assert np.array_equal(v,v.reshape([3]*n).transpose(list(reversed(range(n)))).ravel())
    # Independent projected marginal test: every signed cyclic difference
    # slice lies in the *actual* span of V_(n-1); then L=R diag(sign).
    w=(v-sg*v[ti]).reshape(3,d)
    assert np.array_equal(w[0],(Ar[:,0]+Ar[:,3])//2) and not w[1:].any()
    return A,v

def ld_apply(n,diag,x):
    d=3**(n-1)
    return (np.tile(diag,3)-np.repeat(diag,3))*x

def swap_apply(n,i,x):
    # zero-based adjacent pair of the full n-site physical tensor
    return x.reshape([3]*n).swapaxes(i,i+1).ravel()

def ls_apply(n,a,b,x):
    return (-b*(swap_apply(n,n-2,x)-swap_apply(n,n-3,x))
            +a*(swap_apply(n,n-3,x)-swap_apply(n,n-4,x)))

def cert(n,A,v,fn):
    vv=fn(v);LA=np.column_stack([fn(A[:,i])for i in range(4)])
    sep=int(matprod(v[None,:],vv[:,None])[0,0]);assert sep>0
    assert not matprod(A.T,LA).any()
    assert not matprod(A.T,vv[:,None]).any()
    # L P has exact physical Frobenius norm squared via the inverse
    # ground Gram. L maps the ground entirely into its complement.
    gram=matprod(LA.T,LA).astype(object)
    norm=trace(ginv(n)@gram);assert norm>0
    return dict(separation=sep,physical_LP_norm_squared=str(norm),
                raw_ground_mass_lower_coefficient=str(F(sep*sep,4)/norm))

def h6():
    s=np.zeros((9,9),np.int64)
    for a,b in itertools.product(range(3),repeat=2):s[a*3+b,b*3+a]=1
    t=np.zeros(9,np.int64);t[[0,4,8]]=[1,1,-1]
    return 3*(np.eye(9,dtype=np.int64)+s)-2*np.outer(t,t)

def energies(n,v):
    a=h6();Z=[]
    for i in range(n-1):
        w=v.reshape([3]*n)
        x=np.moveaxis(w,(i,i+1),(0,1)).reshape(9,-1)
        x2=matprod(a,x).reshape([3]*n)
        Z.append(np.moveaxis(x2,(0,1),(i,i+1)).ravel())
    p=F(int(matprod(v[None,:],Z[0][:,None])[0,0]),6);assert p>0
    assert all(F(int(matprod(v[None,:],z[:,None])[0,0]),6)==p for z in Z)
    e=[F(int(matprod(Z[0][None,:],z[:,None])[0,0]),18)for z in Z[1:]]
    return dict(endpoint_weight=str(p),conservative_quotient=str((p+sum(e[:-1],F(0)))/p),endpoint_quotient=str((p+sum(e,F(0)))/p))

def lift_example():
    # A finite exact demonstration of the matching O(1/eps) construction
    # for n=4. Solve the linear marginal equation with ground/cross terms
    # using all e_j g_i+g_i e_j, and add a PSD LTI ground term.
    n=4;A,v=family(n);N=len(v);d=3**(n-1);Af=A.astype(object)
    def Dcol(x,y):
        return (x.reshape(3,d).T@y.reshape(3,d)-x.reshape(d,3)@y.reshape(d,3).T)
    rhs=-Dcol(v,v)
    cols=[]
    for i in range(N):
        e=np.zeros(N,np.int64);e[i]=1
        for j in range(4):
            cols.append((Dcol(e,A[:,j])+Dcol(A[:,j],e)).ravel())
    AM=np.column_stack(cols+[rhs.ravel()])
    M=fmpq_mat([[int(x)for x in row]for row in AM])
    R,rank=M.rref()
    sol=np.zeros(N*4,dtype=object);pivots=[]
    for i in range(rank):
        j=next(j for j in range(M.ncols())if R[i,j]!=0)
        assert j<N*4
        sol[j]=F(str(R[i,M.ncols()-1]));pivots.append(j)
    assert np.array_equal(AM[:,:-1].astype(object)@sol,rhs.ravel())
    Z=sol.reshape(N,4)@Af.T+Af@sol.reshape(N,4).T
    P=Af@ginv(n)@Af.T;Q=np.eye(N,dtype=object)-P
    assert not (Q@Z@Q).any()
    W=np.outer(v,v).astype(object)
    # Lift W+eps Q by raw W+eps I+Z+tG; D(I)=D(G)=0.
    Rg=P@Z@P;X=Q@Z@P
    xn=sum(F(x)**2 for x in X.flat);rn=sum(F(x)**2 for x in Rg.flat)
    rhoG=Af@Af.T
    # The nonzero eigenvalue minimum of A A^T for n=4 is 40,
    # from integer Gram eigenvalues (3^4-1)/2 and (3^4+3)/2.
    l=F(3**n-1,2)
    epses=[]
    # Exact Schur proof: for positive Q block, its inverse is bounded
    # by eps^-1 Q. Check the 4x4 ground congruence independently.
    diag=np.zeros(d,np.int64);diag[2]=1;diag[5]=n-2
    un=cert(n,A,v,lambda x:ld_apply(n,diag,x))
    lower=F(un['raw_ground_mass_lower_coefficient'])
    for eps in [F(1),F(1,10),F(1,100)]:
        t=(rn+1+xn/eps)/l
        raw=W+Z+eps*np.eye(N,dtype=object)+t*rhoG
        assert np.array_equal(Dcol(v,v)+partial_matrix(Z,n),np.zeros((d,d),object))
        assert not partial_matrix(raw,n).any()
        assert np.array_equal(Q@raw@Q,W+eps*Q)
        # Use norm upper bound on inverse, then prove sufficient Schur
        # complement strictly positive by a full 4x4 rational test.
        S=Af.T@raw@Af -Af.T@X.T@X@Af/eps
        assert psd_rational(S)
        mass=trace(P@raw)
        assert mass>=lower/eps
        epses.append(dict(epsilon=str(eps),added_ground_multiplier=str(t),exact_ground_trace=str(mass),universal_lower=str(lower/eps)))
    return dict(n=n,marginal_linear_rank=rank,nonzero_solution_variables=sum(x!=0 for x in sol),
                cross_norm_squared=str(xn),ground_correction_norm_squared=str(rn),examples=epses)

def partial_matrix(A,n):
    d=3**(n-1)
    x=A.reshape(3,d,3,d);y=A.reshape(d,3,d,3)
    return sum(x[i,:,i,:]for i in range(3))-sum(y[:,i,:,i]for i in range(3))

def run():
    rows=[]
    for n in [4,6,8,10,12]:
        A,v=family(n);d=3**(n-1);diag=np.zeros(d,np.int64);diag[2]=1;diag[5]=n-2
        c0=cert(n,A,v,lambda x:ld_apply(n,diag,x))
        assert c0['separation']==(n-2)*(n-3)
        # Independent exact trace of L P L in diagonal case.
        norm=F(8,3**n+3)+F(4*(4+6*(n-2)**2),3**n-1)
        assert F(c0['physical_LP_norm_squared'])==norm
        c1=None
        if n>=6:
            a,b=3**(n-3)+1,3**(n-4)+3
            u=swap_apply(n,n-2,v)-swap_apply(n,n-3,v)
            w=swap_apply(n,n-3,v)-swap_apply(n,n-4,v)
            assert np.array_equal(matprod(A.T,u[:,None]).ravel(),[0,-a,-a,0])
            assert np.array_equal(matprod(A.T,w[:,None]).ravel(),[0,-b,-b,0])
            assert int(matprod(v[None,:],u[:,None])[0,0])==-(a-4)
            assert int(matprod(v[None,:],w[:,None])[0,0])==-(b-4)
            g=math.gcd(a,b);a//=g;b//=g
            c1=cert(n,A,v,lambda x:ls_apply(n,a,b,x))
            assert c1['separation']==4*(a-b)
            c1.update(dict(last_swap_coefficient=-b,previous_swap_coefficient=a))
        rows.append(dict(n=n,support=int(np.count_nonzero(v)),norm_squared=int(matprod(v[None,:],v[:,None])[0,0]),diagonal_certificate=c0,invariant_certificate=c1,energies=energies(n,v)))
        print('PASS exact projected nonlift',n,'invariant',c1,'energy endpoint',rows[-1]['energies']['endpoint_quotient'],flush=True)
    return dict(scope='Every even n>=4 analytically; n>=6 invariant obstruction survives averaging. Finite exact fixtures are not a near-optimal spectral-gap dual. Linear lift example is for n=4.',family=rows,explicit_linear_lift=lift_example())
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--generate',action='store_true');a=p.parse_args()
    f=Path(__file__).with_suffix('.json');out=run()
    if a.generate:f.write_text(json.dumps(out,indent=2)+'\n')
    else:assert out==json.loads(f.read_text())
    print('PASS full projected-lift certificates and constructive divergent lift example',flush=True)
