"""Exact finite audits of the AKLT LTI zero-energy face and endpoint sewing.

Real Pauli gauge: unnormalized B=(X,Z,J), J=-iY. All products and physical
trace-outs use integer arrays. A=B/sqrt(3); no square root is used in the
checks. Rational Gram and 16-dimensional congruences are exact.
The analytical result is in SEWING_OBSTRUCTION.md; finite checks do not
replace its arbitrary-length argument.
"""
import argparse,json,math,itertools
from fractions import Fraction as F
from pathlib import Path
import numpy as np
from flint import fmpz_mat

I=np.eye(2,dtype=np.int64)
X=np.array([[0,1],[1,0]],dtype=np.int64)
Z=np.diag([1,-1]).astype(np.int64)
J=np.array([[0,-1],[1,0]],dtype=np.int64)
B=[X,Z,J]
i4=np.eye(4,dtype=object)
u=np.array([1,0,0,1],dtype=object)
P0=np.outer(u,u)*F(1,2)
P1=i4-P0

def fl(A):
    return fmpz_mat([[int(x) for x in row]for row in A])
def matprod(A,C):
    # For integer test fixtures, bound the exact integer accumulation.
    A=np.asarray(A,dtype=np.int64);C=np.asarray(C,dtype=np.int64)
    assert A.shape[1]*int(np.abs(A).max())*int(np.abs(C).max())<2**62
    return A@C
def V(n):
    a=I[None,:,:]
    for _ in range(n):a=np.stack([a@b for b in B],axis=1).reshape(-1,2,2)
    return a.reshape(-1,4)
def z(n):return F((-1)**n,3**n)
def G(n):return (1-z(n))*i4+4*z(n)*P0
def l_u(n):
    a,b=1+3*z(n),1-z(n)
    return min(a,b),max(a,b)
def strf(v):return str(F(v))
def density(A,R):
    return A.astype(object)@R@A.astype(object).T
def trace(A):return sum(A[i,i] for i in range(A.shape[0]))
def psd_rational(A):
    # exact symmetric elimination; zero pivot can occur in PSD only if
    # entire remaining column is zero.
    M=np.array(A,dtype=object).copy();assert np.array_equal(M,M.T)
    for i in range(len(M)):
        p=M[i,i]
        if p<0:return False
        if p==0:
            if any(M[i,j]!=0 for j in range(i+1,len(M))):return False
            continue
        M[i+1:,i+1:]-=np.outer(M[i+1:,i],M[i,i+1:])/p
    return True

def run():
    # Verify 6h in the real Cartesian gauge: symmetric traceless form,
    # trace vector is (1,1,-1) on the same-index basis pairs.
    v=np.zeros(9,dtype=np.int64);v[[0,4,8]]=[1,1,-1]
    swap=np.zeros((9,9),dtype=np.int64)
    for a,b in itertools.product(range(3),repeat=2):swap[a*3+b,b*3+a]=1
    h6=3*(np.eye(9,dtype=np.int64)+swap)-2*np.outer(v,v)
    assert np.array_equal(h6@h6,6*h6) and np.trace(h6)==30
    assert not (h6@V(2)).any() and fl(V(2)).rank()==4
    assert np.array_equal(h6,h6.T)
    # Exact transfer on M2, including imaginary-Hermitian sector via J.
    for M in [I,X,Z,J]+[np.array([[0,1],[0,0]],dtype=np.int64)]:
        assert np.array_equal(sum(b@M@b.T for b in B),2*np.trace(M)*I-M)
        assert np.array_equal(sum(b.T@M@b for b in B),2*np.trace(M)*I-M)
    grams=[]
    for n in range(2,9):
        A=V(n);Q=matprod(A.T,A)
        assert np.array_equal(Q.astype(object)*F(2,3**n),G(n))
        assert np.array_equal(G(n)@P0,(1+3*z(n))*P0)
        assert np.array_equal(G(n)@P1,(1-z(n))*P1)
        l,u0=l_u(n);assert l>0
        rev=[int(np.ravel_multi_index(w[::-1],(3,)*n))for w in itertools.product(range(3),repeat=n)]
        # Reflection acts on the complete four-dimensional physical ground
        # space; both scalar and vector virtual projectors are invariant.
        inv=F(2,3**n)*(P0/(1+3*z(n))+P1/(1-z(n)))
        R=inv@matprod(A.T,A[rev]).astype(object)
        assert np.array_equal(A.astype(object)@R,A[rev])
        assert np.array_equal(R@P0@R.T,P0) and np.array_equal(R@P1@R.T,P1)
        grams.append(dict(n=n,gram_min=strf(l),gram_max=strf(u0),rank=4,reflection_preserves_both_multiplets=True))
    # Exact site-factorization checks and LTI map rank. Equality of
    # physical partial traces is equivalent to equality of the virtual
    # contractions because V(n-1) has rank 4.
    matsL=[np.kron(b.T,I)for b in B];matsR=[np.kron(I,b)for b in B]
    for n in range(3,7):
        A=V(n);C=V(n-1)
        L=A.reshape(3,3**(n-1),4)
        R=A.reshape(3**(n-1),3,4)
        for i in range(3):
            assert np.array_equal(L[i],matprod(C,matsL[i]))
            assert np.array_equal(R[:,i],matprod(C,matsR[i]))
    rows=[]
    for a,b in itertools.product(range(4),repeat=2):
        E=np.zeros((4,4),dtype=np.int64);E[a,b]=1
        D=sum(q@E@q.T for q in matsL)-sum(q@E@q.T for q in matsR)
        rows.append(D.ravel())
    Lmap=np.array(rows,dtype=np.int64).T
    rank=fl(Lmap).rank();assert rank==6
    sym=[]
    for a in range(4):
        for b in range(a,4):
            E=np.zeros((4,4),np.int64);E[a,b]=E[b,a]=1;sym.append((Lmap@E.ravel()))
    real_rank=fl(np.stack(sym,axis=1)).rank();assert real_rank==4
    null=[np.kron(I,I)]+[np.kron(a,b)for a,b in itertools.product(B,repeat=2)]
    assert fl(np.array([x.ravel()for x in null])).rank()==10
    assert all(not (Lmap@x.ravel()).any()for x in null)
    for R in (P0,P1/3,i4*F(1,4)):
        assert not (Lmap.astype(object)@R.ravel()).any()
    # Exact physical partial trace for two LTI zero states and several
    # widths, compared to the analytic reduced virtual state. Use
    # integer boundary numerators to avoid roundoff in dense tensors.
    direct=[]
    for m,k in [(1,2),(1,3),(2,2),(2,3),(3,2),(3,3)]:
        n=2*m+k;A=V(n);C=V(k).astype(object)
        rawA=A.reshape(3**m,3**k,3**m,4)
        P0n=np.array(2*P0,dtype=np.int64);P1n=np.array(2*P1,dtype=np.int64)
        probs=[];actual=[]
        for pn in (P0n,P1n):
            red=np.zeros((3**k,3**k),dtype=np.int64)
            for a,b in itertools.product(range(3**m),repeat=2):
                Y=rawA[a,:,b,:]
                red+=matprod(matprod(Y,pn),Y.T)
            tr=int(np.trace(red));assert tr>0
            rho=red.astype(object)*F(1,tr)
            actual.append(rho)
            s=z(m)**2;R0=P0 if pn is P0n else P1/3
            Rred=s*R0+(1-s)*i4/4
            pred=density(C,Rred);pred=pred*F(1,trace(pred))
            assert np.array_equal(rho,pred)
            P0phys=density(C,P0);P0phys*=F(1,trace(P0phys))
            P1phys=density(C,P1);P1phys*=F(3,trace(P1phys))
            assert np.array_equal(P0phys@P0phys,P0phys)
            assert np.array_equal(P1phys@P1phys,P1phys)
            assert not (P0phys@P1phys).any()
            p0=trace(rho@P0phys);probs.append(p0)
            assert np.array_equal(rho,p0*P0phys+(1-p0)*P1phys/3)
        d=probs[0]-probs[1]
        s=z(m)**2;v0=z(k)
        exact=s*(1-v0)*(1+3*v0)/((1+3*s*v0)*(1-s*v0))
        assert d==exact and d>0
        direct.append(dict(m=m,k=k,p_singlet=strf(probs[0]),p_triplet=strf(probs[1]),trace_distance=strf(d)))
    # Uniform analytical distance and energy lower bound across sizes.
    # The two-window mixture has at least delta*d^2/4 output energy.
    delta=F(3500357,10**7)
    distance=[]
    for m in range(2,13):
        for k in (2,3,4,8):
            s=z(m)**2;v0=z(k);lam=s*v0
            p0=(1+3*v0)*(1+3*s)/(4*(1+3*lam))
            p1=(1+3*v0)*(1-s)/(4*(1-lam))
            d=p0-p1
            exact=s*(1-v0)*(1+3*v0)/((1+3*lam)*(1-lam))
            assert 0<=p1<p0<=1 and d==exact
            # k>=2 implies |v0|<=1/9. Explicit universal conservative
            # lower d>=2/3*s (verified separately algebraically).
            assert d>=F(2,3)*s
            distance.append(dict(m=m,k=k,D=strf(d),uniform_energy_lower=strf(delta*d*d/4)))
    # Collar compatibility on the virtual *full* map, not hand-selected
    # outer contractions. Unknown 4x4 F and M; exact 31 of 32 independent
    # equations, so the sole solutions are F=M=scalar I.
    cols=[]
    pairs=[np.kron(a.T,b)for a,b in itertools.product(B,repeat=2)]
    for which in (0,1):
        for a,b in itertools.product(range(4),repeat=2):
            E=np.zeros((4,4),dtype=np.int64);E[a,b]=1
            cols.append(np.concatenate([(E@q if which==0 else -q@E).ravel()for q in pairs]))
    L=np.stack(cols,axis=1);r=fl(L).rank()
    assert r==31 and not (L@np.concatenate([np.eye(4,dtype=np.int64).ravel()]*2)).any()
    # Averaged conjugation projection residual has exact eigenvalues:
    # 0 scalar, 8/9 on 6 one-leg modes, 80/81 on 9 two-leg modes.
    for a,b in itertools.product([I]+B,repeat=2):
        Q=np.kron(a,b)
        target=(F(1)if np.array_equal(a,I) else F(-1,3))*(F(1)if np.array_equal(b,I) else F(-1,3))
        out=sum(q.T@Q@q for q in pairs).astype(object)*F(1,9)
        assert np.array_equal(out,target*Q)
    # Mass-distortion sandwich. Input physical metric is G_m⊗G_m;
    # change order from (a,b,c,d) to (a,d,c,b).
    perm=[(a*2+d)*4+c*2+b for a,b,c,d in itertools.product(range(2),repeat=4)]
    bounds=[]
    for m in range(2,13):
        l,u0=l_u(m);km=(u0/l)**2
        eta_inf=(km-1)/(km+1)
        Rscale=2*l*l*u0*u0/(l*l+u0*u0)
        GG=np.kron(G(m),G(m))
        assert psd_rational(Rscale*np.eye(16,dtype=object)-(1-eta_inf)*GG)
        assert psd_rational((1+eta_inf)*GG-Rscale*np.eye(16,dtype=object))
        for t in (2*m,2*m+1,2*m+4):
            lt,ut=l_u(t);kt=ut/lt
            lo=max(2*abs(z(m))/(1+z(m)),(km/kt-1)/(km/kt+1))
            hi=(km*kt-1)/(km*kt+1)
            assert 0<lo<=eta_inf<=hi<1
            # Feasible explicit scalar outer R; this is not a numerical
            # optimum at finite t.
            amin=lt/(u0*u0);amax=ut/(l*l);sc=2/(amin+amax)
            OO=np.kron(i4,G(t))[np.ix_(perm,perm)]
            A=sc*OO
            assert psd_rational(A-(1-hi)*GG)
            assert psd_rational((1+hi)*GG-A)
            bounds.append(dict(m=m,t=t,eta_lower=strf(lo),eta_upper=strf(hi),eta_limit_optimum=strf(eta_inf),feasible_scalar_outer=strf(sc)))
    # Independent combinatorial count for the quantitative rate audit.
    # H0 = three disjoint internal intervals; N = near subcollection;
    # F = endpoints with adjacent retained sites. For e1≥−2, e>=2
    # nonnegative and e_{n-2}≤2, the moment errors are exactly bounded
    # by 8 (H0) and 10 (near), endpoint variant 6/8.
    counts=[]
    for n in range(7,45):
        for m in range(2,(n-3)//2+1):
            allb=set(range(1,n))
            end=set(range(1,m+1))|set(range(n-m,n))
            H0=allb-{m,n-m}
            far=set(range(m+2,n-m-1))
            near=H0-far
            assert len(H0)==n-3 and len(end)==len(near)==2*m
            assert all(abs(i-j)>=2 and abs(i-j)<=n-3 for i in far for j in end)
            for j in end:
                ds=[abs(i-j)for i in far];assert len(ds)==len(set(ds))
            for H,cap in [(H0,8),(near,10)]:
                c=[sum(i+d in H for i in H)for d in range(1,n-1)]
                assert all(0<=x<=len(H) for x in c)
                assert 2*(len(H)-c[0])+2*c[-1]<=cap
                assert 2*(len(H)-c[0])<=cap-2
            counts.append((n,m))
    return dict(scope='Exact finite checks of arbitrary-length analytical claims, not independent simulation of spectral-gap limit or novelty.',grams=grams,
        LTI_virtual_map_rank=rank,LTI_virtual_kernel_dimension=10,LTI_real_symmetric_kernel_dimension=6,
        direct_center_trace_checks=direct,center_distance_and_energy_bounds=distance,
        collar_linear_system_rank=r,collar_linear_system_dimension=32,
        collar_residual_spectrum=['0 (1)','8/9 (6)','80/81 (9)'],
        mass_distortion_bounds=bounds,combinatorial_count_cases=len(counts))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--generate',action='store_true');a=p.parse_args()
    out=Path(__file__).with_suffix('.json');result=run()
    if a.generate:out.write_text(json.dumps(result,indent=2)+'\n')
    else:assert result==json.loads(out.read_text())
    print('PASS exact sewing obstruction replays',len(result['grams']),len(result['direct_center_trace_checks']),len(result['center_distance_and_energy_bounds']),len(result['mass_distortion_bounds']),result['combinatorial_count_cases'],flush=True)
