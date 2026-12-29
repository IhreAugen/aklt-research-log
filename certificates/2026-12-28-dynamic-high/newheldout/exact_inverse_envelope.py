"""Exact rational dynamic high-block inverse envelope, independent from dyadic full factors.

Generate rational low bases and interval candidates numerically (--generate); verify
each high interval and reduced matrix using integral fraction-free leading minors.
No floating eigenvalue is used to certify positivity.
"""
from pathlib import Path
import json,sys,time,math
from fractions import Fraction as F
from itertools import product
import numpy as np
import sympy as sp
HERE=Path(__file__).resolve().parent
OLD=HERE
sys.path.insert(0,str(OLD));import exact_certificate as ex

def minors(A):
    """All leading principal minors of a positive-definiteness candidate (signs only).
    Integer Bareiss elimination after positive common-denominator multiplication."""
    if A.rows==0:return []
    assert A.rows==A.cols and A==A.T
    den=math.lcm(*(int(x.q) for x in A))
    M=[[int(A[i,j]*den) for j in range(A.cols)] for i in range(A.rows)]
    prev=1;sign=[]
    for k in range(len(M)):
        piv=M[k][k];sign.append((piv>0)-(piv<0))
        if piv==0:break
        for i in range(k+1,len(M)):
            for j in range(i,len(M)):
                q,rem=divmod(M[i][j]*piv-M[i][k]*M[k][j],prev)
                assert rem==0
                M[i][j]=M[j][i]=q
        prev=piv
    return sign

def strict(A):
    s=minors(A);return len(s)==A.rows and all(x==1 for x in s)

def matrix(M,den,ii):
    return sp.Matrix([[sp.Rational(int(M[i,j]),int(den)) for j in ii] for i in ii])

def basis(vec,piv):
    d=len(vec);k=len(piv);V=sp.Matrix(vec)/10**7 if k else sp.zeros(d,0)
    if k==0: return V,sp.eye(d)
    rest=[i for i in range(d) if i not in piv]
    if not rest:return V,sp.zeros(d,0)
    W=sp.zeros(d,len(rest))
    vp=V[piv,:]
    Wp=-(vp.T.inv()*V[rest,:].T)
    for j,i in enumerate(rest):W[i,j]=1
    for j,i in enumerate(piv):
        for l in range(len(rest)):W[i,l]=Wp[j,l]
    assert V.T*W==sp.zeros(k,len(rest))
    return V,W

def inputs():
    old=json.loads((OLD/'initial_comparison.json').read_text());res=json.loads((HERE/'continuation.json').read_text())
    for r in res:
        pair=r['pair'];orig=next(z for z in old['results'] if z['pair']==pair)
        cand=json.loads((HERE/('candidate_guarded_'+'_'.join(map(str,pair))+'.json')).read_text())
        yield pair,orig,cand

def sectors():
    states=list(product(range(3),repeat=ex.N))
    for n1 in range(ex.N+1):
        for n2 in range(ex.N-n1+1):
            ii=[i for i,x in enumerate(states) if x.count(1)==n1 and x.count(2)==n2]
            if ii:yield [n1,n2],ii

def make():
    from scipy.linalg import eigh,qr
    out=[]
    for pair,orig,cand in inputs():
        M0,d0=ex.assemble(cand['words'],list(map(F,orig['coefficients'])))
        M1,d1=ex.assemble(cand['words'],list(map(F,cand['coefficients'])))
        rows=[]
        for label,ii in sectors():
            Q0=np.asarray(M0[np.ix_(ii,ii)],float)/d0;Q1=np.asarray(M1[np.ix_(ii,ii)],float)/d1
            ev,U=eigh(Q0);k=int(np.sum(ev<=.003));V=np.rint(U[:,:k]*10**7).astype(np.int64)
            piv=list(map(int,qr(V.T,mode='economic',pivoting=True)[2][:k])) if k else []
            VV,W=basis(V.tolist(),piv)
            if W.cols:
                w=np.asarray(W,float);H0=w.T@Q0@w;H1=w.T@Q1@w
                he=eigh(H1,H0,eigvals_only=True)
                a=F(math.floor(.99*float(he[0])*10**6),10**6)
                b=F(math.ceil(1.01*float(he[-1])*10**6),10**6)
                assert a>0 and b>a
            else:a=b=F(1)
            rows.append(dict(label=label,low_vectors=V.tolist(),pivot=piv,a=str(a),b=str(b)))
        out.append(dict(pair=pair,sectors=rows))
    (HERE/'rational_subspaces.json').write_text(json.dumps(out,indent=2)+'\n')

def verify():
    start=time.monotonic();data=json.loads((HERE/'rational_subspaces.json').read_text());out=[]
    for pair,orig,cand in inputs():
        M0,d0=ex.assemble(cand['words'],list(map(F,orig['coefficients'])))
        M1,d1=ex.assemble(cand['words'],list(map(F,cand['coefficients'])))
        cert=next(r for r in data if r['pair']==pair)
        rows=[]
        for label,ii in sectors():
            Q0=matrix(M0,d0,ii);Q1=matrix(M1,d1,ii)
            r=next(x for x in cert['sectors'] if x['label']==label)
            V,W=basis(r['low_vectors'],r['pivot']);assert V.rows==W.rows==len(ii) and V.cols+W.cols==len(ii)
            if V.cols:assert strict(V.T*V)
            a=sp.Rational(r['a']);b=sp.Rational(r['b'])
            if W.cols:
                H0=W.T*Q0*W;H1=W.T*Q1*W
                assert strict(H0)
                assert a>0 and b>=a and strict(H1-a*H0) and strict(b*H0-H1)
            if not V.cols:
                rows.append(dict(label=label,low=0,high=W.cols,positive0=True,positive1=True))
                continue
            L=V.T*Q1*V
            if W.cols:
                R=W.T*Q1*V
                Z=H0.inv(method='DM')*R;assert H0*Z==R
                A=R.T*Z;assert A==A.T
                Qlower0=L-A/a
                Qlower1=L-(1/a+1/b)*A+(Z.T*H1*Z)/(a*b)
            else:Qlower0=Qlower1=L
            signs0=minors(Qlower0);signs1=minors(Qlower1)
            pass0=len(signs0)==V.cols and all(x==1 for x in signs0)
            pass1=len(signs1)==V.cols and all(x==1 for x in signs1)
            rows.append(dict(label=label,low=V.cols,high=W.cols,positive0=pass0,positive1=pass1,leading_signs0=signs0,leading_signs1=signs1))
        success0=all(z['positive0'] for z in rows);success1=all(z['positive1'] for z in rows)
        # A nonpositive sufficient lower bound is not an infeasibility proof.
        print(pair,'exact lower0',success0,'exact lower1',success1,'sectors',len(rows),'secs',time.monotonic()-start,flush=True)
        out.append(dict(pair=pair,success0=success0,success1=success1,sectors=rows))
        (HERE/'exact_inverse_envelope.json').write_text(json.dumps(out,indent=2)+'\n')
    print('Exact interval checks complete; secant sufficient',sum(r['success1'] for r in out),'of',len(out),'constant',sum(r['success0'] for r in out),flush=True)

if __name__=='__main__':
    if '--generate' in sys.argv:make()
    verify()
