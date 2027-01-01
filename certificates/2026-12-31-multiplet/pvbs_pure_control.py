"""Independent exact *scope control*: single-particle PVBS rank-one dual.
Not a new PVBS gap result. It refutes any model-independent inference from
the AKLT sector-support lower bounds.
"""
import sympy as s
from fractions import Fraction as F
from pathlib import Path
import json,argparse
p=argparse.ArgumentParser();p.add_argument('--generate',action='store_true');args=p.parse_args()
def clean(q):return s.simplify(s.expand_complex(q))
def run(L,lam,t):
    lam=s.Rational(lam.numerator,lam.denominator);t=s.Rational(t.numerator,t.denominator)
    z=(1-t*t+2*s.I*t)/(1+t*t)
    w=s.Matrix([s.expand(z**i) for i in range(L)])
    assert clean(z*s.conjugate(z))==1
    # left/right reduced states in basis vacuum + one-particle at L-1.
    a=s.Matrix([0]+list(w[:-1]));b=s.Matrix([0]+list(w[1:]))
    vac=s.zeros(L,1);vac[0]=1
    left=a*a.H+(w[-1]*s.conjugate(w[-1]))*vac*vac.T
    right=b*b.H+(w[0]*s.conjugate(w[0]))*vac*vac.T
    assert all(clean(x)==0 for x in left-right)
    # one-particle sector of the nearest-neighbour projector.
    h=[]
    for j in range(L-1):
        v=s.zeros(L,1);v[j]=-lam;v[j+1]=1;h.append(v*v.T/(1+lam*lam))
    P=(h[0]+h[-1])/2
    A=P.copy()
    for e in (0,L-2):
        for j in range(L-1):
            if j!=e:A+=(h[e]*h[j]+h[j]*h[e])/2
    ground=s.Matrix([lam**i for i in range(L)])
    assert all(x*ground==s.zeros(L,1) for x in h)
    # Removing the ground component preserves response to allowed corrections,
    # since both embedded local ground kernels are annihilated by D(Y).
    q=s.simplify(w-ground*((ground.T*w)[0]/(ground.T*ground)[0]))
    v=clean((w.H*P*w)[0]);a0=clean((w.H*A*w)[0]);n=clean((w.H*w)[0]);assert n==L
    e=1-2*lam/(1+lam*lam)*s.re(z)
    assert clean(v-e)==0 and clean(a0-e*e)==0
    qp=clean((q.H*P*q)[0]);qa=clean((q.H*A*q)[0]);assert qp==v and qa==a0
    delta_star=1-2*lam/(1+lam*lam)
    if e==0:
        assert v==a0==0 and q==s.zeros(L,1)
        upper=None
    else:
        assert v>0 and clean(a0/v)==e;upper=str(e)
    if t==0 and lam!=1:assert e==delta_star and n>0
    return dict(window=L,lam=str(lam),phase_t=str(t),dispersion=str(e),exact_upper=upper,
                local_marginals_equal=True,ground_projection_P_unchanged=True,normalized_P=str(v/L),normalized_A0=str(a0/L))
rows=[]
for L in (3,4,8):
    for lam in map(F,['1/2','2/3','3/2','9/10','1']):
        for t in map(F,['0','1/10','1/100']):rows.append(run(L,lam,t))
out=dict(scope='PVBS exact known-answer control, one-particle pure local LTI dual; uniform real vector optimal when lambda!=1, rational unit-circle phase complex pure when critical; no universal mixing-necessity claim',cases=rows)
f=Path(__file__).with_name('pvbs_pure_control.json')
if args.generate:f.write_text(json.dumps(out,indent=2)+'\n')
else:assert out==json.loads(f.read_text())
print('PASS PVBS pure dual exact control',len(rows),'cases')
