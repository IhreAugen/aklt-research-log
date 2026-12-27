"""Exact adjacent-projector baseline and one-particle upper comparison."""
import json,itertools
from fractions import Fraction as F
import numpy as np,sympy as sy
D=325
h=np.zeros((9,9),np.int64);h[4,4]=h[8,8]=D
for i,j,a,b in [(0,1,3,2),(0,2,2,1),(1,2,4,3)]:
 v=np.zeros(9,np.int64);v[3*i+j]=b;v[3*j+i]=-a
 h+=np.outer(v,v)*(D//(a*a+b*b))
assert np.array_equal(h@h,D*h)
P=np.kron(h,np.eye(3,dtype=np.int64));Q=np.kron(np.eye(3,dtype=np.int64),h)
S=25*(P@Q+Q@P)+12*D*(P+Q)
blocks=list(itertools.product(range(3),repeat=3));count=0;zero=0;witness=[]
# Full 27-dimensional positive operator via number-preserving sectors.
for a in range(4):
 for b in range(4-a):
    ix=[i for i,s in enumerate(blocks) if s.count(1)==a and s.count(2)==b]
    if not ix:continue
    outside=[i for i in range(27) if i not in ix]
    assert not S[np.ix_(ix,outside)].any()
    M=sy.Matrix(S[np.ix_(ix,ix)].tolist())
    for k in range(1,len(ix)+1):
       for I in itertools.combinations(range(len(ix)),k):
          v=M.extract(I,I).det();assert v>=0;count+=1;zero+=v==0
    # eigenvalue 13/25 of P+Q is equivalent to scaled integer eigenvalue 169.
    W=sy.Matrix((P+Q)[np.ix_(ix,ix)].tolist())-169*sy.eye(len(ix))
    for v in W.nullspace():
       full=sy.zeros(27,1)
       for i,x in zip(ix,v):full[i]=x
       assert sy.Matrix((P+Q).tolist())*full==169*full
       witness.append(dict(sector=[a,b],vector=[str(x) for x in full]))
assert witness
# On the single-particle uniform ring state species 1 has Δ=1-2*(3/2)/(1+(3/2)^2)=1/13.
assert 1-2*F(3,2)/(1+F(3,2)**2)==F(1,13)
print(json.dumps(dict(status='PASS exact adjacent projector baseline',principal_minors=count,zeros=int(zero),s='12/25',delta='1/25',witness=witness,one_particle_upper='1/13'),indent=2))
