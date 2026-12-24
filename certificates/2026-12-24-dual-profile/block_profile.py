from pathlib import Path
import numpy as np
from scipy import sparse
from scipy.linalg import eigh
from itertools import product
p=Path(__file__).resolve().parent
with np.load(p/'dual_profile_data.npz') as ar: X,G=[ar[a] for a in ['X','G']]
Y=X-G@np.linalg.solve(G.T@G,G.T@X)
rows=list(product((1,0,-1),repeat=8)); m0=[w for w in rows if sum(w)==0];m1=[w for w in rows if sum(w)==1]; inds={w:i for i,w in enumerate(m1)}
I=[];J=[]
for j,w in enumerate(m0):
 for k,a in enumerate(w):
  if a<1:I.append(inds[w[:k]+(a+1,)+w[k+1:]]);J.append(j)
Sp=sparse.csr_matrix((np.ones(len(I),dtype=np.int64),(I,J)),shape=(len(m1),len(m0)))
C=2*(Sp.T@Sp)
rev=np.array([m0.index(w[::-1]) for w in m0])
S=99999989206224
for j in range(9):
 Z=Y
 for l in range(9):
  if l==j:continue
  Z=(C@Z-l*(l+1)*Z)/(j*(j+1)-l*(l+1))
 for r in (-1,1):
  T=(Z+r*Z[rev,:])/2
  vals,vs=eigh(T.T@T/S)
  if vals[-1]>1e-7:
   print(j,r,'tr',sum(vals),'top',vals[-4:][::-1])
from fractions import Fraction as F
import json
# C with exact bigint matvec
def mv(v):
    return np.array([sum(int(C.data[t])*v[C.indices[t]] for t in range(C.indptr[i],C.indptr[i+1])) for i in range(C.shape[0])],dtype=object)
Go=G.astype(object); Xo=X.astype(object)
g=G.T@G;det=int(g[0,0]*g[1,1]-g[0,1]*g[1,0]);adj=np.array([[int(g[1,1]),-int(g[0,1])],[-int(g[1,0]),int(g[0,0])]],dtype=object)
certificate=[]
for j,r,alpha in [(0,1,F(23,1000)),(1,-1,F(108,1000)),(2,1,F(83,1000))]:
  Z=Y
  for l in range(9):
    if l==j:continue
    Z=(C@Z-l*(l+1)*Z)/(j*(j+1)-l*(l+1))
  T=(Z+r*Z[rev,:])/2
  vals,vs=eigh(T.T@T/S)
  vv=T@vs[:,-1];vv/=np.linalg.norm(vv)
  v=np.array([int(round(x*10**7)) for x in vv],dtype=object);v=v+r*v[rev]
  for l in range(9):
    if l==j:continue
    v=mv(v)-l*(l+1)*v
  v=det*v-Go@adj@(Go.T@v)
  assert any(v) and not any(mv(v)-j*(j+1)*v) and not any(v-r*v[rev]) and not any(Go.T@v)
  Xv=Xo.T@v
  R=F(sum(x*x for x in Xv),S*sum(x*x for x in v))
  assert R>alpha
  certificate.append(dict(spin=j,reflection=r,weight_lower=str(alpha),exact_Rayleigh=str(R),v=[str(x) for x in v]))
H1=210074218513656;H2=441311862167932;O=120559768
tau=lambda delta:F(H2-O,36*S*14)-delta*F(H1,6*S*14)
base=tau(F(350036,10**6))
assert base>0;assert tau(F(350124,10**6))<0
for c in certificate:
 c['lambda_bound']=str(base/F(c['weight_lower']));print({k:v for k,v in c.items() if k not in ['v','exact_Rayleigh']},float(F(c['lambda_bound'])))
print('tau',base,float(base))
(p/'block_certificate.json').write_text(json.dumps(dict(base_tau=str(base),forbidden_tau=str(tau(F(350124,10**6))),certificate=certificate),indent=2))
