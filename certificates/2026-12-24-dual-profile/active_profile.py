import numpy as np,json
from itertools import product
from pathlib import Path
from scipy.linalg import eigh
p=Path(__file__).resolve().parent
N=14
# source vector order matches least ternary representative with alternating orbit
z=json.loads((p/'vector.json').read_text()); arr=np.zeros(3**N,dtype=np.int64)
seen=np.zeros(3**N,dtype=bool); count=0
# enumerate M=0 via permutations? vectorized base ternary digit sums
inds=np.arange(3**N,dtype=np.int32); t=inds.copy(); sums=np.zeros(len(t),np.uint8)
for _ in range(N):sums+=(t%3).astype(np.uint8);t//=3
for i in inds[sums==N]:
 if seen[i]:continue
 orb=[];j=i
 while True:
  orb.append(j);j=(j//3)+(j%3)*3**(N-1)
  if j==i:break
 seen[orb]=True
 if len(orb)%2==0:
  arr[orb]=np.asarray([z[count]*(-1)**k for k in range(len(orb))]);count+=1
assert count==len(z)
assert int(arr@arr)==99999989206224
m=8; n=6
ind8=np.array([i for i,w in enumerate(product((1,0,-1),repeat=m)) if sum(w)==0])
ind6=np.array([i for i,w in enumerate(product((1,0,-1),repeat=n)) if sum(w)==0])
X=arr.reshape(3**m,3**n)[np.ix_(ind8,ind6)]
A={1: np.array([[0,2],[0,0]]),0:np.diag([-1,1]),-1:np.array([[0,0],[-1,0]])}
G=[]
for w in product((1,0,-1),repeat=m):
 if sum(w)!=0:continue
 a=np.eye(2,dtype=np.int64)
 for j in w:a=a@A[j]
 G.append(a.diagonal())
G=np.asarray(G)
B=G.T@G
assert np.array_equal(B,[[3281,1],[1,3281]])
QX=X-G@np.linalg.solve(B,G.T@X)
S=int(arr@arr);C=(QX.T@QX)/S
lam,vec=eigh(C)
print("trace",sum(lam),"top eigenweights",lam[-20:][::-1])
for alpha in [1e-2,3e-3,1e-3,3e-4,1e-4,3e-5,1e-5,1e-6]:
 print(alpha,sum(lam>alpha))
np.savez(p/'dual_profile_data.npz', X=X,G=G,lam=lam,vec=vec)
from scipy import sparse
from fractions import Fraction as F
sz=np.diag([1,0,-1]);e=np.diag([1,1],1)
m2=np.kron(sz,sz)+np.kron(e,e.T)+np.kron(e.T,e);bond=m2@m2+3*m2+2*np.eye(9,dtype=np.int64)
eye=lambda n:sparse.eye(3**n,dtype=np.int64,format='csr')
weights=[-1,4,-3,0,-3,4,-1]
D=sum(c*sparse.kron(sparse.kron(eye(j),sparse.csr_matrix(bond)),eye(6-j),format='csr') for j,c in enumerate(weights) if c)
rs8=np.array([sum(w) for w in product((1,0,-1),repeat=8)])
rs6=np.array([sum(w) for w in product((1,0,-1),repeat=6)])
full=arr.reshape(3**8,3**6)
sector=[]
for m in range(-6,7):
 ia=np.flatnonzero(rs8==m);ib=np.flatnonzero(rs6==-m)
 X0=full[np.ix_(ia,ib)]
 M=D[ia][:,ia]
 trace=int((X0*(M@X0)).sum()); mass=int((X0*X0).sum())
 sector.append((m,trace,mass))
 if mass: print("M",m,"direction",float(F(trace,6*S)),"mass",float(F(mass,S)))
assert sum(s[1] for s in sector)==0 and sum(s[2] for s in sector)==S
(p/'full_M_direction.json').write_text(json.dumps(sector))
