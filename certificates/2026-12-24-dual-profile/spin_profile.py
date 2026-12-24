from pathlib import Path
import numpy as np
from scipy import sparse
from itertools import product
p=Path(__file__).resolve().parent
with np.load(p/'dual_profile_data.npz') as ar: X,G,lam,vec=[ar[a] for a in ['X','G','lam','vec']]
W=X-G@np.linalg.solve(G.T@G,G.T@X); W=W@vec[:,-20:]/np.sqrt(lam[-20:]*99999989206224)
W=W[:,::-1]
rows=list(product((1,0,-1),repeat=8)); m0=[w for w in rows if sum(w)==0];m1=[w for w in rows if sum(w)==1]; inds={w:i for i,w in enumerate(m1)}
I=[];J=[]
for j,w in enumerate(m0):
 for k,a in enumerate(w):
  if a<1:I.append(inds[w[:k]+(a+1,)+w[k+1:]]);J.append(j)
Sp=sparse.csr_matrix((np.full(len(I),2**.5),(I,J)),shape=(len(m1),len(m0)))
C=Sp.T@Sp
rev=np.array([m0.index(w[::-1]) for w in m0])
for i,v in enumerate(W.T):
 c=C@v; cv=np.vdot(v,c); res=np.linalg.norm(c-cv*v)
 print(i,lam[-1-i],cv,res,np.vdot(v,v[rev]))
print("top2 C",W[:,:2].T@(C@W[:,:2]))
