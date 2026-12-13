"""Propose a four-weight balanced local excitation inequality."""
from itertools import product
import numpy as np
from scipy.sparse import eye,kron,csr_matrix
from scipy.sparse.linalg import eigsh
from scipy.optimize import minimize
words=list(product((1,0,-1),repeat=8))
ix=[i for i,w in enumerate(words) if sum(w)==0]
Z=np.diag([1,0,-1]);E=np.diag([1,1],1)
s=np.kron(Z,Z)+np.kron(E,E.T)+np.kron(E.T,E)
m=s@s+3*s+2*np.eye(9,dtype=np.int64)
assert (m@m==6*m).all()
M=[kron(kron(eye(3**j,dtype=np.int64),csr_matrix(m)),eye(3**(6-j),dtype=np.int64),format='csr')[ix][:,ix] for j in range(7)]
G=[]
A={1:np.array([[0,2],[0,0]]),0:np.diag([-1,1]),-1:np.array([[0,0],[-1,0]])}
for i in ix:
    a=np.eye(2,dtype=np.int64)
    for z in words[i]:a=a@A[z]
    G.append(a.diagonal())
G=np.asarray(G,dtype=np.int64)
assert np.array_equal(G.T@G,[[3281,1],[1,3281]]) and not any((a@G).any() for a in M)
if __name__=='__main__':
 H=[(M[j]+M[6-j])/6 for j in range(3)]+[M[3]/6]
 O=G@np.linalg.inv(G.T@G)
 from scipy.sparse.linalg import LinearOperator
 rng=np.random.default_rng(1);v=rng.normal(size=len(ix))
 def ev(w,n=1):
    x=sum(c*h for c,h in zip(w,H)).tocsr()
    F=LinearOperator(x.shape,matvec=lambda a:x@a+2*O@(G.T@a))
    lam,V=eigsh(F,k=n,which='SA',tol=1.e-10,v0=v)
    vec=V[:,0]
    return lam,-np.array([vec@h@vec for h in H])
 print('baseline',ev([1]*4,5)[0],flush=True)
 res=minimize(lambda w:(-ev(w)[0][0],ev(w)[1]),[1]*4,jac=True,bounds=[(.1,3.)]*4,
              constraints={'type':'eq','fun':lambda w:np.dot(w,[2,2,2,1])-7,'jac':lambda w:np.array([2.,2.,2.,1.])},
              method='SLSQP',options={'ftol':1e-11,'maxiter':100})
 print(res.x,res.fun,res.success,flush=True)
 for w in [[1.2,1.05,.85,.8],[1.15,1.05,.95,.7],[1.3,1,.9,.6],[1.25,.95,.9,.8],np.round(20*res.x)/20]:
    w=np.array(w);w[3]=7-2*sum(w[:3])
    print(w,ev(w,3)[0],flush=True)
