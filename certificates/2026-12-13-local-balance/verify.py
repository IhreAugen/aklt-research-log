"""Eight spin-1 sites: exact balanced-state, ground-excluded local energy.
Requires numpy and scipy. Cholesky/eigensolvers only propose integer witnesses;
all deciding inequalities are replayed in exact integers.
"""
from fractions import Fraction as F
from pathlib import Path
import argparse,json,math
import numpy as np
from scipy.linalg import cholesky,eigh
from propose import M,G

def mat(weights):
    return sum(w*m for w,m in zip(weights,M)).toarray().astype(np.int64)
n=len(G)
d=3281**2-1
Pnum=G@np.array([[3281,-1],[-1,3281]],dtype=np.int64)@G.T
assert not (Pnum@G-d*G).any()
# Independent CG construction of 6 P^(2), for all seven bonds in M=0.
from itertools import product
from scipy.sparse import eye,kron,csr_matrix
cgs=[([0],[1]),([1,3],[1,1]),([2,4,6],[1,2,1]),([5,7],[1,1]),([8],[1])]
a=np.zeros((9,9),dtype=np.int64)
for ids,c in cgs:
    vv=np.array(c)
    a[np.ix_(ids,ids)]+=np.outer(vv,vv)*(6//int(vv@vv))
ix=[i for i,m in enumerate(product((1,0,-1),repeat=8)) if sum(m)==0]
for i,m in enumerate(M):
    r=kron(kron(eye(3**i,dtype=np.int64),csr_matrix(a)),eye(3**(6-i),dtype=np.int64),format='csr')[ix][:,ix]
    assert (r!=m).nnz==0
w=[16,21,22,22,22,21,16] # denominator 20, sum numerator 140
target=F(39,100);tau=F(1,5000);scale=2**24
den=math.lcm(120,(1+target).denominator*d,(target+tau).denominator)
def num(x):
    q=x*den
    assert q.denominator==1
    return q.numerator
Knum=mat(w)*num(F(1,120))+Pnum*num((1+target)/d)-np.eye(n,dtype=np.int64)*num(target+tau)
path=Path(__file__).with_name('integer-witness.npz')
if not path.exists():
    L=cholesky(Knum.astype(float)/den,lower=True)
    L=np.rint(scale*L).astype(np.int64)
    O=mat([1]*7).astype(float)/6+2*Pnum.astype(float)/d
    eig,V=eigh(O,subset_by_index=(0,0))
    v=np.rint(10**6*V[:,0]).astype(np.int64)
    np.savez_compressed(path,L=L,v=v)
with np.load(path,allow_pickle=False) as f:L,v=f['L'],f['v']
assert L.dtype==v.dtype==np.int64 and L.shape==(n,n) and v.shape==(n,)
assert int(np.abs(L).max())<2**26 # n·2^52<2^63
raw=L@L.T
# Stronger exactness certificate for all scalar dot-product partial sums.
assert int(np.diag(raw).max())<2**53
if '--independent' in __import__('sys').argv:
    assert np.array_equal(raw,L.astype(float)@L.astype(float).T)
R=Knum.astype(object)*scale**2-raw.astype(object)*den
error=F(max(np.abs(R).sum(axis=1)),den*scale**2)
assert error<tau
# Upper bound on the unweighted matrix gap. Rational vector, projected exactly.
u=d*v.astype(object)-Pnum.astype(object)@v.astype(object)
assert not (G.T@u).any() and (u!=0).any()
rq=F(u@mat([1]*7).astype(object)@u,6*(u@u))
assert rq<F(19,50)
print(json.dumps(dict(dimension=n,projected_excited_lower=str(target),unweighted_gap_upper=str(rq),
    unweighted_gap_upper_decimal=float(rq),residual=str(error),residual_decimal=float(error),
    weights_numerator=w,weights_denominator=20),indent=2))
