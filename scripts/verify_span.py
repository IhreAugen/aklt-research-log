"""Exact ranks of the polynomial dictionaries used in the dual claim and current primal."""
import gzip,json
from itertools import product
from pathlib import Path
from fractions import Fraction
import numpy as np
import scipy.sparse as sp

ROOT=Path(__file__).resolve().parents[1]
spins=list(product((1,0,-1),repeat=8))
indices=[i for i,w in enumerate(spins) if sum(w)==0]
qidx={i:j for j,i in enumerate(indices)}
dim=len(indices)
D=np.diag([1,0,-1])
E=np.diag([1,1],1)
S=np.kron(D,D)+np.kron(E,E.T)+np.kron(E.T,E)
H=S@S+3*S+2*np.eye(9,dtype=np.int64)
ms=[sp.kron(sp.kron(sp.eye(3**i,dtype=np.int64),sp.csr_matrix(H)),sp.eye(3**(6-i),dtype=np.int64),format='csr')[indices][:,indices] for i in range(7)]
def word(w):
    r=ms[w[0]]
    for i in w[1:]:r=r@ms[i]
    return r+r.T
def mat(w):
    shift=lambda x:tuple(i+1 for i in x)
    ref=tuple(5-i for i in w)
    return (word(shift(w))-word(shift(ref))-word(w)+word(ref))*6**(4-len(w))
def gram(arr):
    bound=max(int(abs(m).sum(axis=1).max()) for m in arr)
    assert dim*bound**2<2**63
    return [[int(a.multiply(b).sum()) for b in arr] for a in arr]
def rank(M):
    a=[list(map(Fraction,row)) for row in M]
    r=0
    for j in range(len(a[0])):
        ii=next((i for i in range(r,len(a)) if a[i][j]),None)
        if ii is None:continue
        a[r],a[ii]=a[ii],a[r]
        p=a[r][j]
        for i in range(r+1,len(a)):
            if a[i][j]:
                f=a[i][j]/p
                a[i]=[x-f*y for x,y in zip(a[i],a[r])]
        r+=1
        if r==len(a):break
    return r
canon=lambda w:min(w,w[::-1])
def compress(words):
    words={canon(w) for w in words}
    return {w for w in words if w<canon(tuple(5-i for i in w))}
cubic=compress(w for n in (1,2,3) for w in product(range(6),repeat=n) if all(a!=b for a,b in zip(w,w[1:])))
cubic_basis=list(map(tuple,json.loads((ROOT/'data/cubic_basis.json').read_text())))
assert set(cubic_basis)<=cubic and rank(gram([mat(w) for w in sorted(cubic)]))==len(cubic_basis)==rank(gram([mat(w) for w in cubic_basis]))==26
two_bond=compress(w for w in product(range(6),repeat=4) if len(set(w))<=2 and all(a!=b for a,b in zip(w,w[1:])))
sets=[cubic | two_bond]
dual=json.loads((ROOT/'history/two-bond-quartic.json').read_text())
two_basis=list(map(tuple,dual['basis_words']))
assert set(two_basis)<=sets[0] and rank(gram([mat(w) for w in sorted(sets[0])]))==len(two_basis)==rank(gram([mat(w) for w in two_basis]))==28
latest=json.loads((ROOT/'certificates/2026-12-08-03500357/certificate.json').read_text())
latest_words=list(map(tuple,latest['basis_words']))
assert rank(gram([mat(w) for w in latest_words]))==34
a,b=80,160
z7=json.loads(gzip.decompress((ROOT/'data/z7.json.gz').read_bytes()))
Z={(i,j):int(x) for i,j,x in z7['entries']}
z=(Z.get((a%2187,b%2187),0) if a//2187==b//2187 else 0)-(Z.get((a//3,b//3),0) if a%3==b%3 else 0)
assert z!=0 and all(mat(w)[qidx[a],qidx[b]]==0 for w in cubic|two_bond|set(latest_words))
print(json.dumps({'status':'PASS','cubic_polynomial_rank':26,'two_bond_quartic_polynomial_rank':28,'latest_polynomial_rank':34,'Z7_coboundary_independent':True}))
