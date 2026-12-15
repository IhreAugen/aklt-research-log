"""Verify both open ends of the published eight-site AKLT certificate."""
import argparse
from fractions import Fraction as F
import gzip
import hashlib
from itertools import product, combinations
import json
import math
from pathlib import Path

import numpy as np
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[1]
CERT = ROOT / "certificates/2026-12-08-03500357"
OUT = ROOT / "certificates/2026-12-08-open-boundaries"
SHIFT = F(1, 50000)
SCALE = 2**42

def rebuild():
    source = json.loads((CERT / "certificate.json").read_text())
    delta = F(source["delta"])
    coeff = list(map(F, source["coefficients"]))
    words = source["basis_words"]
    assert delta == F(3500357, 10000000) and len(coeff) == len(words)+1 == 35
    spins = list(product((1, 0, -1), repeat=7))
    take = [i for i,s in enumerate(spins) if sum(s)==0]
    lookup = {i:j for j,i in enumerate(take)}
    rev = np.array([lookup[sum((1-s)*3**k for k,s in enumerate(spins[i]))]
                    for i in take])
    eye = lambda n: sp.eye(3**n,dtype=np.int64,format="csr")
    sz = np.diag([1,0,-1])
    step = np.diag([1,1],1)
    dot = np.kron(sz,sz)+np.kron(step,step.T)+np.kron(step.T,step)
    a2 = dot@dot + 3*dot + 2*np.eye(9,dtype=np.int64)
    assert np.array_equal(a2@a2, 6*a2)
    bonds = [sp.kron(sp.kron(eye(j), a2), eye(5-j), format="csr")[take][:,take]
             for j in range(6)]
    J = sum(bonds)
    terms = [(F(1,72),J@J),(-delta/12,J)]
    raw = gzip.decompress((ROOT / "data/z7.json.gz").read_bytes())
    assert hashlib.sha256(raw).hexdigest() == source["Z7_sha256"]
    z = json.loads(raw)
    Z = np.zeros((len(take),len(take)),dtype=object)
    for i,j,v in z["entries"]:
        if i in lookup and j in lookup:
            Z[lookup[i],lookup[j]] = int(v)
    assert np.array_equal(Z, Z.T)
    assert np.array_equal(Z[np.ix_(rev,rev)], -Z)
    zc = (1+coeff[0])/int(z["denominator"])
    MPS = {1:np.array([[0,2],[0,0]]),0:np.diag([-1,1]),-1:np.array([[0,0],[-1,0]])}
    G = []
    for i in take:
        t = np.eye(2,dtype=np.int64)
        for spin in spins[i]:
            t = t@MPS[spin]
        G.append(t.diagonal())
    G = np.array(G)
    assert G.shape == (393,2) and np.array_equal(G.T@G, [[1093,-1],[-1,1093]])
    for h in bonds:
        assert not (h@G).any()
    pg = G.astype(object)@np.array([[1093,1],[1,1093]],dtype=object)@G.T
    lift = F(1,100*(1093**2-1))
    for c,w in zip(coeff[1:],words):
        assert 1<=len(w)<=4 and all(0<=i<6 for i in w)
        a = bonds[w[0]]
        for i in w[1:]:
            a = a@bonds[i]
        a = a+a.T
        terms.append((c/(2*6**len(w)),a-a[rev][:,rev]))
    den = math.lcm(zc.denominator, lift.denominator, SHIFT.denominator,
                   *(a.denominator for a,_ in terms))
    def n(c):
        t = den*c
        assert t.denominator==1
        return t.numerator
    B = Z*n(zc)
    for c,M in terms:
        M = M.tocoo()
        for i,j,v in zip(M.row,M.col,M.data):
            B[i,j] += n(c)*int(v)
    assert np.array_equal(B,B.T) and not (B@G.astype(object)).any()
    shifted = B + pg*n(lift)-np.eye(B.shape[0],dtype=object)*n(SHIFT)
    return shifted, den, source

def check_pair_weights(max_bonds=120):
    # Count in half units; includes diagonal (the single-bond terms).
    for m in range(6,max_bonds+1):
        weights = {}
        def put(key,inc):
            weights[key] = weights.get(key,0)+inc
        for start in range(m-6):
            final = start+6
            for i in range(start,final+1):
                put((start,i),1)
                put((i,final),1)
        for s in [0,m-6]:
            for j in range(s,s+6):
                put((j,j),1)
            for i,j in combinations(range(s,s+6),2):
                put((i,j),1)
        for i in range(m):
            for j in range(i,m):
                assert weights.get((i,j),0)==(2 if j-i<=6 else 0)

def main():
    args=argparse.ArgumentParser()
    args.add_argument("--generate",action="store_true",help="Generate a candidate; replay exact verification on it.")
    p=args.parse_args()
    S, den, source = rebuild()
    path=OUT/"factor.npz"
    if p.generate:
        OUT.mkdir(parents=True,exist_ok=True)
        L=np.rint(np.linalg.cholesky(S.astype(float)/float(den))*SCALE).astype(np.int64)
        np.savez_compressed(path,L=L)
    with np.load(path,allow_pickle=False) as f:
        L=f["L"]
    assert L.shape == S.shape and L.dtype == np.int64
    # NumPy object multiplication below is exact Python-integer arithmetic.
    c=L.astype(object)
    residual=S*SCALE**2-(c@c.T)*den
    error=F(max(abs(residual).sum(axis=1)),den*SCALE**2)
    bulk=F(source["shift"])-F(source["row_error"])
    assert error < F(1,10**9)
    assert SHIFT-error > F(19,10**6)
    assert F(0)<bulk < F(19,3*10**6)
    check_pair_weights()
    print(json.dumps(dict(status="PASS exact left and reflected right boundaries",
        dimension=S.shape[0],shift=str(SHIFT),exact_row_error=str(error),
        row_error_decimal=float(error),end_margin_lower="19/1000000",
        bulk_margin_decimal=float(bulk),open_and_half_line_lower=str(F(source["delta"])+bulk),
        open_and_half_line_lower_decimal=float(F(source["delta"])+bulk),
        weight_regressions="6 through 120 bonds"),indent=2))

if __name__ == "__main__":
    main()
