"""Rebuild the physical matrix and verify its dyadic factor using exact integer arithmetic."""
from pathlib import Path
from itertools import product
from fractions import Fraction as F
import argparse,gzip,json,hashlib,math,numpy as np,scipy.sparse as sp
root=Path(__file__).resolve().parent.parent/'root_verify/replay/prior/reference'
parser=argparse.ArgumentParser()
parser.add_argument('certificate',nargs='?',default='certificates/2026-12-08-03500357',type=Path)
args=parser.parse_args()
dpath=args.certificate if args.certificate.is_absolute() else root/args.certificate
cand=json.loads((dpath/'certificate.json').read_text())
delta=F(cand['delta'])
tau=F(cand['shift'])
basis=cand['basis_words']
coeff=list(map(F,cand['coefficients']))
assert len(basis)+1==len(coeff)
assert basis[:26]==json.loads((root/'data/cubic_basis.json').read_text())
assert all(1<=len(w)<=4 and all(0<=j<=5 for j in w) for w in basis)
ws=list(product((1,0,-1),repeat=8)); ix=[i for i,w in enumerate(ws) if sum(w)==0]
js={j:i for i,j in enumerate(ix)}
D=len(ix)
def eye(n):return sp.eye(3**n,dtype=np.int64,format='csr')
sz=np.diag([1,0,-1]); e=np.diag([1,1],1)
s=np.kron(sz,sz)+np.kron(e,e.T)+np.kron(e.T,e)
m=s@s+3*s+2*np.eye(9,dtype=np.int64)
assert (m@m==6*m).all() and np.trace(m)==30
hs=[sp.kron(sp.kron(eye(j),sp.csr_matrix(m)),eye(6-j),format='csr')[ix][:,ix] for j in range(7)]
def symword(w):
 a=hs[w[0]]
 for j in w[1:]:a=a@hs[j]
 return a+a.T
def cobound(w):
 mir=tuple(5-j for j in w)
 shift=lambda u:tuple(j+1 for j in u)
 return (symword(shift(w))-symword(shift(mir))-symword(w)+symword(mir))
z7=gzip.decompress((root/'data/z7.json.gz').read_bytes()); z=json.loads(z7)
assert hashlib.sha256(z7).hexdigest()==cand['Z7_sha256']
piece=[((1-delta)/12, hs[0]+hs[6])]
piece.extend((F(1,72),symword((j,e))) for e in [0,6] for j in range(7) if j!=e)
assert len(basis)==len(coeff)-1
piece.extend((c/(2*6**len(w)),cobound(w)) for c,w in zip(coeff[1:],basis))
zc=(1+coeff[0])/int(z['denominator'])
A={1: np.array([[0,2],[0,0]]),0:np.diag([-1,1]),-1:np.array([[0,0],[-1,0]])}
Gref=[]
for i in ix:
 a=np.eye(2,dtype=np.int64)
 for j in ws[i]:a=a@A[j]
 Gref.append(a.diagonal().tolist())
G=np.array(Gref,dtype=np.int64)
assert all(not (h@G).any() for h in hs)
assert np.array_equal(G.T@G,[[3281,1],[1,3281]])
gl=100*10764960
assert tau>0
penalty=F(cand['penalty'])
assert penalty==F(1,10000) and tau==F(1,1000000)
vs=[np.array(v,dtype=object) for v in cand['low_vectors']]
norms=[int(v@v) for v in vs]
assert norms==cand['low_norms'] and len(vs)==4
original=json.loads((root.parents[2]/'exact_low_holdout.json').read_text())
assert [v.tolist() for v in vs]==[e['v'] for e in original['cases'][0]['low_vectors']]
den=math.lcm(zc.denominator,gl,tau.denominator,*[a.denominator for a,m in piece],*[ (penalty/n).denominator for n in norms])
B=np.zeros((D,D),dtype=object)
def inte(a):
 r=den*a; assert r.denominator==1; return r.numerator
for a,m in piece:
 m=m.tocoo(); ai=inte(a)
 for i,j,x in zip(m.row,m.col,m.data): B[i,j]+=ai*int(x)
Zm={(i,j):int(v) for i,j,v in z['entries']}
zi=inte(zc)
# Each diagonal outer spin is an exact tensor selection; use index decomposition.
groups_first=[[a for a in ix if a//2187==b] for b in range(3)]
groups_last=[[a for a in ix if a%3==b] for b in range(3)]
for groups,off,sgn in [(groups_first,lambda x:x%2187,1),(groups_last,lambda x:x//3,-1)]:
 for group in groups:
  for i in group:
   for j in group:
    y=Zm.get((off(i),off(j)),0)
    if y: B[js[i],js[j]]+=sgn*zi*y
assert np.array_equal(B,B.T) and not (B@G.astype(object)).any()
B+=G@np.array([[3281,-1],[-1,3281]],dtype=object)@G.T*inte(F(1,gl))
# Exact rank-four penalty. For x perpendicular to G and all vs,
# this and the ground lift vanish identically.
for v,n in zip(vs,norms):
    B+=np.outer(v,v)*inte(penalty/n)
with np.load(dpath/'factor.npz',allow_pickle=False) as ar:
    L=ar['L']
sd=int(cand['factor_denominator'])
assert L.shape==(D,D) and L.dtype==np.int64 and sd>0
assert np.abs(L).max()<2**48
# Use radix 2^12 (four groups), different from builder's three groups.
# Each digit product and any partial sum satisfy the binary64 exact-integer bound.
base2=2**12
assert max(np.abs(L).sum(axis=0))<2**62 and D*(base2-1)**2<2**53
ds=[np.sign(L)*((np.abs(L)//base2**j)%base2) for j in range(4)]
assert np.array_equal(L,sum(d*base2**j for j,d in enumerate(ds)))
gram=np.zeros((D,D),object)
for i,u in enumerate(ds):
 for j in range(i,4):
  v=ds[j]
  q=(u.astype(np.float64)@v.T.astype(np.float64)).astype(np.int64).astype(object)
  if i!=j:q=q+q.T
  gram+=q*base2**(i+j)
res=(B-np.eye(D,dtype=object)*inte(tau))*sd**2-gram*den
err=F(int(max(np.abs(res).sum(axis=1))),den*sd**2)
assert err<tau

report=dict(status='PASS exact high complement',delta=str(delta),row_error=str(err),
            row_error_decimal=float(err),lifted_margin=str(tau-err),
            lifted_margin_decimal=float(tau-err),dimension=D,correction_terms=len(coeff),
            Z7_sha256=hashlib.sha256(z7).hexdigest())
print(json.dumps(report,indent=2))

