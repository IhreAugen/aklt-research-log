"""Exact countercheck: rounded four-mode subspace is PSD but whole proposed matrix is not.
The independent prior verifier replays every expectation by direct Clebsch/marginal actions.
No family exclusion; only these particular finite numerical proposals are refuted.
"""
import json,sys,itertools,math
from pathlib import Path
from fractions import Fraction as F
import numpy as np
import sympy as sy
base=Path(__file__).resolve().parent;sys.path.insert(0,str(base/'replay'))
import anchor_compare as a
import replay_exact as independent
reference=list(map(F,a.cert['coefficients'][1:]))+[1+F(a.cert['coefficients'][0])]; C=np.array(list(map(float,reference)));D=len(a.ix)
# Exact restricted M=0 rational Z matrix assembled from two tensor selection groups, as in original builder.
z_i=[];z_j=[];z_v=[]
for i,ii in enumerate(a.ix):
 for j,jj in enumerate(a.ix):
  z=0
  if ii//2187==jj//2187:z+=a.Z7.get((int(ii%2187),int(jj%2187)),0)
  if ii%3==jj%3:z-=a.Z7.get((int(ii//3),int(jj//3)),0)
  if z:z_i.append(i);z_j.append(j);z_v.append(z)
z_i=np.array(z_i);z_j=np.array(z_j);z_v=np.array(z_v,dtype=object)
print('exact Z nnz',len(z_i),flush=True)
rows=[int(np.abs(M).sum(axis=1).max()) for M in a.Ms+[a.Pnum,a.Bnum]]
def entry(vi):
 n=int(vi@vi);assert n*max(rows)<2**63 and n*6**4*4<2**63
 vv=lambda M:int(vi@(M@vi))
 p=F(vv(a.Pnum),12*n);b=F(vv(a.Bnum),72*n);ds=[F(vv(M),s*n) for M,s in zip(a.Ms,a.denoms)]
 zz=F(int(z_v@(vi[z_i]*vi[z_j]).astype(object)),a.zd*n);ds.append(zz)
 b0=(1-a.dd)*p+b+sum(c*d for c,d in zip(reference,ds));e=dict(v=vi.tolist(),normsq=n,p=str(p),baseline=str(b0),directions=list(map(str,ds)))
 return e

def evalentry(e,c):
 r=independent.replay(e);return (r['b0']+sum((cc-rr)*dd for cc,rr,dd in zip(c,reference,r['ds'])))*e['normsq']

def replay(path):
 doc=json.loads(path.read_text());cases=[]
 for case in doc['cases']:
  c=list(map(F,case['coefficients_absolute']));N=4
  diag=[evalentry(e,c) for e in case['low_vectors']];assert min(diag)>0
  M=[[F(0) for j in range(N)] for i in range(N)]
  for i in range(N):M[i][i]=diag[i]
  for rec in case['sum_vectors']:
   i,j=rec['indices'];e=rec['entry'];assert e['v']==[x+y for x,y in zip(case['low_vectors'][i]['v'],case['low_vectors'][j]['v'])]
   M[i][j]=M[j][i]=(evalentry(e,c)-diag[i]-diag[j])/2
  minors=[F(str(sy.Matrix([[sy.Rational(x) for x in r[:k]] for r in M[:k]]).det())) for k in range(1,N+1)]
  negative=evalentry(case['heldout'],c);assert min(minors)>0 and negative<0
  assert list(map(str,minors))==case['leading_minors'] and str(negative)==case['heldout_expectation_unnormalized']
  ray=negative/case['heldout']['normsq'];assert str(ray)==case['heldout_rayleigh']
  cases.append(dict(omitted=case['omit'],low_diagonal_min=float(min(F(v,e['normsq']) for v,e in zip(diag,case['low_vectors']))),negative_rayleigh=float(ray))); print('PASS exact low compression positive / full negative',cases[-1],flush=True)
 return cases
if len(sys.argv)>1 and sys.argv[1]=='--replay':replay(base/'exact_low_holdout.json');sys.exit(0)
low=[r for r in a.spec(C[:34],C[34],1) if r[0]<1e-7];assert len(low)==4
lv=[np.rint(r[3]*1e7).astype(np.int64) for r in low];lowE=[entry(v) for v in lv];sumE=[dict(indices=[i,j],entry=entry(lv[i]+lv[j])) for i,j in itertools.combinations(range(4),2)];cases=[]
# These are already failed bounded attempts, not new optimization. Frozen two largest failed groups.
for group in ["13_16_17_28_29","13_16_17_27_28_29"]:
 f=json.loads((base/f'omit_{group}_refit.json').read_text());c=list(map(F,f['coefficients_absolute']));cf=np.array(list(map(float,c)));held=a.spec(cf[:34],cf[34],1)[0];he=entry(np.rint(held[3]*1e7).astype(np.int64));
 diag=[evalentry(e,c) for e in lowE];assert min(diag)>0
 M=[[F(0) for j in range(4)] for i in range(4)];
 for i in range(4):M[i][i]=diag[i]
 for rec in sumE:
  i,j=rec['indices'];M[i][j]=M[j][i]=(evalentry(rec['entry'],c)-diag[i]-diag[j])/2
 minors=[F(str(sy.Matrix([[sy.Rational(x) for x in r[:k]] for r in M[:k]]).det())) for k in range(1,5)];negative=evalentry(he,c);assert min(minors)>0 and negative<0
 cases.append(dict(omit=f['omit'],coefficients_absolute=f['coefficients_absolute'],low_vectors=lowE,sum_vectors=sumE,heldout=he,leading_minors=list(map(str,minors)),heldout_expectation_unnormalized=str(negative),heldout_rayleigh=str(negative/he['normsq'])))
path=base/'exact_low_holdout.json';path.write_text(json.dumps(dict(cases=cases),indent=2)+'\n');replay(path)
