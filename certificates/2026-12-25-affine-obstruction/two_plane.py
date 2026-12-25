import anchor_compare as a
from scipy.optimize import linprog
import numpy as np,json
from fractions import Fraction as F
from pathlib import Path
import itertools
Q=a.A+np.tensordot(a.cs[1:],np.array(a.Ds),axes=(0,0))+(1+a.cs[0])*a.Z
P=a.Pnum.toarray()/12
target=F('350036/1000000')
dd=target-a.dd
spec=a.spec(a.cs[1:],1+a.cs[0],9)
data=[]
for val,j,r,v in spec:
 g0=float(v@a.Ds[0]@v);g1=float(v@a.Ds[1]@v);p=float(v@P@v)
 rhs=float(v@Q@v)-float(dd)*p
 data.append(dict(lam=val,j=j,r=r,g0=g0,g1=g1,p=p,rhs=rhs,v=v))
# normalized on P; P=0 vectors can be omitted
G=np.array([[d['g0'],d['g1']] for d in data]);R=np.array([d['rhs'] for d in data]);Ps=np.array([d['p'] for d in data]);L0=R+float(dd)*Ps
dual=linprog(R*1e8,A_eq=np.vstack((G.T,np.ones(len(data)))),b_eq=[0,0,1],bounds=(0,None),method='highs',options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
print('dual',dual.message,dual.fun/1e8,flush=True)
idx=np.flatnonzero(dual.x>1e-8)
print('active',[(int(i),data[i]['j'],data[i]['r'],float(dual.x[i]),data[i]['lam']) for i in idx],flush=True)
# compute exact p,b,dirs,Z for selected invariant-space rounded vectors
def zexact(v):
 n=int(v@v);out=0
 for ii,vi in zip(a.ix,v):
  if not vi:continue
  for jj,vj in zip(a.ix,v):
   if not vj:continue
   z=0
   if ii//2187==jj//2187:z+=a.Z7.get((int(ii%2187),int(jj%2187)),0)
   if ii%3==jj%3:z-=a.Z7.get((int(ii//3),int(jj//3)),0)
   if z:out+=int(vi)*int(vj)*z
 return F(out,a.zd*n)
def exact(x):
 vi=np.rint(x['v']*1e7).astype(np.int64);n=int(vi@vi)
 assert 99999000000000<n<100001000000000
 vv=lambda m:int(vi@(m@vi))
 for m in a.Ms+[a.Pnum,a.Bnum]:assert n*max(np.abs(m).sum(axis=1).A1)<2**63
 p=F(vv(a.Pnum),12*n);b=F(vv(a.Bnum),72*n);dirs=[F(vv(M),s*n) for M,s in zip(a.Ms,a.denoms)]
 z=zexact(vi);coeff=list(map(F,a.cert['coefficients']))
 b0=(1-a.dd)*p+b+sum(c*g for c,g in zip(coeff[1:],dirs))+(1+coeff[0])*z
 return dict(spin=x['j'],reflection=x['r'],v=vi.tolist(),normsq=n,p=str(p),baseline=str(b0),direction0=str(dirs[0]),direction1=str(dirs[1]))
if dual.fun>=0 or len(idx)!=3:
 print('no 3-vector negative certificate from this pool');raise SystemExit
es=[exact(data[i]) for i in idx]
f0=[F(e['direction0']) for e in es];f1=[F(e['direction1']) for e in es]
y=[f0[1]*f1[2]-f0[2]*f1[1],f0[2]*f1[0]-f0[0]*f1[2],f0[0]*f1[1]-f0[1]*f1[0]]
y=[z/sum(y) for z in y]; assert min(y)>0 and sum(y)==1 and sum(x*s for x,s in zip(y,f0))==0 and sum(x*s for x,s in zip(y,f1))==0
pp=sum(s*F(e['p']) for s,e in zip(y,es));ll=sum(s*F(e['baseline']) for s,e in zip(y,es));cap=a.dd+ll/pp
print('exact cap',float(cap),str(cap),'target residual',float(ll-dd*pp),'weights',list(map(float,y)))
assert cap<target
out=dict(target=str(target),baseline=str(a.dd),plane='D([0]) and D([1]), all other public coefficients fixed',entries=es,weights=list(map(str,y)),P=str(pp),L0=str(ll),cap=str(cap),negative_residual=str(ll-dd*pp))
(a.base/'two_plane.json').write_text(json.dumps(out,indent=2))
