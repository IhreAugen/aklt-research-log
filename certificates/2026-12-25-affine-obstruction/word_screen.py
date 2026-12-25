import anchor_compare as a
import numpy as np, json
from scipy.optimize import linprog
from fractions import Fraction as F
import sympy as sy
Q=a.A+np.tensordot(a.cs[1:],np.array(a.Ds),axes=(0,0))+(1+a.cs[0])*a.Z
P=a.Pnum.toarray()/12
target=F('350036/1000000');dd=target-a.dd
spec=a.spec(a.cs[1:],1+a.cs[0],9)
Dstack=np.array(a.Ds)
data=[]
for val,j,r,v in spec:
 vals=np.einsum('i,kij,j->k',v,Dstack,v,optimize=True)
 p=float(v@P@v);rhs=float(v@Q@v)-float(dd)*p
 data.append(dict(lam=val,j=j,r=r,dirs=vals,p=p,rhs=rhs,v=v))
G=np.array([d['dirs'] for d in data]);R=np.array([d['rhs'] for d in data])
print('tests',len(data),flush=True)
# each addition to linear two-word plane; no coefficient box, equality on chosen 3 directions.
cases=[];needed=set()
for k in range(2,len(a.words)):
 js=[0,1,k]
 dual=linprog(R*1e8,A_eq=np.vstack((G[:,js].T,np.ones(len(data)))),b_eq=[0,0,0,1],bounds=(0,None),method='highs',options={'primal_feasibility_tolerance':1e-10,'dual_feasibility_tolerance':1e-10})
 if not dual.success:
  cases.append(dict(k=k,result='unknown',why=dual.message));continue
 if dual.fun>=-1e-4:
  cases.append(dict(k=k,result='not excluded',score=float(dual.fun)/1e8));continue
 ix=np.flatnonzero(dual.x>1e-9)
 if len(ix)!=4:
  cases.append(dict(k=k,result='nonbasic',score=float(dual.fun)/1e8,support=ix.tolist()));continue
 cases.append(dict(k=k,result='proposal',score=float(dual.fun)/1e8,support=ix.tolist(),weights=dual.x[ix].tolist()))
 needed.update(ix.tolist())
 print(k,a.words[k],cases[-1],flush=True)
print('needed',sorted(needed),flush=True)
# exact rounded vector contractions cached
coef=list(map(F,a.cert['coefficients']))
def exact(i):
 x=data[i];vi=np.rint(x['v']*1e7).astype(np.int64);n=int(vi@vi)
 assert 99999000000000<n<100001000000000
 vv=lambda m:int(vi@(m@vi))
 p=F(vv(a.Pnum),12*n);b=F(vv(a.Bnum),72*n);dirs=[F(vv(M),s*n) for M,s in zip(a.Ms,a.denoms)]
 out=0
 for ii,vm in zip(a.ix,vi):
  if not vm:continue
  for jj,vn in zip(a.ix,vi):
   if not vn:continue
   z=0
   if ii//2187==jj//2187:z+=a.Z7.get((int(ii%2187),int(jj%2187)),0)
   if ii%3==jj%3:z-=a.Z7.get((int(ii//3),int(jj//3)),0)
   if z:out+=int(vm)*int(vn)*z
 z=F(out,a.zd*n)
 b0=(1-a.dd)*p+b+sum(c*g for c,g in zip(coef[1:],dirs))+(1+coef[0])*z
 return dict(spin=x['j'],reflection=x['r'],v=vi.tolist(),normsq=n,p=str(p),baseline=str(b0),directions=list(map(str,dirs)))
for m in a.Ms+[a.Pnum,a.Bnum]:assert 100001000000000*max(np.abs(m).sum(axis=1).A1)<2**63
vs={i:exact(i) for i in sorted(needed)}
for c in cases:
 if c['result']!='proposal':continue
 cols=[0,1,c['k']];s=c['support']
 eq=sy.Matrix([[sy.Rational(vs[i]['directions'][j]) for i in s] for j in cols]+[[1]*len(s)])
 try:weights=list(eq.inv()*sy.Matrix([0,0,0,1]))
 except Exception as e:c['result']='singular';continue
 weights=list(map(F,map(str,weights)))
 if min(weights)<0:c['result']='nonpositive exact';continue
 p=sum(y*F(vs[i]['p']) for y,i in zip(weights,s));b=sum(y*F(vs[i]['baseline']) for y,i in zip(weights,s))
 if p<=0 or b-dd*p>=0:c['result']='not excluded exact';continue
 c.update(result='exact excluded',weights=list(map(str,weights)),P=str(p),baseline=str(b),cap=str(a.dd+b/p),negative_residual=str(b-dd*p))
 print('EXACT',c['k'],a.words[c['k']],float(a.dd+b/p),flush=True)
out=dict(target=str(target),baseline=str(a.dd),words=a.words,cases=cases,vectors={str(i):x for i,x in vs.items()})
(a.base/'word_screen.json').write_text(json.dumps(out,indent=2))
print('summary', {x:sum(c['result']==x for c in cases) for x in set(c['result'] for c in cases)},flush=True)
