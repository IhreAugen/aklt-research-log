import anchor_compare as a
import numpy as np,json
from fractions import Fraction as F
Q=a.A+np.tensordot(a.cs[1:],np.array(a.Ds),axes=(0,0))+(1+a.cs[0])*a.Z
D=a.Ds[0]-3*a.Ds[1]
P=a.Pnum.toarray()/12
target=F('350036/1000000')
dd=target-a.dd
spec=a.spec(a.cs[1:],1+a.cs[0],9)
data=[]
for val,j,r,v in spec:
 g=float(v@D@v);p=float(v@P@v);rhs=val-float(dd)*p;t=-rhs/g if g!=0 else 0
 data.append((val,j,r,g,p,rhs,t,v))
print('target',float(dd),'test_count',len(data))
for aa in data[:15]:print('low', list(aa[:-1]))
# get all lower and upper constraints for t real
low=max([x for x in data if x[3]>1e-10],key=lambda x:x[6]);hi=min([x for x in data if x[3]<-1e-10],key=lambda x:x[6]);print('max t lower',low[:-1],'min t upper',hi[:-1])
# q at δ is q0−dδ P+tD. Need compute exact expectations and lower/upper bounds.
def zexact(v):
 n=int(v@v);out=0
 # group by first and last; sum exact integers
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
 vi=np.rint(x[-1]*1e7).astype(np.int64);n=int(vi@vi);assert 99999000000000<n<100001000000000
 vv=lambda m:int(vi@(m@vi))
 # overflow check using norm upper bound on integer word operator plus bound each absolute sum
 for m in a.Ms+[a.Pnum,a.Bnum]:
  assert n*max(np.abs(m).sum(axis=1).A1)<2**63
 p=F(vv(a.Pnum),12*n);b=F(vv(a.Bnum),72*n);dirs=[F(vv(M),s*n) for M,s in zip(a.Ms,a.denoms)]
 z=zexact(vi);coeff=list(map(F,a.cert['coefficients']))
 b0=(1-a.dd)*p+b+sum(c*g for c,g in zip(coeff[1:],dirs))+(1+coeff[0])*z
 b1=b0-dd*p;g=dirs[0]-3*dirs[1];tt=-b1/g
 print('EXACT',x[1],x[2],float(b0),float(p),float(b1),float(g),float(tt),flush=True)
 return dict(spin=x[1],reflection=x[2],v=vi.tolist(),normsq=n,p=str(p),baseline=str(b0),direction=str(g),rhs=str(b1),limit=str(tt))
l=exact(low);h=exact(hi)
out=dict(target=str(target),baseline=str(a.dd),direction='D([0])-3D([1])',low=l,high=h,numerical_modes=[dict(lam=x[0],spin=x[1],reflection=x[2],direction=x[3],P=x[4],target_rhs=x[5],limit=x[6]) for x in data])
print('exact contradiction:',F(l['limit'])>F(h['limit']))
(a.base/'direction_holdout.json').write_text(json.dumps(out,indent=2))
