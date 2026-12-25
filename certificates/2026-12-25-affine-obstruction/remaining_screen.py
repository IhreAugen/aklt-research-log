import anchor_compare as a
import numpy as np,json
from scipy.optimize import linprog
from fractions import Fraction as F
import sympy as sy
prior=json.loads((a.base/'word_screen.json').read_text())
todo=[c['k'] for c in prior['cases'] if c['result']!='exact excluded']
Q=a.A+np.tensordot(a.cs[1:],np.array(a.Ds),axes=(0,0))+(1+a.cs[0])*a.Z;P=a.Pnum.toarray()/12
target=F('350036/1000000');dd=target-a.dd
def form(v,j,r):
 vg=v-a.P_G@v
 if np.linalg.norm(vg)<1e-7:return None
 vg=vg/np.linalg.norm(vg)
 return dict(j=j,r=r,v=vg,p=float(vg@P@vg),rhs=float(vg@Q@vg)-float(dd)*float(vg@P@vg))
seed=[]
for val,j,r,v in a.spec(a.cs[1:],1+a.cs[0],9):
 z=form(v,j,r)
 if z:seed.append(z)
for m in a.Ms+[a.Pnum,a.Bnum]:assert 100001000000000*max(np.abs(m).sum(axis=1).A1)<2**63
coefs=list(map(F,a.cert['coefficients']))
def exact(x):
 vi=np.rint(x['v']*1e7).astype(np.int64);n=int(vi@vi)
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
 z=F(out,a.zd*n);b0=(1-a.dd)*p+b+sum(c*g for c,g in zip(coefs[1:],dirs))+(1+coefs[0])*z
 return dict(spin=x['j'],reflection=x['r'],v=vi.tolist(),normsq=n,p=str(p),baseline=str(b0),directions=list(map(str,dirs)))
out=[]
for k in todo:
 cols=[0,1,k];data=seed.copy();history=[]
 result='inconclusive'
 for it in range(12):
  G=np.array([[float(d['v']@a.Ds[j]@d['v']) for j in cols] for d in data]);R=np.array([d['rhs'] for d in data])
  dual=linprog(R*1e8,A_eq=np.vstack((G.T,np.ones(len(data)))),b_eq=[0,0,0,1],bounds=(0,None),method='highs',options={'primal_feasibility_tolerance':1e-10,'dual_feasibility_tolerance':1e-10})
  if dual.success and dual.fun<-1e-4:
   ix=np.flatnonzero(dual.x>1e-9)
   if len(ix)!=4:print('nonbasic',k,it,len(ix),flush=True);break
   vs=[exact(data[i]) for i in ix];E=sy.Matrix([[sy.Rational(v['directions'][j]) for v in vs] for j in cols]+[[1]*len(vs)])
   try:y=list(map(F,map(str,E.inv()*sy.Matrix([0,0,0,1]))))
   except Exception as e:print('singular',k,it,e,flush=True);break
   p=sum(t*F(v['p']) for t,v in zip(y,vs));b=sum(t*F(v['baseline']) for t,v in zip(y,vs))
   if min(y)>0 and p>0 and b-dd*p<0:
    result='exact excluded';out.append(dict(k=k,result=result,history=history,support=ix.tolist(),vectors=vs,weights=list(map(str,y)),P=str(p),baseline=str(b),negative_residual=str(b-dd*p),cap=str(a.dd+b/p)))
    print('EXACT EXCLUDED',k,a.words[k],it,float(a.dd+b/p),flush=True)
    break
   print('failed exact certificate',k,it,flush=True);break
  # maximize lower test expectation with unlimited coordinates (if unbounded use explicit box only for proposal)
  # express coordinates in micro-units for numerical conditioning
  fit=linprog([0,0,0,-1],A_ub=np.column_stack((-G,np.ones(len(data)))),b_ub=R*1e6,bounds=[(None,None)]*4,method='highs',options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
  if not fit.success:
   fit=linprog([0,0,0,-1],A_ub=np.column_stack((-G,np.ones(len(data)))),b_ub=R*1e6,bounds=[(-1e4,1e4)]*3+[(None,None)],method='highs')
  if not fit.success:print('proposal solver failed',k,it,fit.message,flush=True);break
  x=a.cs[1:].copy();x[cols]+=fit.x[:3]*1e-6
  vals=a.spec(x,1+a.cs[0],9,delta=float(target))
  rec=dict(it=it,ncuts=len(data),dual=None if not dual.success else float(dual.fun)/1e8,coefficients=fit.x[:3].tolist(),cut_margin=float(fit.x[-1])*1e-6,actual_min=vals[0][0]);history.append(rec)
  print(k,a.words[k],rec,flush=True)
  if vals[0][0]>1e-9:result='positive numeric proposal';break
  for val,j,r,v in vals:
   z=form(v,j,r)
   if z:data.append(z)
 if result!='exact excluded':out.append(dict(k=k,result=result,history=history))
(a.base/'remaining_screen.json').write_text(json.dumps(dict(words=a.words,target=str(target),baseline=str(a.dd),cases=out),indent=2))
print('SUMMARY',[(a.words[c['k']],c['result']) for c in out],flush=True)
