import anchor_compare as a
from scipy.optimize import minimize
from scipy.special import logsumexp
import numpy as np
from pathlib import Path
import json
# optimize log-sum-exp of all Q eigenvalues, exact vectors retained later
def smooth(x,t,anchored):
 cs=x[:34];z=x[-1] if anchored else 0.
 ls=[]; gs=[]
 for b in a.blocks:
  M=b['A']+np.tensordot(cs,b['D'],axes=(0,0))+z*b['Z']
  l,V=np.linalg.eigh(M)
  if anchored:
   Db=np.concatenate([b['D'],b['Z'][None]],axis=0)
  else:Db=b['D']
  # only lowest modes within logsum range
  k=np.count_nonzero(l-l[0]<40*t)
  ls.append(l[:k])
  gs.append(np.einsum('ik,mij,jk->km',V[:,:k],Db,V[:,:k],optimize=True))
 ls=np.concatenate(ls);gs=np.concatenate(gs)
 w=np.exp(-ls/t-logsumexp(-ls/t));return t*logsumexp(-ls/t),-(w@gs)
def run(anchored):
 x=np.r_[a.cs[1:],1+a.cs[0]] if anchored else a.cs[1:].copy()
 # use same temperature schedule, same iterations per stage
 his=[];vs=[]
 for t in [.02,.004,.001,.0002,.00005,.00001]:
  rr=minimize(smooth,x,jac=True,args=(t,anchored),method='L-BFGS-B',bounds=[(-4,4)]*34+([(-2,2)] if anchored else []),options={'maxiter':100,'gtol':1e-10,'ftol':1e-12,'maxls':20})
  x=rr.x
  vals=a.spec(x[:34],x[-1] if anchored else 0.,5)
  print(anchored,t,rr.fun,vals[0][0],rr.nit,rr.nfev,rr.message,flush=True)
  his.append(dict(t=t,objective=float(rr.fun),min_eig=vals[0][0],niter=rr.nit,nfev=rr.nfev,x=x.tolist()))
  vs.extend([a.cut(v) for _,_,_,v in vals])
 mode='anchored' if anchored else 'unanchored'
 (a.base/f'smooth_{mode}.json').write_text(json.dumps(his,indent=2))
 return x,vs
if __name__=='__main__':
 import sys
 x,vs=run(False)
 # full unrestricted dual LP on all cuts, exact if negative
 from scipy.optimize import linprog
 au,B,z=a.floats(vs,a.dd);eq=np.row_stack((B.T,np.ones(len(vs))))
 dual=linprog(au*1e4,A_eq=eq,b_eq=np.r_[np.zeros(B.shape[1]),1.],bounds=(0,None),method='highs',options={'dual_feasibility_tolerance':1e-9,'primal_feasibility_tolerance':1e-9})
 print('dual status',dual.message, None if not dual.success else dual.fun/1e4,flush=True)
 if dual.success:
  inds=np.flatnonzero(dual.x>1e-11)
  payload=dict(delta=str(a.dd),indices=inds.tolist(),y=[float(dual.x[i]) for i in inds],negative_objective=float(dual.fun)/1e4,
                 entries=[dict(p=str(vs[i]['p']),b=str(vs[i]['b']),c=list(map(str,vs[i]['c'])),v=vs[i]['v'].tolist(),z=vs[i]['z']) for i in inds])
  (a.base/'smooth_unanchored_dual.json').write_text(json.dumps(payload))
