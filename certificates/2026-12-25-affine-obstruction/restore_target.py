"""Bounded local target reconstruction attempt, not an archival claim."""
import anchor_compare as a
import numpy as np, json
from fractions import Fraction as F
from scipy.optimize import linprog
import time
Q0=a.A+np.tensordot(a.cs[1:],np.array(a.Ds),axes=(0,0))+(1+a.cs[0])*a.Z
P=a.Pnum.toarray()/12;D=np.array(a.Ds+[a.Z]);target=F('350036/1000000')
dd=float(target-a.dd)
# projected Q0 target, G lift separate. Minimize l_inf displacement relative to archived point.
def vec_cut(v,margin=1e-9):
 vg=v-a.P_G@v
 n=np.linalg.norm(vg)
 if n<1e-8:return None
 v=vg/n
 vals=np.einsum('i,kij,j->k',v,D,v,optimize=True)
 rhs=float(v@Q0@v)-dd*float(v@P@v)-margin
 return np.r_[vals,rhs]
cuts=[]
for val,j,r,v in a.spec(a.cs[1:],1+a.cs[0],8):
 z=vec_cut(v)
 if z is not None:cuts.append(z)
hist=[]
# units 1e-6 displacement; all directions unrestricted within minimization radius
for it in range(35):
 arr=np.array(cuts);V=arr[:,:35];rhs=arr[:,35]*1e6
 M=np.vstack((np.column_stack((-V,np.zeros(len(V)))),np.column_stack((np.eye(35),-np.ones(35))),np.column_stack((-np.eye(35),-np.ones(35)))))
 b=np.r_[rhs,np.zeros(70)]
 fit=linprog(np.r_[np.zeros(35),1.],A_ub=M,b_ub=b,bounds=[(None,None)]*35+[(0,None)],method='highs',options={'primal_feasibility_tolerance':1e-10,'dual_feasibility_tolerance':1e-9})
 if not fit.success:print('FAILED LP',fit.message);break
 x=fit.x[:35]*1e-6
 vals=a.spec(a.cs[1:]+x[:34],1+a.cs[0]+x[34],7,delta=float(target))
 lo=vals[0][0];row=dict(it=it,cut_count=len(cuts),displacement=float(max(abs(x))),min_eig=lo,coefficients=x.tolist());hist.append(row)
 print({k:v for k,v in row.items() if k!='coefficients'},flush=True)
 if lo>3e-10:
  print('NUMERIC POSITIVE',flush=True);break
 for val,j,r,v in vals:
  z=vec_cut(v)
  if z is not None:cuts.append(z)
(a.base/'restore_target_fit.json').write_text(json.dumps(dict(target=str(target),history=hist),indent=2))
