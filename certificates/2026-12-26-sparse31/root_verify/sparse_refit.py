"""Simultaneous deletion with jointly optimized remaining coefficients; no claims of optimality."""
import sys,itertools,json,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent/'replay'))
import anchor_compare as a
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix
from fractions import Fraction as F
D=np.array(a.Ds+[a.Z]); Ds=[M/s for M,s in zip(a.Ms,a.denoms)]+[csr_matrix(a.Z)];
C=np.r_[a.cs[1:],1+a.cs[0]]; Q=a.A+np.tensordot(C,D,axes=(0,0));
base=Path(__file__).parent; omit=list(map(int,sys.argv[1].split(',')));maxiter=int(sys.argv[2]); tag='omit_'+('_'.join(map(str,omit)))
free=[i for i in range(35) if i not in omit]; K=C.copy(); K[omit]=0.; Qdrop=a.A+np.tensordot(K,D,axes=(0,0));
V0=np.array([r[3] for r in a.spec(C[:34],C[34],9)]+[r[3] for r in a.spec(K[:34],K[34],9)])
def cuts(V):
 G=np.array([np.sum(V*(Ds[i]@V.T).T,axis=1) for i in free]).T
 A=np.sum(V*(V@Qdrop),axis=1);return A,G
A,G=cuts(V0);margin=7.5e-10; hist=[];best=-1.;bestc=K.copy();t0=time.time()
for it in range(maxiter):
 n=len(free);scale=1e6
 M=np.vstack((np.column_stack((-G,np.zeros(len(G)))),np.column_stack((np.eye(n),-np.ones(n))),np.column_stack((-np.eye(n),-np.ones(n)))))
 b=np.r_[(A-margin)*scale,np.zeros(2*n)]
 fit=linprog(np.r_[np.zeros(n),1.],A_ub=M,b_ub=b,bounds=[(None,None)]*n+[(0,None)],method='highs',options={'primal_feasibility_tolerance':1e-10,'dual_feasibility_tolerance':1e-10})
 if not fit.success:print('LP failed',fit.message,flush=True);break
 c=K.copy();c[free]+=fit.x[:n]/scale
 # exact decimal rounding for final candidate, recheck
 rcoeff=[F(round(float(v)*10**12),10**12) for v in c];c=np.array(list(map(float,rcoeff)))
 vals=a.spec(c[:34],c[34],5);lo=vals[0][0]
 if lo>best:best=lo;bestc=rcoeff
 row=dict(it=it,cut_count=len(G),displacement=float(max(abs(c[free]-K[free]))),min_eig=lo,spin=vals[0][1],reflection=vals[0][2]);hist.append(row); print(row,flush=True)
 if lo>2e-10:break
 va,vg=cuts(np.array([r[3] for r in vals]));A=np.r_[A,va];G=np.vstack((G,vg))
(base/f'{tag}_refit.json').write_text(json.dumps(dict(omit=omit,words=a.words+['Z7'],history=hist,best_eigenvalue=best,coefficients_absolute=list(map(str,bestc)),stop='numeric positive' if best>2e-10 else 'bounded inconclusive',elapsed=time.time()-t0),indent=2)+'\n')
print('STOP',best,time.time()-t0,flush=True)
