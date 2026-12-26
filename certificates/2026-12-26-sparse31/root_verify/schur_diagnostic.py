"""Numerical diagnostic, not proof: exact Schur criterion applied to all active blocks."""
import sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent/'replay'))
import anchor_compare as a
import numpy as np
from scipy.linalg import eigh,solve
from fractions import Fraction as F
base=Path(__file__).parent;C=np.r_[a.cs[1:],1+a.cs[0]]; blocks=[]
for b in a.blocks:
 D=b['D']; Z=b['Z'];Q=b['A']+np.tensordot(C[:34],D,axes=(0,0))+C[34]*Z
 e,U=eigh(Q); k=int(np.count_nonzero(e<1e-7)); rot=np.array([U.T@d@U for d in list(D)+[Z]])
 blocks.append(dict(j=b['spin'],r=b['refl'],e=e,k=k,D=rot));
print('active blocks',[(b['j'],b['r'],b['k'],b['e'][:b['k']].tolist()) for b in blocks if b['k']],flush=True)
assert sum(b['k'] for b in blocks)==4
rest=[]
def study(c,tag):
 dx=c-C; al=[]; hi=[]; true=[]; sch=[]; cor=[]; cn=[]
 for b in blocks:
  k=b['k'];Q=np.diag(b['e'])+np.tensordot(dx,b['D'],axes=(0,0));Q=(Q+Q.T)/2
  true.append((eigh(Q,subset_by_index=[0,0],eigvals_only=True)[0],b['j'],b['r']))
  H=Q[k:,k:];h=eigh(H,subset_by_index=[0,0],eigvals_only=True)[0] if len(H) else float('inf');hi.append((h,b['j'],b['r']))
  if k:
   L=Q[:k,:k];X=Q[k:,:k]; al.append((eigh(L,subset_by_index=[0,0],eigvals_only=True)[0],b['j'],b['r']))
   cn.append((float(np.linalg.norm(X,ord=2)),b['j'],b['r']))
   if h>1e-10:
    correction=X.T@solve(H,X,assume_a='pos');S=L-correction;sch.append((eigh(S,subset_by_index=[0,0],eigvals_only=True)[0],b['j'],b['r']));cor.append((float(np.linalg.norm(correction,ord=2)),b['j'],b['r']))
 cls='high negative' if min(hi)[0]<-1e-10 else 'high nonpositive/unresolved' if min(hi)[0]<=1e-10 else 'Schur negative' if min(sch)[0]<-1e-10 else 'Schur positive' if min(sch)[0]>1e-10 else 'tiny Schur unresolved'
 rec=dict(tag=tag,zeros=np.flatnonzero(c==0).tolist(),true_min=list(min(true)),low_diag_min=list(min(al)),high_min=list(min(hi)),max_coupling=list(max(cn)),schur_min=list(min(sch)) if len(sch)==len(al) else None,max_second_order=list(max(cor)) if len(cor)==len(al) else None,classification=cls)
 print(rec,flush=True);rest.append(rec)
 return rec
study(C,'public')
for j in range(35):
 c=C.copy();c[j]=0;study(c,f'drop {j}')
for group in [[13,16,17],[13,16,17,27,28,29],[25,16,2,20,33,10]]:
 c=C.copy();c[group]=0;study(c,'raw group '+str(group))
for f in base.glob('omit_*_refit.json'):
 doc=json.loads(f.read_text());c=np.array([float(F(x)) for x in doc['coefficients_absolute']]);study(c,'refit '+str(doc['omit']))
(base/'schur_diagnostic.json').write_text(json.dumps(dict(active=[dict(spin=b['j'],reflection=b['r'],count=b['k'],vals=b['e'][:b['k']].tolist()) for b in blocks if b['k']],records=rest),indent=2)+'\n')
