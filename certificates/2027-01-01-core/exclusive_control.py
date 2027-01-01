"""Exact 2x2 countercontrol for iterated independent channel splitting."""
import numpy as np,json
from pathlib import Path
from itertools import product
from fractions import Fraction as F

W=np.eye(2,dtype=np.int64)
E=[np.array([1,0]),np.array([1,1])]
O=[np.array([0,1]),np.array([1,-1])]
assert all(int(e@W@o)==0 for e,o in zip(E,O))
det=[]
for s,t in product((0,1),repeat=2):
    a=(E[0],O[0])[s];b=(E[1],O[1])[t]
    d=int(a[0]*b[1]-a[1]*b[0]);assert d!=0
    det.append(dict(choices=[s,t],determinant=d))
# Each simultaneous parity-null subspace is {0}. Yet W is nonzero
# positive and satisfies both cross constraints exactly.
r=dict(W=W.tolist(),cross_responses=[int(e@W@o)for e,o in zip(E,O)],
       simultaneous_kernel_intersections=det,conclusion='one exclusive channel PSD splitting is lossless; splitting two arbitrary channels simultaneously into common one-parity kernels can lose every feasible nonzero state')
p=Path(__file__).with_suffix('.json')
if __name__=='__main__':
    import sys
    if '--generate' in sys.argv:p.write_text(json.dumps(r,indent=2)+'\n')
    else:assert r==json.loads(p.read_text())
    print('PASS exact two-channel countercontrol')
