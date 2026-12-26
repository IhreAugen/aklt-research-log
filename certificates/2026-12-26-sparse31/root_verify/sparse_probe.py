import sys,itertools,json,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent/'replay'))
import anchor_compare as a
import numpy as np
from scipy.linalg import eigh
from scipy.optimize import linprog
D=np.array(a.Ds+[a.Z]); C=np.r_[a.cs[1:],1+a.cs[0]]; Q=a.A+np.tensordot(C,D,axes=(0,0))
base=Path(__file__).parent
# Full 35 single-coordinate deletions. P_G lift retained, every block searched.
all_single=[]
for i in range(35):
    c=C.copy(); c[i]=0; vals=a.spec(c[:34],c[34],1); all_single.append(dict(cols=[i],min=vals[0][0],spin=vals[0][1],ref=vals[0][2]));print('single',all_single[-1],flush=True)
# Necessary screen using actual low modes of the public certificate and of the successful 1-deletion certificate.
V=np.array([r[3] for r in a.spec(C[:34],C[34],9)])
c1=C.copy();c1[16]=0;V=np.vstack((V,np.array([r[3] for r in a.spec(c1[:34],c1[34],9)])))
G=np.array([np.sum(V*(V@d),axis=1) for d in D]).T;A=np.sum(V*(V@Q),axis=1)
# All two-coordinate direct deletions, and triples from union of small individual negatives.
all_pairs=[]; candidatos=[]
for inds in itertools.combinations(range(35),2):
    bound=float(np.min(A-G[:,inds]@C[list(inds)]));r=dict(cols=inds,cut_min=bound)
    if bound< -1e-10:r['result']='negative necessary cut'
    else:
        c=C.copy();c[list(inds)]=0;vals=a.spec(c[:34],c[34],1);r.update(result='full spectra',min=vals[0][0],spin=vals[0][1],ref=vals[0][2]); print('pair',r,flush=True)
    all_pairs.append(r)
    if r.get('min',r['cut_min'])> -1e-6:candidatos.append(r)
print('pair outcomes',len(all_pairs),sum(x['result']=='full spectra' for x in all_pairs),flush=True)
near=[x['cols'][0] for x in all_single if x['min']>-1.1e-6]
all_triples=[]
for inds in itertools.combinations(near,3):
    bound=float(np.min(A-G[:,inds]@C[list(inds)]));r=dict(cols=inds,cut_min=bound)
    if bound< -1e-10:r['result']='negative necessary cut'
    else:
        c=C.copy();c[list(inds)]=0;vals=a.spec(c[:34],c[34],1);r.update(result='full spectra',min=vals[0][0],spin=vals[0][1],ref=vals[0][2]);print('triple',r,flush=True)
    all_triples.append(r)
print('triple outcomes',len(all_triples),sum(x['result']=='full spectra' for x in all_triples),'near',near,flush=True)
(base/'sparse_probe.json').write_text(json.dumps(dict(words=a.words+['Z7'],singles=all_single,pairs=all_pairs,triples=all_triples),indent=2))
