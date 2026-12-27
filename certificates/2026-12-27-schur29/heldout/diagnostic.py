"""Post hoc held-out diagnosis; no reranking or optimization.
The relative high movement tests the condition under which frozen-high Schur is reliable.
"""
import json
from fractions import Fraction as F
from pathlib import Path
import numpy as np
from scipy.linalg import eigh
import pilot as p
base=Path(__file__).resolve().parent
doc=json.loads((base/'baseline.json').read_text());C=np.array([float(F(x)) for x in doc['coefficients']])
rank=json.loads((base/'rank_frozen.json').read_text());labels=rank['labels']
blocks=[];low=[]
for b in p.blocks:
    ev,U=eigh(b['A']+np.tensordot(C,b['Ds'],axes=1))
    pg=p.PG[np.ix_(b['ii'],b['ii'])]
    physical=[i for i,v in enumerate(U.T) if np.linalg.norm(pg@v)<1e-7]
    if not physical:continue
    k=physical[0] if b['label'] in labels else None
    high=[i for i in physical if i!=k]
    basis=U[:,(([k] if k is not None else [])+high)]
    ev=ev[(([k] if k is not None else [])+high)]
    ds=np.array([basis.T@d@basis for d in b['Ds']])
    offset=int(k is not None)
    block=dict(label=b['label'],low=offset,ev=ev,Ds=ds)
    blocks.append(block)
    if offset:low.append(block)
G=np.array([b['Ds'][:,0,0] for b in low])
def diagnose(dx):
    hmins=[];sch=[];lows=[];moves=[]
    for b in blocks:
        k=b['low'];Q=np.diag(b['ev'])+np.tensordot(dx,b['Ds'],axes=1)
        if len(Q)>k:
            H=Q[k:,k:]; h=float(eigh(H,subset_by_index=[0,0],eigvals_only=True)[0]);hmins.append((h,b['label']))
            w=b['ev'][k:]
            change=(H-np.diag(w))/np.sqrt(w[:,None]*w[None,:])
            move=float(np.max(abs(np.linalg.eigvalsh(change))));moves.append((move,b['label']))
            if k and h>0:
                x=Q[k:,0];sch.append((float(Q[0,0]-x@np.linalg.solve(H,x)),b['label']))
        if k:lows.append((float(Q[0,0]),b['label']))
    high_min=min(hmins)
    return dict(high_min=high_min,low_min=min(lows),schur_min=min(sch) if len(sch)==4 else None,
                relative_high_move=max(moves))
out={}
for pair,doc in [(tuple(r['pair']),r) for r in json.loads((base/'comparison.json').read_text())['results']]:
    keep=[i for i in range(12) if i not in pair];dx=np.zeros(12);dx[list(pair)]=-C[list(pair)]
    dx[keep]=np.linalg.lstsq(G[:,keep],-G@dx,rcond=None)[0]
    ls=diagnose(dx);best=diagnose(np.array([float(F(x)) for x in doc['coefficients']])-C)
    out[pair]=dict(pair=pair,low_response_candidate=ls,best_LP=best,actual=doc['best_eigenvalue'],repair=doc['repair']['status'])
r=[out[k] for k in out]
(base/'diagnostic.json').write_text(json.dumps(r,indent=2)+'\n')
for arm,groups in rank['rank'].items():
    ds=[out[tuple(x)] for x in groups]
    print(arm,'LS high invalid',sum(x['low_response_candidate']['high_min'][0]<0 for x in ds),'relative high median',np.median([x['low_response_candidate']['relative_high_move'][0] for x in ds]),'LP high invalid',sum(x['best_LP']['high_min'][0]<0 for x in ds),flush=True)
for r in out.values():
    print(r['pair'],'LS high',r['low_response_candidate']['high_min'],'relative',r['low_response_candidate']['relative_high_move'],'LP high',r['best_LP']['high_min'],'LP Schur',r['best_LP']['schur_min'],r['repair'],flush=True)
