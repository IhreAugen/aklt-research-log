"""Post-hoc anchor diagnostics for accepted guarded proposals.
Computes actual per-sector relative high bound and Schur complement.
Numeric diagnostics only; full exact factors are the certificate.
"""
from guarded_repair import *
old=json.loads((OLD/'comparison.json').read_text())
res=json.loads((HERE/'comparison.json').read_text());rows=[]
for r in res:
    pair=r['pair'];keep=[i for i in range(len(p.words)) if i not in pair]
    orig=next(z for z in old['results'] if z['pair']==pair)
    c0=np.array([float(F(x)) for x in orig['coefficients']]);c=np.array([float(F(x)) for x in r['guarded']['coef']])
    # Freeze the ORIGINAL anchor (not last rebased anchor) for uniform diagnostics.
    bs=anchor_blocks(c0,keep);x=(c[keep]-c0[keep])/STEP
    rec=[]
    for b in bs:
        if b['h']:
            H=np.eye(b['h'])+np.tensordot(x,b['dh'],axes=1);hmin=float(eigh(H,subset_by_index=[0,0],eigvals_only=True)[0])
        else:H=np.eye(0);hmin=1.
        if b['k']:
            L=b['lo']+np.tensordot(x,b['dl'],axes=1);R=b['R0']+np.tensordot(x,b['dr'],axes=1)
            assert hmin>0
            prod=R.T@R
            relative=L-prod/hmin
            dynamic=L-R.T@np.linalg.solve(H,R)
            eig=lambda M:float(eigh(M,subset_by_index=[0,0],eigvals_only=True)[0])
            rmin=eig(relative);dmin=eig(dynamic)
        else:rmin=dmin=None
        rec.append(dict(label=b['label'],low=b['k'],high=b['h'],relative_high=hmin,adaptive_schur_lower=rmin,actual_schur=dmin))
    amin=min(z['adaptive_schur_lower'] for z in rec if z['low'])
    dmin=min(z['actual_schur'] for z in rec if z['low'])
    hmin=min(z['relative_high'] for z in rec)
    print(pair,r['guarded']['actual'],hmin,amin,dmin,flush=True)
    rows.append(dict(pair=pair,actual=r['guarded']['actual'],original_anchor_high_min=hmin,adaptive_lower=amin,true_schur=dmin,sectors=rec))
(HERE/'adaptive_diagnostic.json').write_text(json.dumps(rows,indent=2)+'\n')
