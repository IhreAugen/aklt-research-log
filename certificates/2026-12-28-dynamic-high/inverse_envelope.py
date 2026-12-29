"""Post-hoc polynomial upper envelopes for the inverse perturbed high block.
Numeric high spectral interval estimates: not exact certificates.
"""
from guarded_repair import *
old=json.loads((OLD/'comparison.json').read_text());rs=json.loads((HERE/'comparison.json').read_text());out=[]
orders=[0,1,2,4,8,16,32]
for r in rs:
    pair=r['pair'];keep=[i for i in range(len(p.words)) if i not in pair]
    orig=next(z for z in old['results'] if z['pair']==pair)
    c0=np.array([float(F(x)) for x in orig['coefficients']]);c=np.array([float(F(x)) for x in r['guarded']['coef']])
    bs=anchor_blocks(c0,keep);x=(c[keep]-c0[keep])/STEP
    mins={k:1e99 for k in orders};exact=1e99;maxrate=0.
    for b in bs:
        if not b['k']:continue
        L=b['lo']+np.tensordot(x,b['dl'],axes=1);R=b['R0']+np.tensordot(x,b['dr'],axes=1)
        if b['h']:
            H=np.eye(b['h'])+np.tensordot(x,b['dh'],axes=1)
            eig=eigh(H,eigvals_only=True);a=.99*float(eig[0]);bb=1.01*float(eig[-1]);assert a>0
            T=np.eye(len(H))-H/bb;rate=1-a/bb;maxrate=max(maxrate,rate)
            # Upper envelope: H^-1 <= (1/b) sum_{j=0}^{m-1} T^j + (1/a) T^m,
            # starting m=0, i.e. simple relative scalar min bound.
            V=R.copy();acc=np.zeros((R.shape[1],R.shape[1]))
            ex=L-R.T@np.linalg.solve(H,R)
            for m in range(max(orders)+1):
                if m in orders:
                    P=acc+R.T@V/a
                    S=L-(P+P.T)/2
                    ev=float(eigh(S,subset_by_index=[0,0],eigvals_only=True)[0])
                    mins[m]=min(mins[m],ev)
                acc+=R.T@V/bb;V=T@V
        else:
            ex=L
            ev=float(eigh(ex,subset_by_index=[0,0],eigvals_only=True)[0])
            for m in orders:mins[m]=min(mins[m],ev)
        exact=min(exact,float(eigh(ex,subset_by_index=[0,0],eigvals_only=True)[0]))
    assert all(mins[b]>=mins[a]-1e-9 for a,b in zip(orders,orders[1:])),mins
    assert all(v<=exact+1e-9 for v in mins.values())
    row=dict(pair=pair,actual=r['guarded']['actual'],numeric_schur=exact,rate=maxrate,lower=mins,first_positive=next((m for m in orders if mins[m]>THRESH),None))
    print(row,flush=True);out.append(row)
(HERE/'inverse_envelope.json').write_text(json.dumps(out,indent=2)+'\n')
