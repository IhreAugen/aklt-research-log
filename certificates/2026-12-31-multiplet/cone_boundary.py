"""Independent 393-dimensional seven-site endpoint audit for the rank-one cone correction."""
from fractions import Fraction as F
from pathlib import Path
from itertools import product,combinations
import numpy as np,scipy.sparse as sp,gzip,hashlib,json,math

def boundary_audit(root,rdir,E,O,local7,generate,sweep=False):
    src=json.loads((root/'certificates/2026-12-27-schur29/pass29/certificate.json').read_text())
    delta=F(src['delta']);coeff=list(map(F,src['coefficients']));words=src['basis_words']
    assert delta==F(3500357,10**7) and len(coeff)==len(words)+1 and sum(x!=0 for x in coeff)==29
    bulk=F(1,10**8);prefix='cone_'
    if sweep:
        result=json.loads((rdir/'target_sweep.json').read_text());bulk=F(result['selected_target']);prefix='sweep_'
        selected=next(x for x in result['records'] if F(x['target'])==bulk)
        cones=json.loads((rdir/selected['file']).read_text())
    else:cones=json.loads((rdir/'inverse_cone_candidate.json').read_text())
    d=cones['direction'];x=F(cones['coefficient'])
    full=list(product((1,0,-1),repeat=7));take=[i for i,s in enumerate(full) if sum(s)==0]
    idx={i:j for j,i in enumerate(take)};loc={w:i for i,w in enumerate(local7)}
    zero=np.array([loc[full[i]] for i in take]);size=len(zero);assert size==393
    rv=np.array([idx[sum((1-s)*3**k for k,s in enumerate(full[i]))] for i in take])
    # Independent construction of the spin-2 projector, in raw product order.
    vecs={2:{(1,1):1},1:{(1,0):1,(0,1):1},0:{(1,-1):1,(0,0):2,(-1,1):1},-1:{(-1,0):1,(0,-1):1},-2:{(-1,-1):1}}
    coords=list(product((1,0,-1),repeat=2));a2=np.zeros((9,9),np.int64)
    for i,p in enumerate(coords):
        m=sum(p);v=vecs[m];c=6 if abs(m)==2 else 3 if abs(m)==1 else 1
        for j,q in enumerate(coords):
            if q in v:a2[i,j]=c*v[p]*v[q]
    assert np.array_equal(a2@a2,6*a2) and np.trace(a2)==30
    eye=lambda n:sp.eye(3**n,dtype=np.int64,format='csr')
    bonds=[sp.kron(sp.kron(eye(j),a2),eye(5-j),format='csr')[take][:,take] for j in range(6)]
    rn=lambda A:int(np.abs(A).sum(axis=1).max())
    J=sum(bonds);assert rn(J)**2<2**62
    terms=[(F(1,72),J@J),(-delta/12,J)]
    raw=gzip.decompress((root/'data/z7.json.gz').read_bytes());assert hashlib.sha256(raw).hexdigest()==src['Z7_sha256']
    z=json.loads(raw);Z=np.zeros((size,size),object)
    for i,j,v in z['entries']:
        if i in idx and j in idx:Z[idx[i],idx[j]]=int(v)
    assert np.array_equal(Z,Z.T) and np.array_equal(Z[np.ix_(rv,rv)],-Z)
    zc=(1+coeff[0])/int(z['denominator'])
    MPS={1:np.array([[0,2],[0,0]],np.int64),0:np.diag([-1,1]),-1:np.array([[0,0],[-1,0]],np.int64)}
    G=[]
    for i in take:
        t=np.eye(2,dtype=np.int64)
        for m in full[i]:t=t@MPS[m]
        G.append(t.diagonal().tolist())
    G=np.array(G,dtype=np.int64);assert np.array_equal(G.T@G,[[1093,-1],[-1,1093]])
    assert all(not (h@G).any() for h in bonds)
    for c,w in zip(coeff[1:],words):
        assert 1<=len(w)<=4 and all(0<=j<6 for j in w)
        a=bonds[w[0]]
        for j in w[1:]:
            assert rn(a)*rn(bonds[j])<2**62
            a=a@bonds[j]
        a=a+a.T;terms.append((c/(2*6**len(w)),a-a[rv][:,rv]))
    eu=E[0][zero].astype(object)@np.array(d['even'],object);ov=O[0][zero].astype(object)@np.array(d['odd'],object)
    Y=np.outer(eu,ov)+np.outer(ov,eu);assert np.array_equal(Y[np.ix_(rv,rv)],-Y) and not (Y@G.astype(object)).any()
    assert int(eu@eu)==int(d['norm_even2']) and int(ov@ov)==int(d['norm_odd2'])
    # Same candidate at center and (if available) independently certified
    # reciprocal-scale interval endpoints. Affineness gives the whole interval.
    points=[('center',x)]
    fints=rdir/'cone_intervals.json'
    if fints.exists() and not sweep:
        rec=next(v for v in json.loads(fints.read_text())['directions'] if v['name']=='inverse_cone')
        lo,hi=map(F,rec['certified_scale_interval']);assert lo<x<hi
        points += [('interval_left',lo),('interval_right',hi)]
    pg=G.astype(object)@np.array([[1093,1],[1,1093]],object)@G.T
    lift=F(1,100*(1093**2-1));shift=F(1,50000);scale=2**43
    opden=math.lcm(zc.denominator,lift.denominator,shift.denominator,*[c.denominator for c,_ in terms])
    def inte(t):
        r=t*opden;assert r.denominator==1;return r.numerator
    B=Z*inte(zc)
    for c,M in terms:
        M=M.tocoo()
        for i,j,v in zip(M.row,M.col,M.data):B[i,j]+=inte(c)*int(v)
    assert np.array_equal(B,B.T) and not (B@G.astype(object)).any()
    B=B+pg*inte(lift)-np.eye(size,dtype=object)*inte(shift)
    fstore=rdir/(prefix+'boundary_factors.npz');rstore=rdir/(prefix+'boundary_result.json')
    factors={} if generate else dict(np.load(fstore,allow_pickle=False))
    recs=[]
    for name,v in points:
        yc=v/F(int(d['denominator']));den=math.lcm(opden,yc.denominator)
        Q=B*(den//opden)+Y*int(yc*den)
        if generate:factors[name]=np.rint(np.linalg.cholesky(np.asarray(Q,float)/float(den))*scale).astype(np.int64)
        L=factors[name];assert L.dtype==np.int64 and L.shape==(size,size)
        ll=L.astype(object);R=Q*scale**2-(ll@ll.T)*den
        error=F(max(map(int,np.abs(R).sum(axis=1))),den*scale**2)
        assert shift-error>F(19,10**6)
        recs.append(dict(name=name,coefficient=str(v),shift=str(shift),row_error=str(error),lower_margin=str(shift-error)))
        print('PASS rank-one open endpoint',name,'margin',float(shift-error),flush=True)
    # Recheck explicit half-unit pair counting for finite open chains.
    for m in range(6,121):
        weights={}
        def put(k,inc):weights[k]=weights.get(k,0)+inc
        for s in range(m-6):
            e=s+6
            for i in range(s,e+1):put((s,i),1);put((i,e),1)
        for s in [0,m-6]:
            for i in range(s,s+6):put((i,i),1)
            for i,j in combinations(range(s,s+6),2):put((i,j),1)
        assert all(weights.get((i,j),0)==(2 if j-i<=6 else 0) for i in range(m) for j in range(i,m))
    out=dict(delta=str(delta),base='2026-12-27-schur29/pass29',dimension=size,rank_one=True,records=recs,weight_regression='6 through 120 bonds',end_margin_lower='19/1000000',bulk_margin=str(bulk))
    assert bulk<F(19,3*10**6)
    if generate:
        np.savez_compressed(fstore,**factors);rstore.write_text(json.dumps(out,indent=2)+'\n')
    else:assert set(factors)=={x[0] for x in points} and out==json.loads(rstore.read_text())
    print('PASS both reflected open endpoint certificates; same bulk coefficient, no new fit',flush=True)
