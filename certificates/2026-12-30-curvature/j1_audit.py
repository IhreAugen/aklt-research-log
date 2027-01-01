"""Unrestricted seven chosen j=1 directions, with old coefficients frozen.

Finite eigenvector cuts only; no assertion of exclusion from a numerical LP.
If independent rational weights annihilate all 7 directions and have negative
trace at target margin, certify the unrestricted affine family's obstruction.
"""
subset=[i for i,(j,_,_,_) in enumerate(numdirs) if j==1];assert len(subset)==7
# Preserve the directly assembled physical product-basis matrix before the LP
# generator reuses the symbol B for its cut coefficients.
Bdirect=B
# spin-filter normalizations may have reused the name den; reconstruct the
# original denominator from the initial assembled ingredients.
direct_den=math.lcm(zc.denominator,gl,*[a.denominator for a,m in piece])
assert Bdirect.shape==(D,D)
def moment(key,v):
    v=np.asarray(v,dtype=object);n=np.sum(T[key]*T[key],axis=0,dtype=np.int64).astype(object)
    N=int(v@(n*v));assert N>0
    a=F(int(v@M[key]@v),md*N)
    b=[F(int(v@numdirs[i][3][key]@v),numdirs[i][2]*N) for i in subset]
    return a,b
f=outdir/'j1_result.json'
if args.j1_generate:
    from scipy.linalg import eigh
    from scipy.optimize import linprog
    import sympy as sy
    mats={k:scaled(k) for k in low_keys}
    pool=[];hist=[];finished=False;exact_dual=None;best=None
    # Broaden the proposal box, but any dual certificate is box-free.
    for box in (0.03,0.1,1.0):
        xx=np.zeros(len(subset))
        for it in range(40):
            vals=[]
            for key,(a,Dm0) in mats.items():
                Dm=Dm0[subset];Q=a+np.einsum('i,ijk->jk',xx,Dm)
                ev,U=eigh(Q,subset_by_index=[0,0]);u=U[:,0]
                vals.append(float(ev[0]))
                n=np.sum(T[key]*T[key],axis=0,dtype=np.int64)
                v=np.rint(u/np.sqrt(n)*10**10).astype(np.int64)
                m0,mi=moment(key,v)
                pool.append(dict(key=list(key),v=v.tolist(),a=m0,b=mi))
            vmin=min(vals);hist.append(dict(box=box,it=it,min=vmin,coefficients=xx.tolist()))
            if best is None or vmin>best['min']:best=hist[-1]
            # LP dual is conservative finite set of exact necessary inequalities.
            A=np.array([float(w['a']) for w in pool])
            B=np.array([[float(v) for v in w['b']] for w in pool])
            scale=np.maximum(np.max(np.abs(B),axis=0),1e-12)
            du=linprog((A-float(target))*1e8,A_eq=np.vstack([np.ones(len(pool)),(B/scale).T]),
                 b_eq=np.r_[1.,np.zeros(len(subset))],bounds=(0,None),method='highs-ds',
                 options={'dual_feasibility_tolerance':1e-9,'primal_feasibility_tolerance':1e-9})
            if du.success and du.fun<-1e-5:
                ids=np.flatnonzero(du.x>1e-11);w=[pool[i] for i in ids]
                Z=sy.Matrix([[1]*len(w)]+[[sy.Rational(a['b'][i].numerator,a['b'][i].denominator) for a in w] for i in range(7)])
                rhs=sy.Matrix([1]+[0]*7)
                try:
                    sol,params=Z.gauss_jordan_solve(rhs)
                    if not params.rows:
                        weights=[F(int(z.p),int(z.q)) for z in sol]
                        if all(z>=0 for z in weights):
                            upper=sum(z*a['a'] for z,a in zip(weights,w))
                            if upper<target:
                                exact_dual=dict(weights=list(map(str,weights)),upper=str(upper),
                                    rays=[dict(key=a['key'],v=a['v']) for a in w])
                                print('PASS exact unrestricted j=1 selected-direction dual',float(upper),flush=True)
                                finished=True;break
                except ValueError:pass
            if vmin>=2e-8:
                print('j1-only numerical success; requires independent positive certificate',vmin,flush=True)
                finished=True;break
            # Primal cut proposal (bounds are not used in the dual).
            pr=linprog(np.r_[np.zeros(len(subset)),-1.],A_ub=np.column_stack([-B,np.ones(len(pool))]),b_ub=A,
                bounds=[(-box,box)]*len(subset)+[(None,None)],method='highs',
                options={'dual_feasibility_tolerance':1e-9,'primal_feasibility_tolerance':1e-9})
            if not pr.success:break
            nx=np.rint(pr.x[:-1]*1e12)/1e12
            if np.max(np.abs(nx-xx))<1e-12:break
            xx=nx
        print('j1 broadened box',box,'best',best['min'],'pool',len(pool),flush=True)
        if finished:break
    out=dict(subset=subset,target=str(target),best=best,history=hist,exact_dual=exact_dual)
    f.write_text(json.dumps(out,indent=2)+'\n')
else:
    out=json.loads(f.read_text());assert out['subset']==subset and F(out['target'])==target
if out['exact_dual'] is not None:
    d=out['exact_dual'];w=list(map(F,d['weights']))
    assert min(w)>=0 and sum(w)==1
    rays=[moment(tuple(a['key']),a['v']) for a in d['rays']]
    assert len(rays)==len(w)<=8
    assert all(sum(x*b[j] for x,(a,b) in zip(w,rays))==0 for j in range(7))
    U=sum(x*a for x,(a,b) in zip(w,rays))
    assert U==F(d['upper']) and U<target
    # Independent full product-basis contraction, not the compressed cache:
    # the direct 7-site construction has already compared every D(Y) entry.
    for witness,(a0,bs) in zip(d['rays'],rays):
        v=T[tuple(witness['key'])].astype(object)@np.array(witness['v'],dtype=object)
        N=int(v@v);assert N>0
        a=F(int(v@Bdirect@v),direct_den*N)
        assert a==a0
        for k,i in enumerate(subset):
            j,ss,op,zden=lowdirs[i]
            assert (j,ss,zden)==numdirs[i][:3]
            vmax=max(abs(int(x)) for x in v)
            if rownorm(op)*vmax<2**62 and vmax<2**62:
                u=op@v.astype(np.int64)
                b=F(int(v@u.astype(object)),zden*N)
            else:
                b=F(int(v@op.toarray().astype(object)@v),zden*N)
            assert b==bs[k]
    print('PASS full product-basis contractions: all 8 weighted rays and seven directions',flush=True)
    print('PASS independent rational j1-only seven-direction upper bound',float(U),flush=True)
else:
    print('No unrestricted certificate: neither numerical failure nor success is a proof',out['best']['min'],flush=True)

if args.dual_expand:
    exec(compile((outdir/'dual_expand.py').read_text(),'dual_expand.py','exec'))

if args.full_j1_audit:
    exec(compile((outdir/'full_j1_basis.py').read_text(),'full_j1_basis.py','exec'))
