"""Exact audit of low-only additions at fixed delta, no high J modifications."""
import time
# New directions exactly compressed from full matrix, independent of numerical proposal.
low_keys=[key for key in T if key[0]<=2]
numdirs=[]
for j,i,m,d in lowdirs:
    raw={}
    W=m@V
    for key,lo,hi in zip(T,offs[:-1],offs[1:]):
        w=W[:,lo:hi]; t=T[key]
        b=int(np.abs(t).sum(axis=0).max())*int(np.abs(w).max())
        if b<2**53:
            r=(t.T.astype(float)@w.astype(float)).astype(np.int64).astype(object)
        else:r=mm(t.T,w)
        assert np.array_equal(r,r.T)
        if key not in low_keys:assert not r.any()
        raw[key]=r
    numdirs.append((j,i,d,raw))
assert len(numdirs)==14
M,md=assemble(coeff,delta)
def scaled(key):
    n=np.sum(T[key]*T[key],axis=0,dtype=np.int64).astype(float)
    norm=np.sqrt(n[:,None]*n[None,:])
    a=np.asarray(M[key],float)/float(md)/norm
    Dm=np.stack([np.asarray(r[key],float)/d/norm for j,i,d,r in numdirs])
    return a,Dm
if args.generate:
    from scipy.linalg import eigh
    from scipy.optimize import linprog
    mats={k:scaled(k) for k in T}
    # Predeclared box search, only newly generated spin-local directions.
    # All six low sectors are checked, with every high-sector matrix identical.
    # Start at certified pass29; optimize common physical lifted eigenvalue.
    result=[]
    for box in (1e-4,1e-3,1e-2):
        x=np.zeros(14);Acut=[];bcut=[];history=[];best=None
        for it in range(24):
            vals=[]
            for key,(a,Dm) in mats.items():
                if key not in low_keys:continue
                Q=a+np.einsum('i,ijk->jk',x,Dm)
                ev,U=eigh(Q,subset_by_index=[0,0]);u=U[:,0]
                vals.append((float(ev[0]),key))
                Acut.append(list(-np.einsum('i,kij,j->k',u,Dm,u))+[1.])
                bcut.append(float(u@a@u))
            true,k=min(vals)
            history.append(dict(it=it,x=x.tolist(),min=true,key=list(k)))
            if best is None or true>best['min']:best=history[-1]
            lp=linprog(np.r_[np.zeros(14),-1.],A_ub=Acut,b_ub=bcut,bounds=[(-box,box)]*14+[(None,None)],method='highs',
                options={'dual_feasibility_tolerance':1e-9,'primal_feasibility_tolerance':1e-9})
            assert lp.success
            nextx=np.rint(lp.x[:14]*1e12)/1e12
            if np.max(np.abs(nextx-x))<1e-12:break
            x=nextx
        print('box',box,'best',best['min'],'it',best['it'],flush=True)
        result.append(dict(box=box,best=best,history=history))
    winner=max((r['best'] for r in result),key=lambda r:r['min'])
    x=[F(int(round(float(v)*1e12)),10**12) for v in winner['x']]
    candidate=dict(delta=str(delta),base='2026-12-27-schur29/pass29',
        directions=[[j,i,d] for j,i,d,r in numdirs],coefficients=list(map(str,x)),numerical=result,
        winning_min=winner['min'])
    (outdir/'targeted_candidate.json').write_text(json.dumps(candidate,indent=2)+'\n')
else:
    candidate=json.loads((outdir/'targeted_candidate.json').read_text())
    x=list(map(F,candidate['coefficients']))
assert candidate['directions']==[[j,i,d] for j,i,d,r in numdirs]
assert F(candidate['delta'])==delta
print('candidate selected: nonzero added',sum(v!=0 for v in x),'numeric min',candidate['winning_min'],flush=True)
# Exact physical shift certificate for a frozen positive increment. Below target
# is an independent generation/replay step, not part of numerical optimization.
if candidate['winning_min']<1e-9:
    print('No material margin improvement, retain bounded failure.')
    assert not (outdir/'targeted_factors.npz').exists()
    sys.exit(0)
# A conservative, explicitly chosen decimal physical margin of at most one
# quarter of the observed numerical low minimum. Its proof is entirely exact.
if args.generate:
    power=math.floor(math.log10(candidate['winning_min']/4))
    shift_phys=F(10)**power
else:
    stored=json.loads((outdir/'targeted_result.json').read_text())
    shift_phys=F(stored['physical_shift'])
assert shift_phys>F(1,10**10)
sf=2**47;ts=F(1,10**11)
df=math.lcm(md,*[(v/F(d)).denominator for v,(_,_,d,_) in zip(x,numdirs)])
factors={};load={} if args.generate else dict(np.load(outdir/'targeted_factors.npz',allow_pickle=False))
checks=[]
for key in T:
    t=T[key];d=t.shape[1]
    n=np.sum(t*t,axis=0,dtype=np.int64);shifts=np.array([(int(a).bit_length()-1)//2 for a in n]);km=int(max(shifts))
    mult=np.array([2**(km-int(s)) for s in shifts],dtype=object)
    Q=M[key]*(df//md)
    for v,(_,_,zden,raw) in zip(x,numdirs):
        scale=v/zden*df;assert scale.denominator==1
        Q+=scale.numerator*raw[key]
    if key not in low_keys:assert np.array_equal(Q*md,M[key]*df)
    Qs=Q*mult[:,None]*mult[None,:];qd=df*2**(2*km)
    Gnum=n.astype(object)*mult*mult;gd=2**(2*km)
    cd=math.lcm(qd,gd*shift_phys.denominator,ts.denominator)
    A=Qs*(cd//qd)-np.diag(Gnum)*int(shift_phys*F(cd,gd))-np.eye(d,dtype=object)*int(ts*cd)
    assert (shift_phys*F(cd,gd)).denominator==1
    label=f'J{key[0]}R{key[1]}'
    if args.generate:
        l=np.linalg.cholesky(np.asarray(A,float)/float(cd))
        f=np.rint(l*sf).astype(np.int64);factors[label]=f
    else:f=load[label]
    assert f.shape==(d,d) and f.dtype==np.int64
    res=A*sf**2-mm(f,f.T)*cd
    err=F(max(map(int,np.abs(res).sum(axis=1))),cd*sf**2)
    assert err<ts
    checks.append(dict(key=list(key),dimension=d,error=str(err),margin=str(ts-err),
                       high_unchanged=key not in low_keys))
    print('PASS targeted block',key,float(ts-err),flush=True)
# Exact old-matrix Rayleigh upper bound at same physical shift. The original
# unperturbed candidate cannot satisfy this improved *lifted margin*.
key=(1,-1);t=T[key]
n=np.sum(t*t,axis=0,dtype=np.int64);shifts=np.array([(int(a).bit_length()-1)//2 for a in n]);km=int(max(shifts))
mult=np.array([2**(km-int(s)) for s in shifts],dtype=object)
Q=M[key]*mult[:,None]*mult[None,:];qd=md*2**(2*km)
Gnum=n.astype(object)*mult*mult;gd=2**(2*km)
if args.generate:
    norm=np.sqrt(np.asarray(Gnum,float)/gd)
    ev,u=eigh(np.asarray(Q,float)/float(qd)/(norm[:,None]*norm[None,:]),subset_by_index=[0,0])
    v=np.rint(u[:,0]/norm*10**10).astype(np.int64)
    factors['old_ray']=v
else:v=load['old_ray']
v=v.astype(object);ray=F(int(v@Q@v),qd)/F(int(v@(Gnum*v)),gd)
assert 0<ray<shift_phys
report=dict(physical_shift=str(shift_phys),old_exact_upper=str(ray),old_upper_approx=float(ray),new_strict_margin_above_shift=True,
            new_direction_count=sum(a!=0 for a in x),checks=checks)
if args.generate:
    np.savez_compressed(outdir/'targeted_factors.npz',**factors)
    (outdir/'targeted_result.json').write_text(json.dumps(report,indent=2)+'\n')
else:
    assert report==stored
    assert set(load)=={'old_ray'}|{f'J{k[0]}R{k[1]}' for k in T}
print('PASS target margin >',float(shift_phys),'old margin <=',float(ray),flush=True)

if args.sparse_targeted:
    exec(compile((outdir/'sparse_targeted.py').read_text(),'sparse_targeted.py','exec'))
