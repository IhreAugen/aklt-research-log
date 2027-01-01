"""Post-hoc, fixed-budget deletion controls at the same physical shift.

No global minimality or solver infeasibility claims. Begin with the 14-term
targeted solution. Freeze ascending |coefficient| deletion order, try each
once, retain only rounded candidates with independently checked numerical
minimum >=2e-8. A j=1-only control is also matched to this one-refit budget.
"""
target=F(1,10**8)
assert shift_phys==target
sf=2**47;ts=F(1,10**11)
fcan=outdir/'sparse_targeted_candidate.json'
fres=outdir/'sparse_targeted_result.json'
ffac=outdir/'sparse_targeted_factors.npz'
if args.sparse_generate:
    from scipy.linalg import eigh
    from scipy.optimize import linprog
    mats={k:scaled(k) for k in low_keys}
    threshold=2e-8
    cap=0.01
    def search(sub,initial):
        sub=list(sorted(sub));n=len(sub)
        xx=np.asarray(initial,float)[sub].copy();Acut=[];bcut=[];hist=[];best=None
        for it in range(24):
            vals=[]
            for key,(a,Dm0) in mats.items():
                Dm=Dm0[sub];Q=a+np.einsum('i,ijk->jk',xx,Dm)
                ev,U=eigh(Q,subset_by_index=[0,0]);u=U[:,0]
                vals.append((float(ev[0]),key))
                Acut.append(list(-np.einsum('i,kij,j->k',u,Dm,u))+[1.])
                bcut.append(float(u@a@u))
            val,k=min(vals)
            z=np.zeros(14);z[sub]=xx
            hist.append(dict(it=it,min=val,key=list(k),coefficients=z.tolist()))
            if best is None or val>best['min']:best=hist[-1]
            if not sub:break
            lp=linprog(np.r_[np.zeros(n),-1.],A_ub=Acut,b_ub=bcut,bounds=[(-cap,cap)]*n+[(None,None)],method='highs',
                options={'dual_feasibility_tolerance':1e-9,'primal_feasibility_tolerance':1e-9})
            if not lp.success:break
            nx=np.rint(lp.x[:n]*1e12)/1e12
            if np.max(np.abs(nx-xx))<1e-12:break
            xx=nx
        return dict(subset=sub,best=best,history=hist)
    original=np.array(list(map(float,x)),float)
    order=sorted(range(14),key=lambda i:(abs(original[i]),i))
    keep=set(range(14));current=original;attempts=[]
    for i in order:
        rr=search(keep-{i},current);ok=rr['best']['min']>=threshold
        rr.update(index=i,accepted=ok)
        if ok:
            keep.remove(i);current=np.array(rr['best']['coefficients'])
        attempts.append(rr)
        print('sparse drop',i,'accept',ok,'best',rr['best']['min'],'remaining',len(keep),flush=True)
    j1=search([i for i,(j,_,_,_) in enumerate(numdirs) if j==1],original)
    print('j=1 only control',j1['best']['min'],flush=True)
    # Choose shorter valid support; if tied take the higher numerical minimum.
    survivors=[dict(subset=sorted(keep),coefficients=current.tolist(),kind='greedy')]
    if j1['best']['min']>=threshold:
        survivors.append(dict(subset=j1['subset'],coefficients=j1['best']['coefficients'],kind='j1-only'))
    selected=min(survivors,key=lambda a:(len(a['subset']),a['kind']!='greedy'))
    cand2=dict(order=order,attempts=attempts,j1_only=j1,selected=selected,
               shift=str(target),coefficients=[str(F(int(round(v*1e12)),10**12)) for v in selected['coefficients']])
    fcan.write_text(json.dumps(cand2,indent=2)+'\n')
else:
    cand2=json.loads(fcan.read_text())
y=list(map(F,cand2['coefficients']))
assert F(cand2['shift'])==target and len(y)==14
assert all(abs(a)<=F(1,100) for a in y)
assert {i for i,a in enumerate(y) if a}<=set(cand2['selected']['subset'])
assert len(cand2['order'])==14 and sorted(cand2['order'])==list(range(14))
print('sparse candidate: new terms',sum(a!=0 for a in y),'selection',cand2['selected']['kind'],flush=True)
# Certify the sparse choice, reusing no Gram factor of the full 14-term refit.
# New independent block Cholesky factors certify the same exact physical shift.
df2=math.lcm(md,*[(v/F(d)).denominator for v,(_,_,d,_) in zip(y,numdirs)])
blocks2=[];factors2={};load2={} if args.sparse_generate else dict(np.load(ffac,allow_pickle=False))
for key in T:
    t=T[key];d=t.shape[1]
    n=np.sum(t*t,axis=0,dtype=np.int64);shifts=np.array([(int(a).bit_length()-1)//2 for a in n]);km=int(max(shifts))
    mult=np.array([2**(km-int(s)) for s in shifts],dtype=object)
    Q=M[key]*(df2//md)
    for v,(_,_,zden,raw) in zip(y,numdirs):
        scale=v/zden*df2;assert scale.denominator==1
        Q+=scale.numerator*raw[key]
    if key not in low_keys:assert np.array_equal(Q*md,M[key]*df2)
    Qs=Q*mult[:,None]*mult[None,:];qd=df2*2**(2*km)
    Gnum=n.astype(object)*mult*mult;gd=2**(2*km)
    cd=math.lcm(qd,gd*target.denominator,ts.denominator)
    assert (target*F(cd,gd)).denominator==1
    A=Qs*(cd//qd)-np.diag(Gnum)*int(target*F(cd,gd))-np.eye(d,dtype=object)*int(ts*cd)
    label=f'J{key[0]}R{key[1]}'
    if args.sparse_generate:
        l=np.linalg.cholesky(np.asarray(A,float)/float(cd))
        f=np.rint(l*sf).astype(np.int64);factors2[label]=f
    else:f=load2[label]
    assert f.shape==(d,d) and f.dtype==np.int64
    res=A*sf**2-mm(f,f.T)*cd
    err=F(max(map(int,np.abs(res).sum(axis=1))),cd*sf**2);assert err<ts
    blocks2.append(dict(key=list(key),dimension=d,error=str(err),margin=str(ts-err),high_unchanged=key not in low_keys))
    print('PASS sparse targeted',key,float(ts-err),flush=True)
# A whole-family obstruction: seven-site j=0-only corrections act only on
# J=1, so cannot lift the frozen old spin J=0 or J=2 low Rayleigh directions.
rays=[]
for key in ((0,1),(2,1)):
    t=T[key];n=np.sum(t*t,axis=0,dtype=np.int64)
    sh=np.array([(int(a).bit_length()-1)//2 for a in n]);km=int(max(sh));mult=np.array([2**(km-int(s)) for s in sh],dtype=object)
    Q=M[key]*mult[:,None]*mult[None,:];qd=md*2**(2*km)
    Gnum=n.astype(object)*mult*mult;gd=2**(2*km)
    label=f'oldray_{key[0]}'
    if args.sparse_generate:
        norm=np.sqrt(np.asarray(Gnum,float)/gd)
        e,u=eigh(np.asarray(Q,float)/float(qd)/(norm[:,None]*norm[None,:]),subset_by_index=[0,0])
        v=np.rint(u[:,0]/norm*10**10).astype(np.int64)
        factors2[label]=v
    else:v=load2[label]
    v=v.astype(object);ray=F(int(v@Q@v),qd)/F(int(v@(Gnum*v)),gd)
    assert 0<ray<target
    rays.append(dict(key=list(key),exact_ray=str(ray),approx=float(ray)))
report2=dict(shift=str(target),old_29_terms=29,new_terms=sum(a!=0 for a in y),source=cand2['selected']['kind'],
             certified_boxes=blocks2,j0_only_obstruction=rays)
if args.sparse_generate:
    np.savez_compressed(ffac,**factors2)
    fres.write_text(json.dumps(report2,indent=2)+'\n')
else:
    assert report2==json.loads(fres.read_text())
    assert set(load2)=={'oldray_0','oldray_2'}|{f'J{k[0]}R{k[1]}' for k in T}
print('PASS sparse targeted lift and full j=0-only obstruction',report2['new_terms'],flush=True)

if args.full_space_audit:
    exec(compile((outdir/'full_space_audit.py').read_text(),'full_space_audit.py','exec'))
if args.j1_audit:
    exec(compile((outdir/'j1_audit.py').read_text(),'j1_audit.py','exec'))
