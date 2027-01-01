"""A frozen dual-guided expansion in the j=1 subspace, and matched control.

Starting from the exact impossibility of the seven selected j=1 seeds, rank
all 17 existing cubic-word templates after new j=1 filtering by exact trace
against that dual. This invalidates a dual only, not a feasibility proof.
Then test matched numerical refits and certify only an actual positive point.
"""
assert out['exact_dual'] is not None
dual=out['exact_dual'];weights=list(map(F,dual['weights']))
rays=[T[tuple(r['key'])].astype(object)@np.array(r['v'],dtype=object) for r in dual['rays']]
Ns=[int(v@v) for v in rays]
assert len(rays)==8
# Verify direct P7 is the seven-site spin 1 polynomial from independent_filter.
assert (C7@P7-2*P7).nnz==0
newdirs=[];screen=[]
for word in (w for w in basis if len(w)==3):
    def word7(seq):
        a=h7[seq[0]]
        for i in seq[1:]:a=product_safe(a,h7[i])
        return a+a.T
    W=word7(word)-word7([5-i for i in word])
    Y7=primitive_sparse(product_safe(product_safe(P7,W),P7))
    assert (Y7[rev7local,:][:,rev7local]+Y7).nnz==0
    Mnew=embed7(Y7,'right')-embed7(Y7,'left');Mnew.eliminate_zeros()
    if not Mnew.nnz:
        screen.append(dict(word=word,zero=True,response='0'));continue
    assert (Mnew-Mnew.T).nnz==0 and (Mnew[rev,:][:,rev]-Mnew).nnz==0
    rn=rownorm(Mnew);assert rn*casmax<2**61 and rn*int(np.abs(V).max())<2**62
    assert (cas@Mnew-Mnew@cas).nnz==0 and not (Mnew@G).any()
    Z=Mnew@V
    assert not Z[:,labels>2].any()
    zden=2**rn.bit_length()
    response=F(0)
    for v,N,w in zip(rays,Ns,weights):
        vmax=max(abs(int(a)) for a in v)
        if rn*vmax<2**62 and vmax<2**62:
            mv=Mnew@v.astype(np.int64)
            response+=w*F(int(v@mv.astype(object)),zden*N)
        else:response+=w*F(int(v@Mnew.toarray().astype(object)@v),zden*N)
    raw={}
    for key,lo,hi in zip(T,offs[:-1],offs[1:]):
        z0=Z[:,lo:hi];tt=T[key]
        bound=int(np.abs(tt).sum(axis=0).max())*int(np.abs(z0).max())
        if bound<2**53:raw[key]=(tt.T.astype(float)@z0.astype(float)).astype(np.int64).astype(object)
        else:raw[key]=mm(tt.T,z0)
        assert np.array_equal(raw[key],raw[key].T)
    # Exact cross-check of all 8 trace summands using compressed blocks.
    test=F(0)
    for i,(w0r,wr) in enumerate(zip(dual['rays'],weights)):
        k=tuple(w0r['key']);v=np.array(w0r['v'],object)
        test+=wr*F(int(v@raw[k]@v),zden*Ns[i])
    assert response==test
    screen.append(dict(word=word,zero=False,response=str(response),denominator=zden))
    newdirs.append(dict(word=word,den=zden,raw=raw,response=response))
print('dual expand: exact nonzero responses',sum(q['response']!=0 for q in newdirs),'out of',len(screen),flush=True)
# Rank screen on full six low blocks. Use only a finite field for positive
# independence; never infer dependence from incomplete modular rank.
prime=100019
def colvec(raw):
    return np.concatenate([(np.asarray(raw[k],object)[np.triu_indices(T[k].shape[1])]%prime).astype(np.int64) for k in low_keys])
oldcol=[colvec(numdirs[i][3]) for i in subset]
def modular_rank(cols):
    A=np.stack(cols,axis=1).copy();r=0
    for i in range(A.shape[1]):
        k=np.flatnonzero(A[r:,i])
        if not len(k):continue
        k=r+int(k[0]);A[[k,r]]=A[[r,k]]
        A[r]=A[r]*pow(int(A[r,i]),-1,prime)%prime
        A[r+1:]=(A[r+1:]-A[r+1:,i,None]*A[r])%prime;r+=1
    return r
assert modular_rank(oldcol)==7
cols=[colvec(q['raw']) for q in newdirs]
orders={'dual':sorted(range(len(cols)),key=lambda i:(-abs(newdirs[i]['response']),newdirs[i]['word'])),
        'lex':sorted(range(len(cols)),key=lambda i:newdirs[i]['word'])}
groups={}
for kind,order in orders.items():
    keep=[];curr=oldcol.copy()
    for i in order:
        if modular_rank(curr+[cols[i]])==len(curr)+1:
            keep.append(i);curr.append(cols[i])
            if len(keep)==3:break
    assert len(keep)==3
    groups[kind]=keep
    print('expanded group',kind,[newdirs[i]['word'] for i in keep],flush=True)
f=outdir/'dual_expand_result.json'
def additions(kind):
    return [(str(numdirs[i][:2]),numdirs[i][2],numdirs[i][3]) for i in subset]+[(str(newdirs[i]['word']),newdirs[i]['den'],newdirs[i]['raw']) for i in groups[kind]]
if args.dual_expand_generate:
    from scipy.linalg import eigh
    from scipy.optimize import linprog
    histories={}
    for kind in ('dual','lex'):
        adds=additions(kind);n=len(adds);assert n==10
        mats={}
        for k in low_keys:
            nk=np.sum(T[k]*T[k],axis=0,dtype=np.int64).astype(float);norm=np.sqrt(nk[:,None]*nk[None,:])
            mats[k]=(np.asarray(M[k],float)/float(md)/norm,np.stack([np.asarray(raw[k],float)/d/norm for _,d,raw in adds]))
        history=[];best=None
        for box in (0.01,0.1):
            xx=np.zeros(n);Acut=[];bcut=[]
            for it in range(40):
                vals=[]
                for key,(a,Dm) in mats.items():
                    Q=a+np.einsum('i,ijk->jk',xx,Dm);ev,U=eigh(Q,subset_by_index=[0,0]);u=U[:,0]
                    vals.append(float(ev[0]))
                    Acut.append(list(-np.einsum('i,kij,j->k',u,Dm,u))+[1.]);bcut.append(float(u@a@u))
                val=min(vals);history.append(dict(box=box,it=it,min=val,x=xx.tolist()))
                if best is None or val>best['min']:best=history[-1]
                lp=linprog(np.r_[np.zeros(n),-1.],A_ub=Acut,b_ub=bcut,bounds=[(-box,box)]*n+[(None,None)],method='highs',
                    options={'dual_feasibility_tolerance':1e-9,'primal_feasibility_tolerance':1e-9})
                if not lp.success:break
                nx=np.rint(lp.x[:n]*1e12)/1e12
                if np.max(np.abs(nx-xx))<1e-12:break
                xx=nx
            print('dual expansion refit',kind,box,'best',best['min'],flush=True)
        histories[kind]=dict(history=history,best=best)
    selected=max(histories,key=lambda k:histories[k]['best']['min'])
    coeffx=[str(F(int(round(a*1e12)),10**12)) for a in histories[selected]['best']['x']]
    out2=dict(screen=screen,groups={k:[newdirs[i]['word'] for i in v] for k,v in groups.items()},histories=histories,
              selected=selected,coefficients=coeffx,margin_target=str(target))
    f.write_text(json.dumps(out2,indent=2)+'\n')
else:
    out2=json.loads(f.read_text())
    assert out2['screen']==screen and out2['groups']=={k:[newdirs[i]['word'] for i in v] for k,v in groups.items()}
assert out2['selected'] in ('dual','lex') and F(out2['margin_target'])==target
if out2['histories'][out2['selected']]['best']['min']<2e-8:
    print('No positive expanded candidate at prespecified 2e-8 threshold; dual invalidation only.',flush=True)
    sys.exit(0)
# Independent exact positive certificate if and only if threshold is met.
selected=out2['selected'];adds=additions(selected)
xc=list(map(F,out2['coefficients']));assert len(xc)==10
sf=2**47;ts=F(1,10**11);df3=math.lcm(md,*[(v/F(d)).denominator for v,(_,d,_) in zip(xc,adds)])
outf=outdir/'dual_expand_factors.npz';outr=outdir/'dual_expand_certificate.json'
factors3={};load3={} if args.dual_expand_generate else dict(np.load(outf,allow_pickle=False));records=[]
for key in T:
    tt=T[key];n=np.sum(tt*tt,axis=0,dtype=np.int64);d=len(n)
    sh=np.array([(int(a).bit_length()-1)//2 for a in n]);km=int(max(sh));mult=np.array([2**(km-int(s)) for s in sh],object)
    Q=M[key]*(df3//md)
    for x,(name,zden,raw) in zip(xc,adds):
        sc=x/zden*df3;assert sc.denominator==1
        Q+=sc.numerator*raw[key]
    if key not in low_keys:assert np.array_equal(Q*md,M[key]*df3)
    Qs=Q*mult[:,None]*mult[None,:];qd=df3*2**(2*km)
    Gnum=n.astype(object)*mult*mult;gd=2**(2*km);cd=math.lcm(qd,gd*target.denominator,ts.denominator)
    assert (target*F(cd,gd)).denominator==1
    A=Qs*(cd//qd)-np.diag(Gnum)*int(target*F(cd,gd))-np.eye(d,dtype=object)*int(ts*cd)
    label=f'J{key[0]}R{key[1]}'
    if args.dual_expand_generate:
        l=np.linalg.cholesky(np.asarray(A,float)/float(cd));fa=np.rint(l*sf).astype(np.int64);factors3[label]=fa
    else:fa=load3[label]
    assert fa.shape==(d,d) and fa.dtype==np.int64
    res=A*sf**2-mm(fa,fa.T)*cd
    err=F(max(map(int,np.abs(res).sum(axis=1))),cd*sf**2);assert err<ts
    records.append(dict(key=list(key),error=str(err),margin=str(ts-err),high_unchanged=key not in low_keys))
res3=dict(group=selected,target=str(target),nonzero=sum(v!=0 for v in xc),records=records)
if args.dual_expand_generate:
    np.savez_compressed(outf,**factors3);outr.write_text(json.dumps(res3,indent=2)+'\n')
else:assert res3==json.loads(outr.read_text()) and set(load3)=={f'J{k[0]}R{k[1]}' for k in T}
print('PASS exact expanded pure j1 certificate',selected,sum(v!=0 for v in xc),flush=True)
