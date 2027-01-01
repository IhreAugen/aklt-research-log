# Executed only by exact_spin.py --reflection --family-audit.
# Exact block assembly from all individual dictionary operators, not a floating
# cache. No candidate selection or coefficient optimization.
tf=time.perf_counter()
def compress_sparse(m):
    m=m.tocsr();assert (m-m.T).nnz==0
    assert (m[rev,:][:,rev]-m).nnz==0
    assert int(np.abs(m).sum(axis=1).max())*casmax<2**62
    assert (cas@m-m@cas).nnz==0
    # Check exact common kernel for the physical operators separately.
    assert not (m@G).any()
    assert int(np.abs(m).sum(axis=1).max())*int(np.abs(V).max())<2**62
    W=m@V
    cache={}
    for (key,t),lo,hi in zip(T.items(),offs[:-1],offs[1:]):
        w=W[:,lo:hi]; bound=int(np.abs(t).sum(axis=0).max())*int(np.abs(w).max())
        assert bound<2**53
        c=(t.T.astype(float)@w.astype(float)).astype(np.int64)
        assert np.array_equal(c,c.T)
        cache[key]=c
    return cache
def compress_dense(M):
    assert np.array_equal(M,M.T) and np.array_equal(M[np.ix_(rev,rev)],M)
    cc=np.zeros_like(M); out={k:np.zeros((t.shape[1],t.shape[1]),object) for k,t in T.items()}
    for i,a in enumerate(digits(M)):
        cp=cas@a.astype(np.int64);cc+=(cp-cp.T).astype(object)*2**(15*i)
        w=a@VF
        for (k,t),lo,hi in zip(T.items(),offs[:-1],offs[1:]):
            z=w[:,lo:hi]; assert int(np.abs(t).sum(axis=0).max())*int(np.abs(z).max())<2**53
            out[k]+=(t.T.astype(float)@z).astype(np.int64).astype(object)*2**(15*i)
    assert not cc.any()
    assert all(np.array_equal(v,v.T) for v in out.values())
    return out
# The first 13 sparse pieces contain base endpoint and symword contributions.
# Opposite endpoint terms separately need not be reflection invariant;
# their *sum* is invariant, and all 34 coboundaries individually are.
base_mat=sum(m for a,m in piece[1:13]);assert len(piece)==47
cache=[compress_sparse(piece[0][1]),compress_sparse(base_mat)]
cache += [compress_sparse(m) for a,m in piece[13:]]
assert len(cache)==36 and not (Znum@G.astype(object)).any()
cache += [compress_dense(Znum), compress_dense(G@np.array([[3281,-1],[-1,3281]],dtype=object)@G.T)]
print('family cache: all 38 ingredients commute and are exact',time.perf_counter()-tf,flush=True)
# Compare with the independently assembled full 29 matrix before using cache.
def assemble(c,delq):
    co=[(1-delq)/12,F(1,72)]+[x/(2*6**len(w)) for x,w in zip(c[1:],basis)]+[(1+c[0])/int(z['denominator']),F(1,gl)]
    assert len(co)==len(cache)
    d0=math.lcm(*[x.denominator for x in co])
    M={}
    for k,t in T.items():
        M[k]=sum(int(x*d0)*np.asarray(m[k],dtype=object) for x,m in zip(co,cache))
    return M,d0
mc,den0=assemble(coeff,delta)
assert all(np.array_equal(mc[k]*den,raws[k]*den0) for k in T)
p=Path(__file__).resolve().parent
src=p.parent/'2026-12-26-sparse31'
cases=[('pass29',dpath/'certificate.json'),('pass31',src/'root_verify/omit13_16_17_28/certificate.json'),
       ('fail5',src/'high_audit/fail5/certificate.json'),('fail6',src/'high_audit/fail6/certificate.json')]
if args.spin_filter_audit or args.targeted_audit:
    exec(compile((p.parent/'2026-12-30-curvature'/'spin_filter_audit.py').read_text(),'spin_filter_audit.py','exec'))
    sys.exit(0)
if args.curvature_audit:
    exec(compile((p.parent/'2026-12-30-curvature'/'curvature_audit.py').read_text(),'curvature_audit.py','exec'))
    sys.exit(0)
if args.boundary_audit:
    exec(compile((p/'boundary_audit.py').read_text(),'boundary_audit.py','exec'))
    sys.exit(0)
if args.high_hull or args.hull_repair:
    exec(compile((p/'high_hull.py').read_text(),'high_hull.py','exec'))
    sys.exit(0)
results=[];factors={};oldres=None if args.generate else json.loads((p/'family_result.json').read_text())
oldf={} if args.generate else dict(np.load(p/'family_factors.npz',allow_pickle=False))
for idxcase,(name,path) in enumerate(cases):
    tc=time.perf_counter();jdoc=json.loads(path.read_text())
    assert F(jdoc['delta'])==delta and jdoc['basis_words']==basis and jdoc['Z7_sha256']==cand['Z7_sha256']
    c=list(map(F,jdoc['coefficients']));M,d0=assemble(c,delta)
    positive=name.startswith('pass');records=[]
    for key,t in T.items():
        d=t.shape[1]; raw=M[key]
        n=np.sum(t*t,axis=0,dtype=np.int64)
        shifts=np.array([(int(x).bit_length()-1)//2 for x in n],dtype=np.int64)
        scale=np.array([2**int(k) for k in shifts],dtype=np.int64);kmax=int(max(shifts))
        qscale=np.array([2**(kmax-int(k)) for k in shifts],dtype=object)
        Q=raw*qscale[:,None]*qscale[None,:];qd=d0*2**(2*kmax)
        if positive:
            ts=F(1,10**11);sd=2**47;fname=f'{name}_J{key[0]}R{key[1]}'
            if args.generate:
                l=np.linalg.cholesky(np.asarray(Q,dtype=float)/float(qd)-float(ts)*np.eye(d))
                f=np.rint(l*sd).astype(np.int64);factors[fname]=f
            else:f=oldf[fname]
            assert f.shape==(d,d) and f.dtype==np.int64
            gram=mm(f,f.T);cd=math.lcm(qd,ts.denominator)
            R=(Q*(cd//qd)-np.eye(d,dtype=object)*int(ts*cd))*sd**2-gram*cd
            err=F(max(int(x) for x in np.abs(R).sum(axis=1)),cd*sd**2);assert err<ts
            metric=max(F(int(a),int(b)**2) for a,b in zip(n,scale))
            records.append(dict(key=list(key),dimension=d,margin=str((ts-err)/metric),error=str(err)))
        else:
            # Generate and replay a single exact negative Rayleigh direction,
            # using integer coordinates in the verified symmetry basis.
            if args.generate:
                from scipy.linalg import eigh
                e,u=eigh(np.asarray(Q,dtype=float)/float(qd),subset_by_index=[0,0])
                if e[0]>=0:continue
                v=np.rint(u[:,0]*10**9).astype(np.int64)
            else:
                hits=[r for r in oldres[idxcase]['records'] if r['key']==list(key)]
                if not hits:continue
                v=np.array(hits[0]['v'],dtype=np.int64)
            ni=int(v@v);assert ni>0
            ray=F(int(v.astype(object)@Q@v.astype(object)),qd*ni)
            if args.generate and ray>=0:continue
            assert ray<0
            records.append(dict(key=list(key),dimension=d,ray=str(ray),v=v.tolist()))
    assert (len(records)==len(T)) if positive else len(records)>0
    res=dict(name=name,outcome='strict positive' if positive else 'exact negative',records=records)
    results.append(res)
    vals=[F(r['margin' if positive else 'ray']) for r in records]
    print(name,res['outcome'],'sectors',len(records),'min margin/Rayleigh',float(min(vals)),'seconds',time.perf_counter()-tc,flush=True)
if args.generate:
    (p/'family_result.json').write_text(json.dumps(results,indent=2)+'\n')
    np.savez_compressed(p/'family_factors.npz',**factors)
else:
    assert results==oldres
    assert set(oldf)=={f'{name}_J{k[0]}R{k[1]}' for name in ('pass29','pass31') for k in T}
print('PASS all four exact cached-family controls, total seconds',time.perf_counter()-tf)
