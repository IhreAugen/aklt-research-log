"""Independent direct integer dyadic factors / negative Rayleigh witness at
the six frozen exact hull bracket endpoints. Does not use the low/high
decomposition, Householder, common high guard or Schur residuals.
"""
t0=time.perf_counter()
from scipy.linalg import eigh
p=Path(__file__).resolve().parent
scan=json.loads((p/'hull_scan_result.json').read_text())
art=p/'boundary_factors.npz';meta=p/'boundary_result.json'
saved={} if args.generate else dict(np.load(art,allow_pickle=False))
old=None if args.generate else json.loads(meta.read_text())
cs={}
for name,path in cases:
    doc=json.loads(path.read_text())
    assert F(doc['delta'])==delta and doc['basis_words']==basis and doc['Z7_sha256']==cand['Z7_sha256']
    cs[name]=list(map(F,doc['coefficients']))
created={};results=[]
for il,line in enumerate(scan['results']):
    for sign,t in [('positive',F(line['positive_to'])),('negative',F(line['negative_from']))]:
        assert 0<=t<=1
        c=[(1-t)*x+t*y for x,y in zip(cs[line['start']],cs[line['end']])]
        M,d0=assemble(c,delta)
        recs=[]
        for key,tmat in T.items():
            d=tmat.shape[1]
            ns=np.sum(tmat*tmat,axis=0,dtype=np.int64)
            shifts=np.array([(int(x).bit_length()-1)//2 for x in ns],dtype=np.int64);kmax=int(max(shifts))
            qs=np.array([2**(kmax-int(k)) for k in shifts],dtype=object)
            Q=M[key]*qs[:,None]*qs[None,:];qd=d0*2**(2*kmax)
            fname=f'L{il}_{sign}_J{key[0]}R{key[1]}'
            if not args.generate:
                candrec=next((r for r in old[len(results)]['records'] if r['key']==list(key)),None)
                if sign=='negative' and candrec is None:continue
                assert candrec is not None
            if sign=='positive':
                sd=2**56
                if args.generate:
                    qf=np.asarray(Q,dtype=float)/float(qd)
                    lam=eigh(qf,subset_by_index=[0,0],eigvals_only=True)[0]
                    # Shift is a small dyadic fraction; approximate value only
                    # chooses a candidate, no floating value establishes sign.
                    power=max(20,math.ceil(-math.log2(max(lam/3,2**-52))))
                    shift=F(1,2**power)
                    try:f=np.rint(np.linalg.cholesky(qf-float(shift)*np.eye(d))*sd).astype(np.int64)
                    except np.linalg.LinAlgError:f=None
                else:
                    shift=F(candrec['shift']);f=saved[fname]
                def error(f):
                    if f is None:return None
                    assert f.shape==(d,d) and f.dtype==np.int64 and np.max(np.abs(f))<2**62
                    gram=mm(f,f.T);cd=math.lcm(qd,shift.denominator)
                    R=(Q*(cd//qd)-np.eye(d,dtype=object)*int(shift*cd))*sd**2-gram*cd
                    return F(max(int(x) for x in np.abs(R).sum(axis=1)),cd*sd**2)
                err=error(f)
                if args.generate and (err is None or err>=shift):
                    import mpmath as mp
                    with mp.workdps(50):
                        Aq=mp.matrix([[mp.mpf(int(Q[i,j]))/qd-(mp.mpf(shift.numerator)/shift.denominator if i==j else 0) for j in range(d)] for i in range(d)])
                        L=mp.cholesky(Aq);f=np.array([[int(mp.nint(L[i,j]*sd)) for j in range(d)] for i in range(d)],dtype=np.int64)
                    err=error(f)
                    print('high precision construction',fname,flush=True)
                assert err is not None and err<shift,(fname,err,shift)
                if args.generate:created[fname]=f
                rec=dict(key=list(key),shift=str(shift),error=str(err),margin=str(shift-err))
                recs.append(rec)
            else:
                if args.generate:
                    e,u=eigh(np.asarray(Q,dtype=float)/float(qd),subset_by_index=[0,0])
                    if e[0]>=0:continue
                    v=np.rint(u[:,0]*2**30).astype(np.int64)
                else:v=np.array(candrec['v'],dtype=np.int64)
                no=int(v.astype(object)@v.astype(object));assert no>0
                ray=F(int(v.astype(object)@Q@v.astype(object)),qd*no)
                if args.generate and ray>=0:continue
                assert ray<0
                recs.append(dict(key=list(key),ray=str(ray),v=v.tolist()))
        assert len(recs)==len(T) if sign=='positive' else len(recs)>0
        res=dict(line=il,sign=sign,t=str(t),records=recs)
        results.append(res)
        print('independent endpoint',il,sign,'certified blocks',len(recs),'min value',float(min(F(r['margin' if sign=='positive' else 'ray']) for r in recs)),flush=True)
if args.generate:
    meta.write_text(json.dumps(results,indent=2)+'\n');np.savez_compressed(art,**created)
else:
    assert results==old
    assert set(saved)=={f'L{i}_positive_J{j}R{par}' for i in range(len(scan['results'])) for j,par in T}
print('PASS independent endpoint audit',time.perf_counter()-t0,'seconds',flush=True)
