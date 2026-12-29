"""Exact common high-space preconditioner for a frozen four-vertex AKLT hull.
Run via exact_spin.py --reflection --high-hull [--generate].
Only --generate uses eigensolvers or Cholesky. All positivity decisions below
use exact integers and fractions, including frozen candidate classification.
"""
tbegin=time.perf_counter()
active={(0,1),(1,-1),(1,1),(2,1)}
from scipy.linalg import eigh,solve_triangular
p=Path(__file__).resolve().parent
prefix='high_hull_repair' if args.hull_repair else 'high_hull'
art=p/(prefix+'_factors.npz')
saved={} if args.generate else dict(np.load(art,allow_pickle=False))
if args.hull_repair and not args.generate:
    original=dict(np.load(p/'high_hull_factors.npz',allow_pickle=False))
    assert all(np.array_equal(saved[k],v) for k,v in original.items() if k!='J1R-1_P')
created={}
hsd=2**32
xden=2**46
# Use the same rational scaled basis (denominators powers of two) for all corners.
def scaled(M,d0,key):
    t=T[key]
    n=np.sum(t*t,axis=0,dtype=np.int64)
    shifts=np.array([(int(x).bit_length()-1)//2 for x in n],dtype=np.int64)
    kmax=int(max(shifts));qs=np.array([2**(kmax-int(k)) for k in shifts],dtype=object)
    return M[key]*qs[:,None]*qs[None,:],d0*2**(2*kmax)
def house(Q,d,h):
    # O=I-2 hh^T/(h^Th) is an exactly orthogonal rational matrix.
    # O Q O = d_h^2 Q-2d_h(h w^T+w h^T)+4(h^T w)hh^T over d_h^2.
    h=h.astype(object);dh=int(h@h);assert dh>0
    w=Q@h;hw=int(h@w);R=dh*dh*Q-2*dh*(np.outer(h,w)+np.outer(w,h))+4*hw*np.outer(h,h)
    assert np.array_equal(R,R.T)
    return R,d*dh*dh
def gersh(A,d):
    assert np.array_equal(A,A.T)
    dd=np.diag(A);sr=np.abs(A).sum(axis=1)-np.abs(dd)
    return F(int(min(dd-sr)),d),F(int(max(dd+sr)),d)
def round_rat(n,d):
    # nearest dyadic integer, ties to even. This avoids any floating iteration.
    assert d>0
    sign=-1 if n<0 else 1;a,b=divmod(abs(int(n)),d)
    return sign*(a+int(2*b>d or (2*b==d and a%2)))
matrices=[]
for name,path in cases:
    doc=json.loads(path.read_text())
    assert F(doc['delta'])==delta and doc['basis_words']==basis and doc['Z7_sha256']==cand['Z7_sha256']
    c=list(map(F,doc['coefficients']));M,d0=assemble(c,delta)
    matrices.append((name,M,d0))
assert [n for n,_,_ in matrices]==['pass29','pass31','fail5','fail6']
records=[];controls={n:[] for n,_,_ in matrices};scan_data={}
for key in T:
    j,par=key;tag=f'J{j}R{par}';low=key in active;N=T[key].shape[1]
    Q0,d0=scaled(matrices[0][1],matrices[0][2],key)
    # Pick rational Householder vector once from pass29 low mode in scaled
    # coordinate. e_0 maps to the exact rational low direction O e_0.
    if low:
        if args.generate:
            E,U=eigh(np.asarray(Q0,dtype=float)/float(d0),subset_by_index=[0,0])
            u=U[:,0];u=-u if u[0]>0 else u
            u[0]-=1
            h=np.rint(u*2**26).astype(np.int64)
            created[tag+'_h']=h
        else:h=saved[tag+'_h']
        assert h.shape==(N,) and h.dtype==np.int64 and int(h.astype(object)@h.astype(object))>0
        Q0,d0=house(Q0,d0,h)
    H0=Q0[1:,1:] if low else Q0
    if args.hull_repair and key==(1,-1):
        pieces=[]
        for name,M,d in matrices:
            Q,qd=scaled(M,d,key);Q,qd=house(Q,qd,h);pieces.append((Q[1:,1:],qd))
        d0=4*math.lcm(*[d for _,d in pieces]);H0=sum(H*(d0//(4*d)) for H,d in pieces)
    if args.generate:
        L=np.linalg.cholesky(np.asarray(H0,dtype=float)/float(d0))
        P=np.rint(solve_triangular(L,np.eye(len(H0)),lower=True)*hsd).astype(np.int64)
        created[tag+'_P']=P
    else:P=saved[tag+'_P']
    assert P.dtype==np.int64 and P.shape==H0.shape and np.max(np.abs(P))<2**61
    pivots=[]
    for name,M,d in matrices:
        Q,qd=scaled(M,d,key)
        if low:Q,qd=house(Q,qd,h)
        H=Q[1:,1:] if low else Q
        A=mm(mm(P,H),P.T);ad=qd*hsd**2
        l,u=gersh(A,ad)
        # All vertices are reflected by same O and preconditioned by same P.
        # Thus per-block min lower/max upper give bounds on whole convex hull.
        zp=P.astype(object)@Q[1:,0] if low else None
        zd=qd*hsd
        a=F(int(Q[0,0]),qd) if low else None
        pivots.append((name,A,ad,zp,zd,a,l,u))
    lb=min(x[-2] for x in pivots);ub=max(x[-1] for x in pivots)
    print(tag,'low',low,'hull interval',float(lb),float(ub),flush=True)
    rec=dict(key=list(key),dim=N,low=low,hull_lower=str(lb),hull_upper=str(ub),vertex_intervals=[dict(name=x[0],lower=str(x[-2]),upper=str(x[-1])) for x in pivots])
    # Repair of the only failed Gershgorin block: centroid preconditioner,
    # and fixed rational spectral floor if its row-sum test is still insufficient.
    if args.hull_repair and key==(1,-1) and lb<=0:
        floor=F(1,20);sf=2**43;errors=[]
        for name,A,ad,z,zd,a,l,u in pivots:
            fname=tag+'_'+name+'_floor'
            if args.generate:
                f=np.rint(np.linalg.cholesky(np.asarray(A,dtype=float)/float(ad)-float(floor)*np.eye(len(A)))*sf).astype(np.int64)
                created[fname]=f
            else:f=saved[fname]
            assert f.shape==A.shape and f.dtype==np.int64
            gram=mm(f,f.T);cd=math.lcm(ad,floor.denominator)
            R=(A*(cd//ad)-np.eye(len(A),dtype=object)*int(floor*cd))*sf**2-gram*cd
            err=F(max(int(x) for x in np.abs(R).sum(axis=1)),cd*sf**2)
            assert err<floor
            errors.append(dict(name=name,error=str(err),margin=str(floor-err)))
        lb=min(F(x['margin']) for x in errors);rec['centroid_floor']=str(floor);rec['floor_factors']=errors;rec['hull_lower']=str(lb)
        print('  repaired exact hull floor',float(lb),flush=True)
    # If not all Gershgorin positive, explicitly report unresolved, do not
    # manufacture a uniform guard with numerical eigenvalues.
    if lb<=0:
        rec['classification']='hull high unresolved'
        records.append(rec);continue
    # Strict PH P^T ≻0 proves square P nonsingular, and thus H≻0.
    if not low:
        for name,*rest in pivots:controls[name].append(dict(key=list(key),status='positive high only'))
    else:
        scan_data[key]=(lb,ub,{x[0]:x[1:6] for x in pivots})
        # Quantized Richardson with exact arithmetic and x_0=0; no solver per
        # vertex, step 2/(lb+ub). Residual enclosures using both scalar and
        # inverse secant. 0..8 iterations pre-fixed, no late adaptive tuning.
        omega=2/(lb+ub)
        for name,A,ad,z,zd,a,l,u in pivots:
            zd0=math.lcm(zd,ad*xden)
            z0=z*(zd0//zd);mul=zd0//(ad*xden)
            Aobj=A.astype(object)
            X=np.zeros(len(z),dtype=object);steps=[]
            for it in range(9):
                r=z0-(Aobj@X)*mul
                # U=a-2z^T x+x^T A x; exact.
                U=a-2*F(int(z@X),zd*xden)+F(int(X@Aobj@X),ad*xden*xden)
                rr=F(int(r@r),zd0**2)
                scalar=U-rr/lb
                sec=U-(1/lb+1/ub)*rr+F(int(r@Aobj@r),ad*zd0**2)/(lb*ub)
                assert scalar<=sec<=U
                status=lambda q: 'positive' if q>0 else ('negative' if U<0 else 'unresolved')
                steps.append(dict(iteration=it,lo_scalar=str(scalar),lo_secant=str(sec),upper=str(U),scalar_status=status(scalar),secant_status=status(sec)))
                if it<8:
                    X=X+np.array([round_rat(int(v)*omega.numerator*xden,zd0*omega.denominator) for v in r],dtype=object)
            s=steps[-1];controls[name].append(dict(key=list(key),status=s['secant_status'],steps=steps))
            print(' ',name,'scalar/secant first resolved',next((v['iteration'] for v in steps if v['scalar_status']!='unresolved'),None),next((v['iteration'] for v in steps if v['secant_status']!='unresolved'),None),'final',s['secant_status'],flush=True)
    records.append(rec)
summary=[]
for name,items in controls.items():
    ss=[r['status'] for r in items]
    status='negative' if 'negative' in ss else ('positive' if len(ss)==len(T) and all(v in ('positive','positive high only') for v in ss) else 'unresolved')
    summary.append(dict(name=name,status=status,records=items))
out=dict(hull_all_high=all(F(r['hull_lower'])>0 for r in records),active=[list(k) for k in sorted(active)],blocks=records,summary=summary)
if args.generate:
    np.savez_compressed(art,**created)
    (p/(prefix+'_result.json')).write_text(json.dumps(out,indent=2)+'\n')
else:
    expected={f'J{j}R{par}_P' for j,par in T}|{f'J{j}R{par}_h' for j,par in active}
    if any('floor_factors' in r for r in records):expected|={f'J1R-1_{name}_floor' for name,_,_ in matrices}
    assert set(saved)==expected
    assert out==json.loads((p/(prefix+'_result.json')).read_text())
print('EXACT HULL AUDIT',out['hull_all_high'],[(x['name'],x['status']) for x in summary],time.perf_counter()-tbegin,flush=True)

if args.hull_scan:
    assert out['hull_all_high'] and not args.generate
    exec(compile((p/'hull_scan.py').read_text(),'hull_scan.py','exec'))
