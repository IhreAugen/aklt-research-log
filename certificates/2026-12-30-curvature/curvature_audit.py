"""Exact finite-field rank witness for Schur curvature at frozen AKLT points.
Run through exact_spin.py --reflection --curvature-audit.
No numerical optimizer, numerical inverse, or floating spectral calculation.
"""
from itertools import combinations
import hashlib
outdir=p.parent/'2026-12-30-curvature'
active=[(0,1),(1,-1),(1,1),(2,1)]
archive=p/'high_hull_repair_factors.npz'
frozen=np.load(archive,allow_pickle=False)
primes=(100003,100019)
assert all(all(q%d for d in range(2,math.isqrt(q)+1)) for q in primes)
def modf(x,q):
    x=F(x)
    assert x.denominator%q
    return (x.numerator%q)*pow(x.denominator,-1,q)%q
def mod(A,q):
    return (np.asarray(A,dtype=object)%q).astype(np.int64)
def mul(A,B,q):
    assert A.shape[-1]==B.shape[0] and A.shape[-1]*(q-1)**2<2**62
    return (A@B)%q
def rank(A,q):
    A=mod(A,q).copy();m,n=A.shape
    chosen=[];rp=list(range(m));r=0
    for j in range(n):
        hits=np.flatnonzero(A[r:,j])
        if not len(hits):continue
        i=r+int(hits[0]);A[[r,i]]=A[[i,r]];rp[r],rp[i]=rp[i],rp[r]
        a=int(A[r,j]);chosen.append([rp[r],j,a])
        A[r]=(A[r]*pow(a,-1,q))%q
        A[r+1:]=(A[r+1:]-A[r+1:,j,None]*A[r])%q
        r+=1
        if r==m:break
    return r,chosen
def solve(A,b,q):
    n=len(A);A=mod(A,q);b=mod(b,q)
    arr=np.column_stack([A,b]).copy()
    for j in range(n):
        hits=np.flatnonzero(arr[j:,j]);assert len(hits),'bad reduction prime'
        k=j+int(hits[0]);arr[[j,k]]=arr[[k,j]]
        arr[j]=(arr[j]*pow(int(arr[j,j]),-1,q))%q
        col=arr[:,j].copy();col[j]=0
        arr=(arr-col[:,None]*arr[j])%q
    assert np.array_equal(arr[:,:n],np.eye(n,dtype=np.int64))
    x=arr[:,-1];assert np.array_equal(mul(A,x,q),b)
    return x
def prep(key,q):
    h=mod(frozen[f'J{key[0]}R{key[1]}_h'],q)
    hn=int(h@h)%q;assert hn
    O=(np.eye(len(h),dtype=np.int64)-((2*pow(hn,-1,q)%q)*np.outer(h,h)))%q
    assert np.array_equal(mul(O,O,q),np.eye(len(h),dtype=np.int64))
    n=np.sum(T[key]*T[key],axis=0,dtype=np.int64)
    sc=np.array([pow(2,-((int(x).bit_length()-1)//2),q) for x in n],dtype=np.int64)
    factors=[F(1,12),F(1,72)]+[F(1,2*6**len(w)) for w in basis]+[F(1,int(z['denominator'])),F(1,gl)]
    M=[]
    for m,f in zip(cache,factors):
        a=mod(m[key],q)
        a=(a*modf(f,q))%q
        a=(a*sc[:,None])%q
        a=(a*sc[None,:])%q
        a=mul(mul(O,a,q),O,q)
        assert np.array_equal(a,a.T)
        M.append(a)
    # [coeff c0,...,c34, delta] : absolute Z anchor=1+c0.
    dirs=[M[-2]]+M[2:-2]+[(-M[0])%q]
    assert len(dirs)==36
    base=(M[0]+M[1]+M[-2]+M[-1])%q
    return base,np.stack(dirs)
result=[]
for q in primes:
    mods={k:prep(k,q) for k in active}
    for name,path in cases:
        doc=json.loads(path.read_text())
        assert doc['basis_words']==basis and F(doc['delta'])==delta and doc['Z7_sha256']==cand['Z7_sha256']
        c=list(map(F,doc['coefficients']))+[delta]
        v=np.array([modf(x,q) for x in c],np.int64)
        rows=[];old=[];grad=[];block=[];control=[]
        for key,(a,Dm) in mods.items():
            Q=(a+np.einsum('i,ijk->jk',v,Dm))%q
            H=Q[1:,1:];b=Q[1:,0]
            x=solve(H,b,q)
            # exact Schur envelope Hessian factor D_b - D_H x.
            mat=(Dm[:,1:,0]-np.einsum('ijk,k->ij',Dm[:,1:,1:],x))%q
            rows.append(mat.T)
            old.append(Dm[:,0,0])
            # test the global tangent identity independently, with random
            # fixed-integer signed displacement; may skip if H(c') singular mod q.
            d=np.array([((i*37+11)%13)-6 for i in range(36)],np.int64)
            Q1=(Q+np.einsum('i,ijk->jk',d,Dm))%q
            H1=Q1[1:,1:];b1=Q1[1:,0]
            residual=(b1-mul(H1,x,q))%q
            assert np.array_equal(residual,mul(mat.T,d,q))
            y=solve(H1,b1,q);rsolve=solve(H1,residual,q)
            t=np.r_[1,(-x)%q]
            grad.append(np.array([int(t@mul(m,t,q))%q for m in Dm],dtype=np.int64))
            upper=int(t@mul(Q1,t,q))%q
            exact=(int(Q1[0,0])-int(b1@y))%q
            loss=int(residual@rsolve)%q
            assert (upper-exact)%q==loss
            control.append(True)
            block.append(dict(key=list(key),rows=len(mat.T),rank35=rank(mat.T[:,:35],q)[0],rank36=rank(mat.T,q)[0]))
        R=np.vstack(rows);A=np.stack(old)
        rr,piv=rank(R[:,:35],q);rr36,piv36=rank(R,q)
        lr,lp=rank(A[:,:35],q)
        gr,gp=rank(np.stack(grad)[:,:35],q)
        assert rr==35 and rr36==36 and lr==gr==4
        assert all(b['rank35']==35 and b['rank36']==36 for b in block)
        combos=[]
        for s in (1,2,3):
            for ix0 in combinations(range(4),s):
                z0=np.vstack([rows[i] for i in ix0])
                combos.append(dict(sectors=[list(active[i]) for i in ix0],r35=rank(z0[:,:35],q)[0],r36=rank(z0,q)[0]))
        rec=dict(prime=q,name=name,coefficient_file_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                 block_ranks=block,rank35=rr,rank36=rr36,low_rank35=lr,gradient_rank35=gr,gradient_pivots=gp,
                 pivots35=piv,pivots36=piv36,low_pivots=lp,subset_ranks=combos,identity_controls=control)
        print(q,name,'low/gradient rank',lr,gr,'Schur rank',rr,rr36,'per block',[(r['key'],r['rank35'],r['rank36']) for r in block],flush=True)
        result.append(rec)
report=dict(delta=str(delta),householder_archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
            order=['Z7']+basis+['delta'],records=result)
output=outdir/'rank_result.json'
if args.generate:
    output.write_text(json.dumps(report,indent=2)+'\n')
else:
    assert report==json.loads(output.read_text())
print('PASS modular curvature ranks and tangent identity')

if args.trace_ellipsoid:
    exec(compile((outdir/'exploratory.py').read_text(),'exploratory.py','exec'))
