"""Complete real j=1, reflection-odd, ground-kernel basis and exact dual readout.

Use projected product columns, not a hand-chosen word dictionary. Lift the
M=0 basis into M=±1 by integer total raising/lowering. Each pair of opposite
parity multiplets defines a spin-scalar Hermitian matrix unit. This checks the
old seven-direction dual on the *entire* 2016-dimensional allowed j=1 space.
"""
assert out['exact_dual'] is not None
d0=out['exact_dual'];yw=list(map(F,d0['weights']))
rv=[T[tuple(r['key'])].astype(object)@np.array(r['v'],dtype=object) for r in d0['rays']]
nm=[int(v@v) for v in rv]
assert (C7@P7-2*P7).nnz==0
zero=np.flatnonzero(np.array([sum(w)==0 for w in local7]))
localzero=[local7[i] for i in zero];zloc={w:i for i,w in enumerate(localzero)}
r0=np.array([zloc[w[::-1]] for w in localzero])
P0=P7[zero,:][:,zero].toarray().astype(object)
g=g7[zero,1].astype(object);gn=int(g@g);assert gn>0
p0=100019
def choose_columns(A,rank_want):
    B=(A%p0).astype(np.int64);piv=[];rr=0
    for i in range(B.shape[1]):
        hit=np.flatnonzero(B[rr:,i])
        if not len(hit):continue
        j=rr+int(hit[0]);B[[rr,j]]=B[[j,rr]]
        x=int(B[rr,i]);piv.append(i)
        B[rr]=B[rr]*pow(x,-1,p0)%p0
        B[rr+1:]=(B[rr+1:]-B[rr+1:,i,None]*B[rr])%p0
        rr+=1
    assert rr==rank_want
    return piv
def primitive_obj(v):
    gg=math.gcd(*map(int,v))
    return v//gg if gg else v
bases={}
for parity,want in ((1,48),(-1,42)):
    A=P0+parity*P0[r0,:]
    if parity==1:A=gn*A-np.outer(g,g@A)
    A=np.stack([primitive_obj(v) for v in A.T],axis=1)
    choose=choose_columns(A,want);U=np.zeros((D,want),object);U[zero]=A[:,choose]
    assert np.array_equal(U[rev7local],parity*U)
    assert not (g7.astype(object).T@U).any()
    assert max(abs(int(a)) for a in U.flat)<2**31
    U=U.astype(np.int64)
    assert (C7@U==2*U).all()
    # Raising/lowering matrix on partial magnetization 0 only. At j=1 the
    # scaled total S±/sqrt(2) have unit matrix element from m=0 to ±1.
    multiplets={0:U}
    for sign in (-1,1):
        rows=[];cols=[]
        for pidx in zero:
            st=local7[pidx]
            for site in range(7):
                if -1<=st[site]+sign<=1:
                    ns=st[:site]+(st[site]+sign,)+st[site+1:]
                    rows.append(loc[ns]);cols.append(pidx)
        R=sp.csr_matrix((np.ones(len(rows),np.int64),(rows,cols)),shape=(D,D))
        L=R@U
        assert np.array_equal(L[rev7local],parity*L)
        assert not (L[np.array([sum(w)!=sign for w in local7])]).any()
        assert D*int(np.abs(L).max())**2<2**62 and D*int(np.abs(U).max())**2<2**62
        assert np.array_equal(L.T@L,U.T@U) and (C7@L==2*L).all()
        multiplets[sign]=L
    bases[parity]=(choose,multiplets)
E=bases[1][1];O=bases[-1][1]
assert len(bases[1][0])*len(bases[-1][0])==2016
# Map each total-M=0 witness to both partial seven-site index orders.  All
# local7 states carry m in {-1,0,1}; the other spin's m is uniquely fixed.
coeffweights=[2*w/N for w,N in zip(yw,nm)]
common=math.lcm(*(w.denominator for w in coeffweights))
A=np.zeros((48,42),object)
for v,w in zip(rv,coeffweights):
    L=np.zeros(D,object);R=np.zeros(D,object);L[lefts]=v;R[rights]=v
    part=np.zeros((48,42),object)
    for m in (-1,0,1):
        EL=E[m].astype(object).T@L;OL=O[m].astype(object).T@L
        ER=E[m].astype(object).T@R;OR=O[m].astype(object).T@R
        part+=np.outer(ER,OR)-np.outer(EL,OL)
    A+=int(w*common)*part
# Normalize each matrix unit conservatively by an explicit power-of-two row
# norm upper bound for the two embedded operators. No floating rank scores.
scores=[]
for a in range(48):
    for b in range(42):
        bound=0
        for m in (-1,0,1):
            u=E[m][:,a];v=O[m][:,b]
            s=int(np.abs(u).max())*int(np.abs(v).sum())+int(np.abs(v).max())*int(np.abs(u).sum())
            bound=max(bound,2*s)
        zden=2**bound.bit_length()
        scores.append((abs(F(int(A[a,b]),common*zden)),a,b,zden))
scores.sort(key=lambda v:(-v[0],v[1],v[2]))
# Every entry is an exact dual response in a complete basis. Validate top
# three directly with a seven-site matrix unit and the 8 product-basis rays.
directs=[]
for score,a,b,zden in scores[:3]:
    Y=np.zeros((D,D),np.int64)
    for m in (-1,0,1):
        u=E[m][:,a];v=O[m][:,b]
        assert 6*int(np.abs(u).max())*int(np.abs(v).max())<2**62
        Y+=np.outer(u,v)+np.outer(v,u)
    Y=sp.csr_matrix(Y)
    assert (Y[rev7local,:][:,rev7local]+Y).nnz==0
    Do=embed7(Y,'right')-embed7(Y,'left');Do.eliminate_zeros()
    rn=rownorm(Do);assert rn<zden and rn*casmax<2**61 and rn*int(np.abs(V).max())<2**62
    assert (Do@cas-cas@Do).nnz==0 and not (Do@G).any()
    assert not (Do@V)[:,labels>2].any()
    contracted=F(0)
    for v,N,w in zip(rv,nm,yw):
        vmax=max(abs(int(z)) for z in v)
        mv=(Do@v.astype(np.int64)).astype(object) if rn*vmax<2**62 else Do.toarray().astype(object)@v
        contracted+=w*F(int(v@mv),zden*N)
    assert contracted==F(int(A[a,b]),common*zden)
    directs.append(dict(a=a,b=b,even_column=bases[1][0][a],odd_column=bases[-1][0][b],den=zden,
                        response=str(contracted),absolute=float(abs(contracted))))
nz=sum(int(v)!=0 for v in A.flat);assert nz>0
digest=hashlib.sha256(json.dumps([[int(x) for x in r] for r in A],separators=(',',':')).encode()).hexdigest()
report=dict(even_columns=bases[1][0],odd_columns=bases[-1][0],basis_dimension=2016,response_numerator_sha256=digest,
            denominator=str(common),nonzero_responses=nz,top_three=directs)
f=outdir/'full_j1_result.json'
if args.full_j1_generate:f.write_text(json.dumps(report,indent=2)+'\n')
else:assert report==json.loads(f.read_text())
print('PASS full j1 basis: 48 x 42, nonzero old-dual responses',nz,'best normalized',directs[0]['absolute'],flush=True)

if args.multiplet_audit:
    exec(compile((outdir.parent/'2026-12-31-multiplet'/'rank_one_pricing.py').read_text(),'rank_one_pricing.py','exec'))
