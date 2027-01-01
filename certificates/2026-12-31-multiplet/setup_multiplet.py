"""Independent streamlined replay of the complete j=1 multiplicity oracle.
Run after exact_spin has rebuilt the old 29-term certificate in product basis
and performed exact CG block compression. No old numerical run or filter
matrix cache is required. The prior exact dual witnesses are frozen inputs.
"""
outdir=root/'certificates/2026-12-30-curvature'
out=json.loads((outdir/'j1_result.json').read_text())
d0=out['exact_dual'];weights0=list(map(F,d0['weights']))
assert min(weights0)>0 and sum(weights0)==1
upper0=F(0)
for ray,w in zip(d0['rays'],weights0):
    k=tuple(ray['key']);v=np.array(ray['v'],object)
    n=np.sum(T[k]*T[k],axis=0,dtype=np.int64).astype(object);N=int(v@(n*v))
    upper0+=w*F(int(v@raws[k]@v),den*N)
assert upper0==F(d0['upper']) and upper0<F(1,10**8)
print('PASS frozen 8-ray normalized weight and old intercept',float(upper0),flush=True)
# Reconstruct partial spin-1 projected products by an independent direct
# pair transfer Casimir, as in prior independent filter audit.
local7=[w for w in product((1,0,-1),repeat=7) if abs(sum(w))<=1]
loc={w:k for k,w in enumerate(local7)}
assert len(local7)==D
rows=[];cols=[];vals=[]
for i,w in enumerate(local7):
    rows.append(i);cols.append(i);vals.append(14+2*sum(w[a]*w[b] for a in range(7) for b in range(a+1,7)))
    for a in range(7):
        for b in range(7):
            if a!=b and w[a]<1 and w[b]>-1:
                v=list(w);v[a]+=1;v[b]-=1;rows.append(loc[tuple(v)]);cols.append(i);vals.append(2)
C7=sp.csr_matrix((np.array(vals,np.int64),(rows,cols)),shape=(D,D))
assert (C7-C7.T).nnz==0
lefts=np.array([loc[w[:7]] for w in w0]);rights=np.array([loc[w[1:]] for w in w0])
outerR=np.array([w[-1] for w in w0]);outerL=np.array([w[0] for w in w0])
def embed7(M,side):
    ix=lefts if side=='left' else rights;outer=outerR if side=='left' else outerL
    a=M[ix,:][:,ix].tocsr();c=a.tocoo()
    assert np.array_equal(outer[c.row],outer[c.col]);return a
def rownorm(A):return int(np.abs(A).sum(axis=1).max())
def product_safe(A,B):
    assert rownorm(A)*rownorm(B)<2**62
    M=(A@B).tocsr();M.eliminate_zeros();return M
def primitive_sparse(A):
    g=int(np.gcd.reduce(np.abs(A.data))) if A.nnz else 1
    assert g>0;A=A.copy();A.data//=g;return A
I7=sp.eye(D,dtype=np.int64,format='csr')
P7=I7
for l in range(8):
    if l!=1:P7=primitive_sparse(product_safe(P7,C7-l*(l+1)*I7))
assert rownorm(C7)*rownorm(P7)<2**61 and (C7@P7-2*P7).nnz==0
Am={1:np.array([[0,2],[0,0]],dtype=np.int64),0:np.diag([-1,1]),-1:np.array([[0,0],[-1,0]],dtype=np.int64)}
g7=[]
for w in local7:
    a=np.eye(2,dtype=np.int64)
    for m in w:a=a@Am[m]
    g7.append([int(np.trace(a)),int(a[0,0]-a[1,1])])
g7=np.array(g7,np.int64);rev7local=np.array([loc[w[::-1]] for w in local7])
assert np.array_equal(C7@g7,g7*np.array([0,2]))
assert np.array_equal(g7[rev7local],g7*np.array([-1,1]))
# Check direct original seven selected direction contractions against the exact
# archived dual, independently of numerical generators and old word cache.
h7=[]
for j in range(6):
    r=[];c=[];d=[]
    pairs={(1,1):1} # fill directly using explicit spin-2 CG vector per m
    vecs={2:{(1,1):1},1:{(1,0):1,(0,1):1},0:{(1,-1):1,(0,0):2,(-1,1):1},-1:{(-1,0):1,(0,-1):1},-2:{(-1,-1):1}}
    for i,w in enumerate(local7):
        pair=w[j:j+2];total=sum(pair);cs=vecs[total];factor=6 if abs(total)==2 else 3 if abs(total)==1 else 1
        for v,cv in cs.items():r.append(loc[w[:j]+v+w[j+2:]]);c.append(i);d.append(factor*cs[pair]*cv)
    H=sp.csr_matrix((np.array(d,np.int64),(r,c)),shape=(D,D))
    assert (product_safe(H,H)-6*H).nnz==0 and (embed7(H,'left')-hs[j]).nnz==0
    h7.append(H)
assert all(not (h@g7).any() for h in h7)
seeds7=[h7[0]-h7[5],h7[1]-h7[4],h7[2]-h7[3]]
for a,b in ((0,1),(0,2),(1,2),(0,5),(0,3),(1,4)):
    ab=product_safe(h7[a],h7[b]);rv0=product_safe(h7[5-a],h7[5-b]);seeds7.append(ab+ab.T-rv0-rv0.T)
rays0=[T[tuple(r['key'])].astype(object)@np.array(r['v'],object) for r in d0['rays']]
nm0=[int(v@v) for v in rays0];checked=0
for W in seeds7:
    Y7=primitive_sparse(product_safe(product_safe(P7,W),P7))
    Do=embed7(Y7,'right')-embed7(Y7,'left');Do.eliminate_zeros()
    if not Do.nnz:continue
    rn=rownorm(Do);zden=2**rn.bit_length()
    expected=F(0)
    for v,N,w in zip(rays0,nm0,weights0):
        maxv=max(abs(int(a)) for a in v)
        mv=Do@v.astype(np.int64) if rn*maxv<2**62 and maxv<2**62 else Do.toarray().astype(object)@v
        expected+=w*F(int(v@mv.astype(object)),N*zden)
    assert expected==0;checked+=1
assert checked==7
print('PASS seven archived word directions exactly annihilate frozen dual',checked,flush=True)
snapshot_M0,snapshot_den0=raws,den
# Shared complete basis builder has independent exact checks against old
# modular pivots and all response data. It then calls rank_one_pricing.
exec(compile((outdir/'full_j1_basis.py').read_text(),'full_j1_basis.py','exec'))
