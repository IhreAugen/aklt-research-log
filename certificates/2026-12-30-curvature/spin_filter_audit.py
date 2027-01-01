"""Exact integer high-spin filters and selection-rule regressions on 8 sites."""
from collections import Counter
from itertools import combinations
outdir=p.parent/'2026-12-30-curvature'
# Exact multiplicities from independent combinatorial count (weight and reversal).
nsite=7
weight=Counter();reversal=Counter()
for w in product((1,0,-1),repeat=nsite):
    weight[sum(w)]+=1
    if w==w[::-1]:reversal[sum(w)]+=1
dims=[]
for j in range(8):
    m=weight[j]-weight[j+1];r=reversal[j]-reversal[j+1]
    assert (m+r)%2==0
    even=(m+r)//2;odd=(m-r)//2
    # AKLT seven-site scalar has odd parity, triplet has even parity.
    ev=even-(j==1);od=odd-(j==0)
    dims.append(dict(j=j,even=ev,odd=od,odd_real_symmetric_dim=ev*od))
assert sum(x['odd_real_symmetric_dim'] for x in dims)==7542
assert sum(x['odd_real_symmetric_dim'] for x in dims if x['j']>=4)==717
# Partial Casimir on first 7 sites in M(total)=0, independently reconstructed
# R_plus, physical S_z. C = 2 R_- R_+ + S_z(S_z+1).
rows=[];cols=[]
for k,w in enumerate(w0):
    for i,a in enumerate(w[:7]):
        if a<1:
            rows.append(i1[w[:i]+(a+1,)+w[i+1:]]);cols.append(k)
R=sp.csr_matrix((np.ones(len(rows),dtype=np.int64),(rows,cols)),shape=(len(w1),D))
mz=np.array([sum(w[:7]) for w in w0],np.int64)
C=(2*(R.T@R)+sp.diags(mz*(mz+1),dtype=np.int64)).tocsr()
Id=sp.eye(D,dtype=np.int64,format='csr')
# Verify full C spectrum with exact matrix polynomial; take out gcd frequently.
def rownorm(A):return int(np.abs(A).sum(axis=1).max())
def product_safe(A,B):
    assert rownorm(A)*rownorm(B)<2**62
    M=(A@B).tocsr();M.eliminate_zeros();return M
def primitive_sparse(A):
    g=int(np.gcd.reduce(np.abs(A.data))) if A.nnz else 1
    assert g>0
    A=A.copy();A.data//=g;return A
P=Id
for j in range(8):P=primitive_sparse(product_safe(P,C-j*(j+1)*Id))
assert P.nnz==0
# Shift left seven sites to right seven sites; cyclic permutation on total M=0
# preserves the full magnetization block and is an exact tensor relocation.
shift=np.array([w0.index(w[1:]+w[:1]) for w in w0])
rev7=np.array([w0.index(w[:7][::-1]+w[7:]) for w in w0])
assert np.array_equal(np.sort(shift),np.arange(D))
assert (C[rev7,:][:,rev7]-C).nnz==0
assert (hs[0][shift,:][:,shift]-hs[1]).nnz==0
assert (hs[0][rev7,:][:,rev7]-hs[5]).nnz==0
# Filter for spin support j>=k. P acts on left seven sites. F(k) scaled to
# primitive integer matrix (division by a common gcd doesn't alter support).
filters=[];directions=[]
for cutoff in (2,3,4,5,6,7):
    P=Id
    for j in range(cutoff):P=primitive_sparse(product_safe(P,C-j*(j+1)*Id))
    assert P.nnz
    assert (P[rev7,:][:,rev7]-P).nnz==0
    # Reversal-odd SU(2)-invariant seven-site Y, preserves high-spin subspace.
    # Two seed words are checked; high spin selection is independent of seed.
    for seed in (0,1):
        W=hs[seed]-hs[5-seed]
        Y=primitive_sparse(product_safe(product_safe(P,W),P))
        assert (Y-Y.T).nnz==0 and (Y[rev7,:][:,rev7]+Y).nnz==0
        assert rownorm(C)*rownorm(Y)<2**61 and rownorm(Y)*int(np.abs(G).max())<2**62
        assert (C@Y-Y@C).nnz==0
        assert not (Y@G).any()
        Do=(Y[shift,:][:,shift]-Y).tocsr();Do.eliminate_zeros()
        # Reflection even, Casimir commute, exact kernel, no effect on J<cutoff-1.
        assert (Do-Do.T).nnz==0 and (Do[rev,:][:,rev]-Do).nnz==0
        assert rownorm(Do)*casmax<2**61 and rownorm(Do)*int(np.abs(G).max())<2**62
        assert (cas@Do-Do@cas).nnz==0 and not (Do@G).any()
        assert rownorm(Do)*int(np.max(np.abs(V)))<2**62
        Wv=Do@V
        assert not Wv[:,labels<cutoff-1].any()
        sectors=[]
        for key,lo,hi in zip(T,offs[:-1],offs[1:]):
            if Wv[:,lo:hi].any():sectors.append(list(key))
        filters.append(dict(cutoff=cutoff,seed=seed,nnz=Do.nnz,Y_nnz=Y.nnz,
                            maxabs=int(np.max(np.abs(Do.data))) if Do.nnz else 0,sectors=sectors))
        print('filter',cutoff,seed,'entries',Do.nnz,'affected',sectors,flush=True)
        if Do.nnz:directions.append((cutoff,seed,Do))
# Establish independence from all existing 35 directions in the ORIGINAL M=0
# entries by modular rank; no numerical Gram or spectral tolerance.
q=100003
assert all(q%d for d in range(2,math.isqrt(q)+1))
words=[m for a,m in piece[13:]]
# Pick a complete set of rows from flattened full matrices via streamed
# exact modular pivot; each sparse word has primitive integer coefficient.
# Work in a fixed deterministic selection. Independent if enough pivots are
# found, and incomplete rank never treated as upper bound.
base=[Znum]+[m.toarray() for m in words]
assert len(base)==35
# Full rows may be millions; use all nonzero original product-basis entries
# of the new directions plus a regular deterministic sampling, then enlarge
# automatically if insufficient. Shape ~8e4*45 is small.
selection=set(range(0,D*D,17))
for _,_,m in directions:
    a=m.tocoo();selection.update((a.row*D+a.col).tolist())
sel=np.array(sorted(selection),dtype=np.int64)
def reduced_rank(cols):
    A=np.stack([(np.asarray(m).reshape(-1)[sel]%q).astype(np.int64) for m in cols],axis=1)
    pivots=[];r=0
    for j in range(A.shape[1]):
        k=np.flatnonzero(A[r:,j])
        if not len(k):continue
        k=r+int(k[0]);A[[r,k]]=A[[k,r]]
        A[r]=(A[r]*pow(int(A[r,j]),-1,q))%q
        A[r+1:]=(A[r+1:]-A[r+1:,j,None]*A[r])%q
        r+=1;pivots.append(j)
    return r,pivots
# High-only directions need not be mutually independent; record exact lower bound.
high=[(k,s,m) for k,s,m in directions if k>=4]
rank0,p0=reduced_rank(base);assert rank0==35
rankh,ph=reduced_rank(base+[m.toarray() for k,s,m in high])
assert rankh>35
print('high-spin rank lower bound',rankh,'new pivot columns',ph[35:],flush=True)
data=dict(dims=dims,filters=filters,prime=q,selection_size=len(sel),rank_base=rank0,rank_augmented=rankh,
          high_directions=[[k,s] for k,s,m in high],pivots=ph)
f=outdir/'spin_filter_result.json'
if args.generate:f.write_text(json.dumps(data,indent=2)+'\n')
else:assert data==json.loads(f.read_text())
print('PASS exact spin-support filters')
# Low-only analogues: spin j=0 and spin j=1 separately. Seed choices
# fixed before optimizing anything. All annihilate the seven-site ground
# because each starts/ends in a single h bond or Hermitian word.
low_records=[];lowdirs=[]
for j in (0,1):
    P=Id
    for l in range(8):
        if l!=j:P=primitive_sparse(product_safe(P,C-l*(l+1)*Id))
    assert P.nnz
    # Scalar polynomial filter is proportional to P_j (no arbitrary cutoff).
    assert rownorm(C)*rownorm(P)<2**61
    assert (C@P-j*(j+1)*P).nnz==0
    seeds=[hs[0]-hs[5],hs[1]-hs[4],hs[2]-hs[3]]
    for a,b in ((0,1),(0,2),(1,2),(0,5),(0,3),(1,4)):
        w=symword((a,b));wr=symword((5-a,5-b))
        seeds.append(w-wr)
    for i,W in enumerate(seeds):
        Y=primitive_sparse(product_safe(product_safe(P,W),P))
        assert (Y-Y.T).nnz==0 and (Y[rev7,:][:,rev7]+Y).nnz==0
        assert rownorm(C)*rownorm(Y)<2**61 and rownorm(Y)*int(np.abs(G).max())<2**62
        assert (C@Y-Y@C).nnz==0 and not (Y@G).any()
        Do=(Y[shift,:][:,shift]-Y).tocsr();Do.eliminate_zeros()
        assert (Do-Do.T).nnz==0 and (Do[rev,:][:,rev]-Do).nnz==0
        assert rownorm(Do)*casmax<2**61 and rownorm(Do)*int(np.abs(G).max())<2**62 and rownorm(Do)*int(np.abs(V).max())<2**62
        assert (cas@Do-Do@cas).nnz==0 and not (Do@G).any()
        Wv=Do@V
        assert not Wv[:,labels>j+1].any()
        assert not Wv[:,labels<abs(j-1)].any()
        sectors=[list(k) for k,lo,hi in zip(T,offs[:-1],offs[1:]) if Wv[:,lo:hi].any()]
        den=2**max(0,rownorm(Do).bit_length())
        low_records.append(dict(j=j,seed=i,nnz=Do.nnz,den=den,sectors=sectors))
        if Do.nnz:
            lowdirs.append((j,i,Do,den))
        print('low-only filter',j,i,Do.nnz,sectors,flush=True)
# Independent from old dictionary and six high-only words: exact modular
# rank on a fixed sampled product-basis row set (same witness strategy).
# Avoid caching huge object arrays; each new integer direction is sparse.
# Numerical generation deferred to a separate file; this first step proves selection.
low_rank,low_piv=reduced_rank(base+[m.toarray() for k,s,m in high]+[m.toarray() for j,i,m,d in lowdirs])
low_data=dict(records=low_records,rank35_plus6_plus_low=low_rank,pivots=low_piv,
              low_directions=[[j,i] for j,i,m,d in lowdirs])
lowfile=outdir/'low_filter_result.json'
if args.generate:lowfile.write_text(json.dumps(low_data,indent=2)+'\n')
else:assert low_data==json.loads(lowfile.read_text())
print('low-only rank',low_rank,flush=True)

if args.targeted_audit:
    exec(compile((outdir/'independent_filter.py').read_text(),'independent_filter.py','exec'))
    exec(compile((outdir/'sector_rank.py').read_text(),'sector_rank.py','exec'))
    exec(compile((outdir/'targeted.py').read_text(),'targeted.py','exec'))
