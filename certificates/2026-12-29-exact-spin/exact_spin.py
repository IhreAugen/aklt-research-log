"""Rebuild the physical matrix and verify its dyadic factor using exact integer arithmetic."""
from pathlib import Path
from itertools import product
from fractions import Fraction as F
import argparse,gzip,json,hashlib,math,sys,numpy as np,scipy.sparse as sp
root=Path(__file__).resolve().parents[2]
parser=argparse.ArgumentParser()
parser.add_argument('certificate',nargs='?',default='certificates/2026-12-27-schur29/pass29',type=Path)
parser.add_argument('--generate',action='store_true')
parser.add_argument('--reflection',action='store_true')
parser.add_argument('--family-audit',action='store_true')
parser.add_argument('--high-hull',action='store_true')
parser.add_argument('--hull-repair',action='store_true')
parser.add_argument('--hull-scan',action='store_true')
parser.add_argument('--boundary-audit',action='store_true')
parser.add_argument('--curvature-audit',action='store_true')
parser.add_argument('--trace-ellipsoid',action='store_true')
parser.add_argument('--spin-filter-audit',action='store_true')
parser.add_argument('--targeted-audit',action='store_true')
parser.add_argument('--sparse-targeted',action='store_true')
parser.add_argument('--sparse-generate',action='store_true')
parser.add_argument('--j1-audit',action='store_true')
parser.add_argument('--j1-generate',action='store_true')
parser.add_argument('--dual-expand',action='store_true')
parser.add_argument('--dual-expand-generate',action='store_true')
parser.add_argument('--full-j1-audit',action='store_true')
parser.add_argument('--full-j1-generate',action='store_true')
parser.add_argument('--full-space-audit',action='store_true')
parser.add_argument('--full-space-generate',action='store_true')
parser.add_argument('--scan-generate',action='store_true')
parser.add_argument('--multiplet-audit',action='store_true')
parser.add_argument('--multiplet-standalone',action='store_true')
parser.add_argument('--multiplet-inertia',action='store_true')
parser.add_argument('--multiplet-inertia-generate',action='store_true')
parser.add_argument('--multiplet-generate',action='store_true')
parser.add_argument('--multiplet-compress',action='store_true')
parser.add_argument('--multiplet-compress-generate',action='store_true')
parser.add_argument('--multiplet-cone',action='store_true')
parser.add_argument('--multiplet-cone-generate',action='store_true')
parser.add_argument('--multiplet-cone-intervals',action='store_true')
parser.add_argument('--multiplet-cone-intervals-generate',action='store_true')
parser.add_argument('--multiplet-boundary',action='store_true')
parser.add_argument('--multiplet-boundary-generate',action='store_true')
parser.add_argument('--multiplet-rank-ceiling',action='store_true')
parser.add_argument('--multiplet-rank-ceiling-generate',action='store_true')
parser.add_argument('--multiplet-target-sweep',action='store_true')
parser.add_argument('--multiplet-target-sweep-generate',action='store_true')
parser.add_argument('--multiplet-fusion',action='store_true')
parser.add_argument('--multiplet-fusion-generate',action='store_true')
parser.add_argument('--multiplet-annihilator',action='store_true')
parser.add_argument('--multiplet-annihilator-generate',action='store_true')
parser.add_argument('--multiplet-sweep-boundary',action='store_true')
parser.add_argument('--multiplet-sweep-boundary-generate',action='store_true')
parser.add_argument('--multiplet-channel-price',action='store_true')
parser.add_argument('--multiplet-channel-price-generate',action='store_true')
parser.add_argument('--multiplet-escape-preflight',action='store_true')
parser.add_argument('--multiplet-escape-search',action='store_true')
parser.add_argument('--multiplet-full-pure-dual',action='store_true')
parser.add_argument('--multiplet-full-pure-dual-generate',action='store_true')
parser.add_argument('--multiplet-pure-separation',action='store_true')
parser.add_argument('--multiplet-pure-separation-generate',action='store_true')
parser.add_argument('--multiplet-rank-two-dual',action='store_true')
parser.add_argument('--multiplet-rank-two-dual-generate',action='store_true')
parser.add_argument('--multiplet-cross-rank-two',action='store_true')
parser.add_argument('--multiplet-cross-rank-two-generate',action='store_true')
parser.add_argument('--multiplet-sector-primal',action='store_true')
parser.add_argument('--multiplet-sector-primal-generate',action='store_true')
parser.add_argument('--multiplet-group-primal',action='store_true')
parser.add_argument('--multiplet-group-primal-generate',action='store_true')
parser.add_argument('--multiplet-rank-two-nonaligned',action='store_true')
parser.add_argument('--multiplet-rank-two-nonaligned-generate',action='store_true')
parser.add_argument('--multiplet-pair-cover',action='store_true')
parser.add_argument('--multiplet-pair-cover-generate',action='store_true')
parser.add_argument('--multiplet-ring-response',action='store_true')
parser.add_argument('--multiplet-ring-response-generate',action='store_true')
parser.add_argument('--multiplet-triple-cover',action='store_true')
parser.add_argument('--multiplet-triple-cover-generate',action='store_true')
parser.add_argument('--multiplet-mass-bound',action='store_true')
parser.add_argument('--multiplet-mass-bound-generate',action='store_true')
parser.add_argument('--multiplet-rank-three-core',action='store_true')
parser.add_argument('--multiplet-rank-three-core-generate',action='store_true')
parser.add_argument('--multiplet-support-refine',action='store_true')
parser.add_argument('--multiplet-support-refine-generate',action='store_true')
parser.add_argument('--multiplet-energy-bound',action='store_true')
parser.add_argument('--multiplet-energy-bound-generate',action='store_true')
parser.add_argument('--multiplet-core-refine',action='store_true')
parser.add_argument('--multiplet-core-refine-generate',action='store_true')
parser.add_argument('--multiplet-necessary-rank-three',action='store_true')
parser.add_argument('--multiplet-necessary-rank-three-generate',action='store_true')
parser.add_argument("--multiplet-core-newton",action="store_true")
parser.add_argument("--multiplet-core-newton-generate",action="store_true")
parser.add_argument("--multiplet-range-exclusion",action="store_true")
parser.add_argument("--multiplet-range-exclusion-generate",action="store_true")
parser.add_argument("--multiplet-krylov-profile",action="store_true")
parser.add_argument("--multiplet-krylov-profile-generate",action="store_true")
parser.add_argument("--multiplet-exclusive-core",action="store_true")
parser.add_argument("--multiplet-exclusive-core-generate",action="store_true")
parser.add_argument("--multiplet-krylov-responses",action="store_true")
parser.add_argument("--multiplet-krylov-responses-generate",action="store_true")
parser.add_argument("--multiplet-exclusive-certify",action="store_true")
parser.add_argument("--multiplet-exclusive-certify-generate",action="store_true")
parser.add_argument("--multiplet-cancellation-bound",action="store_true")
parser.add_argument("--multiplet-cancellation-bound-generate",action="store_true")
parser.add_argument("--multiplet-core-complete",action="store_true")
parser.add_argument("--multiplet-core-complete-generate",action="store_true")
parser.add_argument("--multiplet-four-core",action="store_true")
parser.add_argument("--multiplet-four-core-generate",action="store_true")
parser.add_argument("--multiplet-four-complete",action="store_true")
parser.add_argument("--multiplet-four-complete-generate",action="store_true")
parser.add_argument("--multiplet-four-J3minus",action="store_true",dest="multiplet_four_J3minus")
parser.add_argument("--multiplet-four-J3minus-generate",action="store_true",dest="multiplet_four_J3minus_generate")
parser.add_argument("--multiplet-four-J3minus-mass-generate",action="store_true",dest="multiplet_four_J3minus_mass_generate")
parser.add_argument("--multiplet-leaf-scan", choices=["2minus","3plus","4minus","4plus","bothlow"])
parser.add_argument("--multiplet-leaf-scan-generate",action="store_true")
args=parser.parse_args()
if args.multiplet_leaf_scan:args.multiplet_standalone=True
if args.multiplet_four_J3minus_mass_generate:args.multiplet_standalone=True
if args.multiplet_four_J3minus_generate:args.multiplet_four_J3minus=True
if args.multiplet_four_J3minus:args.multiplet_standalone=True
if args.multiplet_four_complete_generate:args.multiplet_four_complete=True
if args.multiplet_four_complete:args.multiplet_standalone=True
if args.multiplet_four_core_generate:args.multiplet_four_core=True
if args.multiplet_four_core:args.multiplet_standalone=True
if args.multiplet_core_complete_generate:args.multiplet_core_complete=True
if args.multiplet_core_complete:args.multiplet_standalone=True
if args.multiplet_cancellation_bound_generate:args.multiplet_cancellation_bound=True
if args.multiplet_cancellation_bound:args.multiplet_standalone=True
if args.multiplet_exclusive_certify_generate:args.multiplet_exclusive_certify=True
if args.multiplet_exclusive_certify:args.multiplet_standalone=True
if args.multiplet_krylov_responses_generate:args.multiplet_krylov_responses=True
if args.multiplet_krylov_responses:args.multiplet_standalone=True
if args.multiplet_exclusive_core_generate:args.multiplet_exclusive_core=True
if args.multiplet_exclusive_core:args.multiplet_standalone=True
if args.multiplet_krylov_profile_generate:args.multiplet_krylov_profile=True
if args.multiplet_krylov_profile:args.multiplet_standalone=True
if args.multiplet_range_exclusion_generate:args.multiplet_range_exclusion=True
if args.multiplet_range_exclusion:args.multiplet_standalone=True
if args.multiplet_core_newton_generate:args.multiplet_core_newton=True
if args.multiplet_core_newton:args.multiplet_standalone=True
if args.multiplet_necessary_rank_three_generate:args.multiplet_necessary_rank_three=True
if args.multiplet_necessary_rank_three:args.multiplet_standalone=True
if args.multiplet_core_refine_generate:args.multiplet_core_refine=True
if args.multiplet_core_refine:args.multiplet_standalone=True
if args.multiplet_energy_bound_generate:args.multiplet_energy_bound=True
if args.multiplet_energy_bound:args.multiplet_standalone=True
if args.multiplet_support_refine_generate:args.multiplet_support_refine=True
if args.multiplet_support_refine:args.multiplet_standalone=True
if args.multiplet_rank_three_core_generate:args.multiplet_rank_three_core=True
if args.multiplet_rank_three_core:args.multiplet_standalone=True
if args.multiplet_mass_bound_generate:args.multiplet_mass_bound=True
if args.multiplet_mass_bound:args.multiplet_standalone=True
if args.multiplet_triple_cover_generate:args.multiplet_triple_cover=True
if args.multiplet_triple_cover:args.multiplet_standalone=True
if args.multiplet_ring_response_generate:args.multiplet_ring_response=True
if args.multiplet_ring_response:args.multiplet_standalone=True
if args.multiplet_pair_cover_generate:args.multiplet_pair_cover=True
if args.multiplet_pair_cover:args.multiplet_standalone=True
if args.multiplet_rank_two_nonaligned_generate:args.multiplet_rank_two_nonaligned=True
if args.multiplet_rank_two_nonaligned:args.multiplet_standalone=True
if args.multiplet_group_primal_generate:args.multiplet_group_primal=True
if args.multiplet_group_primal:args.multiplet_standalone=True
if args.multiplet_sector_primal_generate:args.multiplet_sector_primal=True
if args.multiplet_sector_primal:args.multiplet_standalone=True
if args.multiplet_cross_rank_two_generate:args.multiplet_cross_rank_two=True
if args.multiplet_cross_rank_two:args.multiplet_standalone=True
if args.multiplet_rank_two_dual_generate:args.multiplet_rank_two_dual=True
if args.multiplet_rank_two_dual:args.multiplet_standalone=True
if args.multiplet_pure_separation_generate:args.multiplet_pure_separation=True
if args.multiplet_pure_separation:args.multiplet_standalone=True
if args.multiplet_full_pure_dual_generate:args.multiplet_full_pure_dual=True
if args.multiplet_full_pure_dual:args.multiplet_standalone=True
if args.multiplet_escape_search:args.multiplet_standalone=True
if args.multiplet_escape_preflight:args.multiplet_standalone=True
if args.multiplet_channel_price_generate:args.multiplet_channel_price=True
if args.multiplet_channel_price:args.multiplet_standalone=True
if args.multiplet_sweep_boundary_generate:args.multiplet_sweep_boundary=True
if args.multiplet_sweep_boundary:args.multiplet_standalone=True
if args.multiplet_annihilator_generate:args.multiplet_annihilator=True
if args.multiplet_annihilator:args.multiplet_standalone=True
if args.multiplet_fusion_generate:args.multiplet_fusion=True
if args.multiplet_fusion:args.multiplet_standalone=True
if args.multiplet_target_sweep_generate:args.multiplet_target_sweep=True
if args.multiplet_target_sweep:args.multiplet_standalone=True
if args.multiplet_rank_ceiling_generate:args.multiplet_rank_ceiling=True
if args.multiplet_rank_ceiling:args.multiplet_standalone=True
if args.multiplet_boundary_generate:args.multiplet_boundary=True
if args.multiplet_boundary:args.multiplet_standalone=True
if args.multiplet_cone_intervals_generate:args.multiplet_cone_intervals=True
if args.multiplet_cone_intervals:args.multiplet_standalone=True
if args.multiplet_cone_generate:args.multiplet_cone=True
if args.multiplet_cone:args.multiplet_standalone=True
if args.multiplet_compress_generate:args.multiplet_compress=True
if args.multiplet_compress:args.multiplet_standalone=True
if args.multiplet_inertia_generate:args.multiplet_inertia=True
if args.multiplet_inertia:args.multiplet_standalone=True
if args.multiplet_generate or args.multiplet_standalone:args.multiplet_audit=True
if args.multiplet_audit:args.full_j1_audit=True
if args.full_space_generate:args.full_space_audit=True
if args.full_space_audit:args.sparse_targeted=True
if args.full_j1_generate:args.full_j1_audit=True
if args.full_j1_audit:args.j1_audit=True
if args.dual_expand_generate:args.dual_expand=True
if args.dual_expand:args.j1_audit=True
if args.j1_generate:args.j1_audit=True
if args.j1_audit:args.sparse_targeted=True
if args.sparse_generate:args.sparse_targeted=True
if args.sparse_targeted:args.targeted_audit=True
if args.trace_ellipsoid:args.curvature_audit=True
if args.hull_scan:args.hull_repair=True
assert not args.scan_generate or args.hull_scan
dpath=args.certificate if args.certificate.is_absolute() else root/args.certificate
cand=json.loads((dpath/'certificate.json').read_text())
delta=F(cand['delta'])
tau=F(cand['shift'])
basis=cand['basis_words']
coeff=list(map(F,cand['coefficients']))
assert len(basis)+1==len(coeff)
assert basis[:26]==json.loads((root/'data/cubic_basis.json').read_text())
assert all(1<=len(w)<=4 and all(0<=j<=5 for j in w) for w in basis)
ws=list(product((1,0,-1),repeat=8)); ix=[i for i,w in enumerate(ws) if sum(w)==0]
js={j:i for i,j in enumerate(ix)}
D=len(ix)
def eye(n):return sp.eye(3**n,dtype=np.int64,format='csr')
sz=np.diag([1,0,-1]); e=np.diag([1,1],1)
s=np.kron(sz,sz)+np.kron(e,e.T)+np.kron(e.T,e)
m=s@s+3*s+2*np.eye(9,dtype=np.int64)
assert (m@m==6*m).all() and np.trace(m)==30
hs=[sp.kron(sp.kron(eye(j),sp.csr_matrix(m)),eye(6-j),format='csr')[ix][:,ix] for j in range(7)]
def symword(w):
 a=hs[w[0]]
 for j in w[1:]:a=a@hs[j]
 return a+a.T
def cobound(w):
 mir=tuple(5-j for j in w)
 shift=lambda u:tuple(j+1 for j in u)
 return (symword(shift(w))-symword(shift(mir))-symword(w)+symword(mir))
z7=gzip.decompress((root/'data/z7.json.gz').read_bytes()); z=json.loads(z7)
assert hashlib.sha256(z7).hexdigest()==cand['Z7_sha256']
piece=[((1-delta)/12, hs[0]+hs[6])]
piece.extend((F(1,72),symword((j,e))) for e in [0,6] for j in range(7) if j!=e)
assert len(basis)==len(coeff)-1
piece.extend((c/(2*6**len(w)),cobound(w)) for c,w in zip(coeff[1:],basis))
zc=(1+coeff[0])/int(z['denominator'])
A={1: np.array([[0,2],[0,0]]),0:np.diag([-1,1]),-1:np.array([[0,0],[-1,0]])}
Gref=[]
for i in ix:
 a=np.eye(2,dtype=np.int64)
 for j in ws[i]:a=a@A[j]
 Gref.append(a.diagonal().tolist())
G=np.array(Gref,dtype=np.int64)
assert all(not (h@G).any() for h in hs)
assert np.array_equal(G.T@G,[[3281,1],[1,3281]])
gl=100*10764960
assert tau>0
den=math.lcm(zc.denominator,gl,*[a.denominator for a,m in piece])
B=np.zeros((D,D),dtype=object)
Znum=np.zeros((D,D),dtype=object)
def inte(a):
 r=den*a; assert r.denominator==1; return r.numerator
for a,m in piece:
 m=m.tocoo(); ai=inte(a)
 for i,j,x in zip(m.row,m.col,m.data): B[i,j]+=ai*int(x)
Zm={(i,j):int(v) for i,j,v in z['entries']}
zi=inte(zc)
# Each diagonal outer spin is an exact tensor selection; use index decomposition.
groups_first=[[a for a in ix if a//2187==b] for b in range(3)]
groups_last=[[a for a in ix if a%3==b] for b in range(3)]
for groups,off,sgn in [(groups_first,lambda x:x%2187,1),(groups_last,lambda x:x//3,-1)]:
 for group in groups:
  for i in group:
   for j in group:
    y=Zm.get((off(i),off(j)),0)
    if y:
        B[js[i],js[j]]+=sgn*zi*y
        Znum[js[i],js[j]]+=sgn*y
assert np.array_equal(B,B.T) and not (B@G.astype(object)).any()
B+=G@np.array([[3281,-1],[-1,3281]],dtype=object)@G.T*inte(F(1,gl))
# Integer basis of M=0, built by recursively coupling integer spin-1 highest weights.
import time
from collections import defaultdict
start=time.perf_counter()
def lower(v,n):
    w=np.zeros_like(v, dtype=np.int64)
    for k in range(n):
        q=3**(n-k-1)
        t=v.reshape(-1,3,q); u=w.reshape(-1,3,q)
        u[:,1:,:]+=t[:,:2,:]
    return w
def primitive(v):
    g=int(np.gcd.reduce(np.abs(v)));assert g>0
    return v//g
def basis_high(n):
    paths=[(1,np.array([1,0,0],dtype=np.int64))]
    for l in range(1,n):
        nextpaths=[]
        for j,v in paths:
            x=np.kron(v,[1,0,0]); nextpaths.append((j+1,primitive(x)))
            if j:
                v1=lower(v,l)
                x=np.kron(v1,[1,0,0])-j*np.kron(v,[0,1,0])
                nextpaths.append((j,primitive(x)))
                v2=lower(v1,l)
                x=np.kron(v2,[1,0,0])-(2*j-1)*np.kron(v1,[0,1,0])+j*(2*j-1)*np.kron(v,[0,0,1])
                nextpaths.append((j-1,primitive(x)))
        paths=nextpaths
    return paths
def reverse(v,n):
    return v.reshape([3]*n).transpose(tuple(reversed(range(n)))).reshape(-1)
def balanced_high():
    # Mirrored right-half basis means reflection simply exchanges pair labels.
    halves=basis_high(4)
    for a,(j,u) in enumerate(halves):
        for b in range(a,len(halves)):
            k,v=halves[b]; v=reverse(v,4)
            us=[u];vs=[v]
            for _ in range(2*j):us.append(lower(us[-1],4))
            for _ in range(2*k):vs.append(lower(vs[-1],4))
            for l in range(2*min(j,k)+1):
                J=j+k-l;c=[F(1)]
                for i in range(l):
                    c.append(-c[-1]*F((l-i)*(2*k-l+i+1),(i+1)*(2*j-i)))
                # Object during construction prevents any hidden int overflow.
                cd=math.lcm(*[x.denominator for x in c])
                x=sum(int(t*cd)*np.kron(us[i].astype(object),vs[l-i].astype(object)) for i,t in enumerate(c))
                g=math.gcd(*map(int,x)); x=x//g
                assert max(abs(int(t)) for t in x)<2**40
                x=x.astype(np.int64)
                for _ in range(J): x=primitive(lower(x,8))
                y=reverse(x,8)
                if a==b:
                    assert np.array_equal(x,y) or np.array_equal(x,-y)
                    yield (J,1 if np.array_equal(x,y) else -1),x
                else:
                    assert int(x@ y)==0
                    yield (J,1),primitive(x+y)
                    yield (J,-1),primitive(x-y)
vs=defaultdict(list)
if args.reflection:
    for key,v in balanced_high():
        assert not np.delete(v,ix).any()
        vs[key].append(primitive(v[ix]))
else:
    for j,v in basis_high(8):
        for _ in range(j): v=primitive(lower(v,8))
        assert not np.delete(v,ix).any()
        vs[(j,0)].append(primitive(v[ix]))
T={key:np.stack(vs[key],axis=1) for key in sorted(vs)}
labels=np.concatenate([np.full(t.shape[1],key[0]) for key,t in T.items()])
parity=np.concatenate([np.full(t.shape[1],key[1]) for key,t in T.items()])
V=np.column_stack(list(T.values()))
assert V.shape==(D,D)
assert np.max(np.abs(V))<2**20
# exact column Gram: float binary64 is exact at the verified integer bound.
assert D*int(np.max(np.abs(V)))**2<2**53
VG=(V.T.astype(float)@V.astype(float)).astype(np.int64)
norm=np.diag(VG);assert np.all(norm>0) and np.array_equal(VG,np.diag(norm))
# Independent exact Casimir check. At M=0, J^2=2R_+^T R_+, R_+=S_+/sqrt(2).
w0=[ws[i] for i in ix]; w1=[w for w in ws if sum(w)==1]; i1={w:i for i,w in enumerate(w1)}
rows=[];cols=[]
for k,w in enumerate(w0):
    for i,a in enumerate(w):
        if a<1: rows.append(i1[w[:i]+(a+1,)+w[i+1:]]);cols.append(k)
r=sp.csr_matrix((np.ones(len(rows),dtype=np.int64),(rows,cols)),shape=(len(w1),D))
cas=2*(r.T@r)
assert np.array_equal(cas@V,V*(labels*(labels+1)))
if args.reflection:
    rev=np.array([w0.index(w[::-1]) for w in w0]);assert np.array_equal(V[rev,:],V*parity)
    assert np.array_equal(B[np.ix_(rev,rev)],B)
print('exact CG basis',[(j,t.shape[1]) for j,t in T.items()],'max integer',np.abs(V).max(),'norm range',min(norm),max(norm),'elapsed',time.perf_counter()-start,flush=True)
# Generic exact integer product. Signed base 2^15 digits; every partial sum
# of each binary64 product is an exactly representable integer.
def digits(A,base=2**15):
    A=np.asarray(A,dtype=object); m=max(abs(int(x)) for x in A.flat)
    n=max(1,(m.bit_length()+14)//15)
    sg=np.sign(A)
    a=np.abs(A)
    return [(sg*((a//base**k)%base)).astype(np.float64) for k in range(n)]
def mm(A,C):
    assert A.shape[1]==C.shape[0] and A.shape[1]*(2**15-1)**2<2**53
    aa=digits(A);cc=digits(C);p=np.zeros((A.shape[0],C.shape[1]),dtype=object)
    for i,a in enumerate(aa):
        for j,c in enumerate(cc):
            p+=(a@c).astype(np.int64).astype(object)*2**(15*(i+j))
    return p
def sparse_product(A,C):
    # CSR int64 times arbitrary integer object; exact accumulation.
    out=np.zeros((A.shape[0],C.shape[1]),dtype=object)
    A=A.tocsr()
    for i in range(A.shape[0]):
        for k in range(A.indptr[i],A.indptr[i+1]):
            out[i,:]+=int(A.data[k])*C[A.indices[k],:]
    return out
# Verify [B,Casimir]=0 in original coordinates. Do so by splitting B
# into signed integer digits and applying the sparse integer Casimir to each.
# At the same time compute all block compressions using exact binary64
# products, with separate uniform integer bounds for each product.
BD=digits(B)
assert np.array_equal(B,sum(a.astype(np.int64).astype(object)*2**(15*i) for i,a in enumerate(BD)))
casmax=int(np.abs(cas).sum(axis=1).max())
assert casmax*(2**15-1)<2**62
comm=np.zeros_like(B)
raws={key:np.zeros((t.shape[1],t.shape[1]),dtype=object) for key,t in T.items()}
VF=V.astype(float)
colmax=int(np.abs(V).sum(axis=0).max())
offs=np.cumsum([0]+[t.shape[1] for t in T.values()])
assert D*int(np.max(np.abs(V)))*(2**15-1)<2**53
for i,a in enumerate(BD):
    cp=cas@a.astype(np.int64)
    comm+=(cp-cp.T).astype(object)*2**(15*i)
    w=a@VF
    for (key,t),lo,hi in zip(T.items(),offs[:-1],offs[1:]):
        sub=w[:,lo:hi]; bound=int(np.abs(t).sum(axis=0).max())*int(np.max(np.abs(sub)))
        if bound<2**53:
            part=(VF[:,lo:hi].T@sub).astype(np.int64).astype(object)
        else:
            part=mm(t.T,sub.astype(np.int64))
        raws[key]+=part*2**(15*i)
assert not comm.any()
print('exact commutator and block compressions PASS',time.perf_counter()-start,flush=True)
if args.multiplet_standalone:
    assert args.reflection
    exec(compile((root/'certificates/2026-12-31-multiplet/setup_multiplet.py').read_text(),'setup_multiplet.py','exec'))
    sys.exit(0)
if args.family_audit or args.high_hull or args.hull_repair or args.boundary_audit or args.curvature_audit or args.spin_filter_audit or args.targeted_audit:
    assert args.reflection
    exec(compile((Path(__file__).resolve().parent/'family_audit.py').read_text(),'family_audit.py','exec'))
    sys.exit(0)
prefix='spin_reflection' if args.reflection else 'spin'
factorfile=Path(__file__).resolve().parent/(prefix+'_factors.npz')
out={}
old={} if args.generate else dict(np.load(factorfile,allow_pickle=False))
records=[]
for key,t in T.items():
    j,par=key; name=f'J{j}R{par}' if args.reflection else f'J{j}'
    begin=time.perf_counter()
    d=t.shape[1]; raw=raws[key]
    assert np.array_equal(raw,raw.T)
    n=np.sum(t*t,axis=0,dtype=np.int64)
    # Each s_i is a power of two near sqrt(n_i); exact congruence.
    shifts=np.array([(int(x).bit_length()-1)//2 for x in n],dtype=np.int64)
    scale=np.array([2**int(k) for k in shifts],dtype=np.int64)
    kmax=int(max(shifts)); qscale=np.array([2**(kmax-int(k)) for k in shifts],dtype=object)
    M=raw*qscale[:,None]*qscale[None,:]
    md=den*2**(2*kmax)
    # Use target common shift; leftover >= tau - residual in scaled basis.
    ts=F(1,10**11); sd=2**47
    if args.generate:
        m=np.asarray(M,dtype=float)/float(md)
        l=np.linalg.cholesky(m-float(ts)*np.eye(d))
        f=np.rint(l*sd).astype(np.int64)
        out[name]=f
    else: f=old[name]
    assert f.shape==(d,d) and f.dtype==np.int64 and np.max(np.abs(f))<2**50
    gram=mm(f,f.T)
    common=math.lcm(md,ts.denominator)
    R=(M*(common//md)-np.eye(d,dtype=object)*int(ts*common))*sd**2-gram*common
    err=F(max(int(x) for x in np.abs(R).sum(axis=1)),common*sd**2)
    assert err<ts
    metric=max(F(int(a),int(b)**2) for a,b in zip(n,scale))
    margin=(ts-err)/metric
    rec=dict(J=j,reflection=par,dimension=d,error=str(err),error_decimal=float(err),margin=str(margin),margin_decimal=float(margin),max_metric=str(metric))
    records.append(rec);print('PASS',rec,'elapsed',time.perf_counter()-begin,flush=True)
if args.generate: np.savez_compressed(factorfile,**out)
else: assert set(old)=={f'J{j}R{p}' if args.reflection else f'J{j}' for j,p in T}
result=dict(delta=str(delta),coefficient_count=sum(x!=0 for x in coeff[1:])+(1+coeff[0]!=0),blocks=records,
            dimension=D,factor_entries=sum(t.shape[1]**2 for t in T.values()),full_factor_entries=D**2,
            strict_margin=str(min(F(x['margin']) for x in records)),factor_file_bytes=factorfile.stat().st_size)
print(json.dumps(result,indent=2),flush=True)
if args.generate: (factorfile.parent/(prefix+'_result.json')).write_text(json.dumps(result,indent=2)+'\n')
else: assert result==json.loads((factorfile.parent/(prefix+'_result.json')).read_text())
print('PASS exact spin-block certificate; total seconds',time.perf_counter()-start)
