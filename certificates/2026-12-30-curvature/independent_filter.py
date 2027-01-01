"""Independent seven-site product-basis reconstruction (no cyclic tensor shift).

Executed in exact_spin.py --reflection --targeted-audit after the first
generator's directions are rebuilt. Compare all 18 candidate seeds, including
four exact zeros. Uses Clebsch-Gordan projectors and pair-transfer S_i.S_j
rather than the prior polynomial bond and partial-raising construction.
"""
st=time.perf_counter()
local7=[w for w in product((1,0,-1),repeat=7) if abs(sum(w))<=1]
loc={w:k for k,w in enumerate(local7)}
assert len(local7)==D
Crows=[];Ccols=[];Cdata=[]
for i,w in enumerate(local7):
    Crows.append(i);Ccols.append(i)
    Cdata.append(14+2*sum(w[a]*w[b] for a in range(7) for b in range(a+1,7)))
    for a in range(7):
        for b in range(7):
            if a!=b and w[a]<1 and w[b]>-1:
                v=list(w);v[a]+=1;v[b]-=1
                Crows.append(loc[tuple(v)]);Ccols.append(i);Cdata.append(2)
C7=sp.csr_matrix((np.array(Cdata,np.int64),(Crows,Ccols)),shape=(D,D))
assert (C7-C7.T).nnz==0
# Embedding by direct product-state indexing, rather than cyclic permutation.
lefts=np.array([loc[w[:7]] for w in w0]);rights=np.array([loc[w[1:]] for w in w0])
outerR=np.array([w[-1] for w in w0]);outerL=np.array([w[0] for w in w0])
def embed7(M,side):
    indices=lefts if side=='left' else rights
    outer=outerR if side=='left' else outerL
    # All three partial magnetization blocks are present, and the
    # surrounding coordinate is uniquely determined by partial magnetization.
    p=M[indices,:][:,indices].tocsr()
    pp=p.tocoo()
    assert np.array_equal(outer[pp.row],outer[pp.col])
    return p
assert (embed7(C7,'left')-C).nnz==0
# 6P_2 from explicit Clebsch coefficients in each total-z block.
pairs=list(product((1,0,-1),repeat=2))
vecs={2:{(1,1):1},1:{(1,0):1,(0,1):1},0:{(1,-1):1,(0,0):2,(-1,1):1},-1:{(0,-1):1,(-1,0):1},-2:{(-1,-1):1}}
h7=[]
for j in range(6):
    rows=[];cols=[];data=[]
    for i,w in enumerate(local7):
        v=w[j:j+2];ms=sum(v);coeffs=vecs[ms]
        factor=6 if abs(ms)==2 else (3 if abs(ms)==1 else 1)
        for p2,c2 in coeffs.items():
            w2=w[:j]+p2+w[j+2:]
            rows.append(loc[w2]);cols.append(i);data.append(factor*coeffs[v]*c2)
    h=sp.csr_matrix((np.array(data,np.int64),(rows,cols)),shape=(D,D))
    assert (product_safe(h,h)-6*h).nnz==0
    assert (embed7(h,'left')-hs[j]).nnz==0
    h7.append(h)
# Independent 7-site MPS labels: scalar trace and diagonal traceless vector.
# Full ground rank 4 and exact nullspace are previously checked by verify_z7.py.
Am={1:np.array([[0,2],[0,0]],dtype=np.int64),0:np.diag([-1,1]),-1:np.array([[0,0],[-1,0]],dtype=np.int64)}
g7=[]
for w in local7:
    a=np.eye(2,dtype=np.int64)
    for m in w:a=a@Am[m]
    g7.append([int(np.trace(a)),int(a[0,0]-a[1,1])])
g7=np.array(g7,np.int64)
rev7local=np.array([loc[w[::-1]] for w in local7])
assert np.all(np.sum(g7*g7,axis=0)>0)
assert np.array_equal(C7@g7,g7*np.array([0,2]))
assert np.array_equal(g7[rev7local],g7*np.array([-1,1]))
assert all(not (h@g7).any() for h in h7)
seeds7=[h7[0]-h7[5],h7[1]-h7[4],h7[2]-h7[3]]
for a,b in ((0,1),(0,2),(1,2),(0,5),(0,3),(1,4)):
    ab=product_safe(h7[a],h7[b]);rv=product_safe(h7[5-a],h7[5-b])
    seeds7.append(ab+ab.T-rv-rv.T)
I7=sp.eye(D,dtype=np.int64,format='csr')
old_map={(j,i):(m,d) for j,i,m,d in lowdirs}
audit=[]
for j in (0,1):
    P7=I7
    for l in range(8):
        if l!=j:P7=primitive_sparse(product_safe(P7,C7-l*(l+1)*I7))
    assert rownorm(C7)*rownorm(P7)<2**61
    assert (C7@P7-j*(j+1)*P7).nnz==0
    for i,W in enumerate(seeds7):
        Y7=primitive_sparse(product_safe(product_safe(P7,W),P7))
        assert (Y7[rev7local,:][:,rev7local]+Y7).nnz==0
        direct=embed7(Y7,'right')-embed7(Y7,'left');direct.eliminate_zeros()
        if direct.nnz:
            expected,d=old_map[j,i]
            assert (direct-expected).nnz==0
            assert d==2**rownorm(direct).bit_length()
        else:assert (j,i) not in old_map
        audit.append([j,i,int(direct.nnz),True])
assert len(audit)==18 and sum(a[2]>0 for a in audit)==14
out=dict(seven_site_dim=D,partial_spin_casimir_matches=True,all_six_bond_projectors_match=True,
         ground_spin_and_reflection=[[0,-1],[1,1]],entries=audit)
f=outdir/'independent_filter_result.json'
assert out==json.loads(f.read_text())
print('PASS independent seven-site pair/Clebsch reconstruction: all 18 seeds, exact tensor embedding',time.perf_counter()-st,flush=True)
