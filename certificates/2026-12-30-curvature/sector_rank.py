"""Which old directions can leave entire high-total-spin block unchanged?

A nonzero modular minor of a rational-coordinate restriction matrix proves
the stated lower rank over R. For incomplete modular ranks only lower bound
is reported. Integer columns differ from original directions by nonzero
scalar denominators; omission of these denominators cannot affect rank.
"""
sector_rank_report=[]
for prime in (100003,100019):
    assert all(prime%d for d in range(2,math.isqrt(prime)+1))
    def elim(A):
        A=(np.asarray(A,dtype=object)%prime).astype(np.int64)
        r=0;original=np.arange(len(A));minor=[]
        for j in range(A.shape[1]):
            kk=np.flatnonzero(A[r:,j])
            if not len(kk):continue
            k=r+int(kk[0]);A[[r,k]]=A[[k,r]];original[[r,k]]=original[[k,r]]
            pivot=int(A[r,j]);minor.append([int(original[r]),j,pivot])
            A[r]=A[r]*pow(pivot,-1,prime)%prime
            A[r+1:]=(A[r+1:]-A[r+1:,j,None]*A[r])%prime
            r+=1
            if r==len(A):break
        return r,minor
    oldcols=[cache[-2]]+cache[2:-2]
    assert len(oldcols)==35
    blocks={}
    for key in T:
        n=T[key].shape[1];tri=np.triu_indices(n)
        mat=np.stack([np.asarray(c[key],dtype=object)[tri] for c in oldcols],axis=1)
        blocks[key]=mat
    variants=[('J>=3',[k for k in T if k[0]>=3]),('J>=4',[k for k in T if k[0]>=4]),('J>=5',[k for k in T if k[0]>=5]),('J<=2',[k for k in T if k[0]<=2])]
    for j in range(9):
        variants.append((f'J={j}',[k for k in T if k[0]==j]))
    for name,keys in variants:
        merged=np.vstack([blocks[k] for k in keys])
        r,minor=elim(merged)
        rowlabels=[]
        for k in keys:
            n=T[k].shape[1]
            rowlabels.extend((list(k),int(i),int(j)) for i,j in zip(*np.triu_indices(n)))
        witness=[[rowlabels[i][0],rowlabels[i][1],rowlabels[i][2],col,val] for i,col,val in minor]
        sector_rank_report.append(dict(prime=prime,restriction=name,rank_lower=r,witness=witness))
        print('old correction restriction',prime,name,r,flush=True)
f=outdir/'sector_rank_result.json'
res=dict(columns=['Z7']+basis,records=sector_rank_report)
assert json.loads(f.read_text())==res
print('PASS old-dictionary exact sector-restriction rank audit',flush=True)
