"""Independent physical reconstruction of the stored cubic and two-bond quartic witness moments."""
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import gzip,hashlib,json,sys

root=Path(__file__).resolve().parent
path=Path(sys.argv[1]) if len(sys.argv)>1 else root.parent/'history/two-bond-quartic.json'
raw=path.read_bytes()
cert=json.loads(raw)
base=F(cert['base_delta'])
assert base==F(175001,500000)
zraw=gzip.decompress((root.parent/'data/z7.json.gz').read_bytes())
assert hashlib.sha256(zraw).hexdigest()==cert['Z7_sha256']
z7=json.loads(zraw)
ent={(i,j):int(v) for i,j,v in z7['entries']}
assert len(ent)==len(z7['entries'])
assert all(ent.get((j,i),0)==v for (i,j),v in ent.items())
den=int(z7['denominator'])
assert den>0

# Construct six times the spin-two projector from S.S, without the main CG code.
ps=list(product((1,0,-1),repeat=2)); pidx={p:i for i,p in enumerate(ps)}
D=[[0]*9 for _ in range(9)]
for b,(u,v) in enumerate(ps):
    D[b][b]=u*v
    for du,dv in ((1,-1),(-1,1)):
        if (u+du,v+dv) in pidx:D[pidx[u+du,v+dv]][b]=1
mul=lambda A,B:[[sum(x*y for x,y in zip(row,col)) for col in zip(*B)] for row in A]
D2=mul(D,D)
H=[[D2[i][j]+3*D[i][j]+2*(i==j) for j in range(9)] for i in range(9)]
assert mul(H,H)==[[6*x for x in row] for row in H] and sum(H[i][i] for i in range(9))==30

W=list(product((1,0,-1),repeat=8))
indices=[i for i,w in enumerate(W) if sum(w)==0]
assert indices==cert['indices']
loc={j:i for i,j in enumerate(indices)}
outs=[[(i,H[i][j]) for i in range(9) if H[i][j]] for j in range(9)]
maps=[]
for a in range(7):
    stride=3**(6-a)
    rows=[]
    for full in indices:
        b=(full//stride)%9
        rows.append([(loc[full+(j-b)*stride],v) for j,v in outs[b]])
    maps.append(rows)
def act(a,v):
    out=[0]*len(v)
    for c,locs in zip(v,maps[a]):
        for i,n in locs:out[i]+=c*n
    return out
def dot(v,w):return sum(x*y for x,y in zip(v,w))
# Precompute exact endpoint contractions on the retained magnetization block;
# unlike the source builder, evaluate sparse terms directly in Python ints.
Zmat={}
for (i,j),z in ent.items():
    for u in range(3):
        for f,g,sgn in [(u*2187+i,u*2187+j,1),(i*3+u,j*3+u,-1)]:
            if f in loc and g in loc:
                ij=(loc[f],loc[g]);Zmat[ij]=Zmat.get(ij,0)+sgn*z
Zterms=[(i,j,a) for (i,j),a in Zmat.items() if a]
def Zmoment(v):
    return F(sum(a*v[i]*v[j] for i,j,a in Zterms),den)
basis=list(map(tuple,cert['basis_words']))
assert len(basis) in (26,28)
ws=[F(w) for w in cert['weights']]
assert len(ws)==len(cert['witnesses'])==len(basis)+2 and all(w>0 for w in ws)
weighted=[F(0) for _ in range(len(basis)+3)]
for i,(w,row) in enumerate(zip(ws,cert['witnesses'])):
    v=list(map(int,row['z']));assert len(v)==len(indices)
    hv=[act(a,v) for a in range(7)]
    def word(t):
        if len(t)==1:return dot(v,hv[t[0]])
        if len(t)==2:return dot(hv[t[0]],hv[t[1]])
        u=hv[t[-1]]
        for word_index in reversed(t[1:-1]):
            u=act(word_index,u)
        return dot(hv[t[0]],u)
    # Real vector and symmetric factors: numerical expectation of word=adjoint.
    def corr(t):
        r=tuple(5-a for a in t); shift=lambda u:tuple(a+1 for a in u)
        return F(word(shift(t))-word(shift(r))-word(t)+word(r),6**len(t))
    p=F(dot(v,hv[0])+dot(v,hv[-1]),12)
    T=F(sum(dot(hv[e],hv[j]) for e in [0,6] for j in range(7) if e!=j),36)
    z=Zmoment(v);q=(1-base)*p+T+z
    got=[q,p,z]+[corr(t) for t in basis]
    assert got==list(map(F,row['moments'])),i
    assert p>0
    weighted=[s+w*a for s,a in zip(weighted,got)]
assert weighted[1:]==[F(1)]+[F(0)]*(len(basis)+1)
upper=base+weighted[0]
assert upper==F(cert['upper']) and F('0.35003')<upper<F('0.350034')
i,j=80,160
zentry=F((ent.get((i%2187,j%2187),0) if i//2187==j//2187 else 0)-(ent.get((i//3,j//3),0) if i%3==j%3 else 0),den)
assert zentry==F('34067738326021/42000000000000000')
# Polynomial entries at (80,160) independently computed on a basis-vector.
def opp(t):
    r=tuple(5-a for a in t);shift=lambda u:tuple(a+1 for a in u)
    v=[0]*len(indices);v[loc[j]]=1
    def word(t):
        w=v
        for a in reversed(t):w=act(a,w)
        return w[loc[i]]
    def tr(t):return word(t)+word(t[::-1])
    return tr(shift(t))-tr(shift(r))-tr(t)+tr(r)
assert all(opp(t)==0 for t in basis)
print(dict(status='PASS',moments=len(ws)*len(weighted),upper=float(upper),
           certificate_SHA256=hashlib.sha256(raw).hexdigest(),nonpoly_Z7=str(zentry)),flush=True)
