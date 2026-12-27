"""Exact a posteriori Schur residual enclosure on the frozen four-mode split.
The gamma=9/10^7 lower bound on the high complement is independently certified
by the previously archived high_audit exact dyadic Gram replay.
"""
import sys,json,math,gzip,hashlib
from pathlib import Path
from fractions import Fraction as F
from itertools import product
import numpy as np
import scipy.sparse as sp
import sympy as sy
base=Path(__file__).resolve().parent;src=base.parent/'2026-12-26-sparse31'/'root_verify'
ref=src/'replay/prior/reference'; cert=json.loads((ref/'certificate.json').read_text())
delta=F(cert['delta']); words=cert['basis_words'];assert delta==F('3500357/10000000')
lowdoc=json.loads((src/'exact_low_holdout.json').read_text())
vraw=lowdoc['cases'][0]['low_vectors'];assert lowdoc['cases'][1]['low_vectors']==vraw
V=np.array([x['v'] for x in vraw],dtype=object).T
ws=list(product((1,0,-1),repeat=8));ix=[i for i,w in enumerate(ws) if sum(w)==0];N=len(ix);idx={j:i for i,j in enumerate(ix)}
eye=lambda n:sp.eye(3**n,dtype=np.int64,format='csr')
sz=np.diag([1,0,-1]);e=np.diag([1,1],1);S=np.kron(sz,sz)+np.kron(e,e.T)+np.kron(e.T,e)
bond=S@S+3*S+2*np.eye(9,dtype=np.int64);assert np.array_equal(bond@bond,6*bond)
hs=[sp.kron(sp.kron(eye(j),sp.csr_matrix(bond)),eye(6-j),format='csr')[ix][:,ix] for j in range(7)]
def sym(w):
    m=hs[w[0]]
    for j in w[1:]:m=m@hs[j]
    return m+m.T
def cob(w):
    mir=[5-i for i in w];return sym([j+1 for j in w])-sym([j+1 for j in mir])-sym(w)+sym(mir)
Pnum=hs[0]+hs[6];Bnum=sum(sym((j,e)) for e in (0,6) for j in range(7) if j!=e)
Ms=[cob(w) for w in words]
# independently reconstruct the exact ground-kernel and Z7 contraction.
pauli={1:np.array([[0,2],[0,0]],dtype=object),0:np.diag([-1,1]).astype(object),-1:np.array([[0,0],[-1,0]],dtype=object)}
G=[]
for i in ix:
    m=np.eye(2,dtype=object)
    for s in ws[i]: m=m@pauli[s]
    G.append(m.diagonal().tolist())
G=np.array(G,dtype=object);assert np.array_equal(G.T@G,[[3281,1],[1,3281]])
assert all(not (h@G.astype(np.int64)).any() for h in hs)
W=np.column_stack((G,V))
def projector_out(W,X,den=1):
    gram=sy.Matrix((W.T@W).tolist());g=int(gram.det());assert g>0
    adj=np.array(gram.adjugate().tolist(),dtype=object)
    adj=np.vectorize(int,otypes=[object])(adj)
    assert np.array_equal((W.T@W)@adj,g*np.eye(W.shape[1],dtype=object))
    A=g*X-W@(adj@(W.T@X));d=g*den
    assert not (W.T@A).any()
    gcd=math.gcd(d,math.gcd(*[abs(int(a)) for a in A.flat]))
    return A//gcd,d//gcd
L,ld=projector_out(G,V,10**7);assert np.linalg.matrix_rank(np.asarray(L,dtype=float))==4
zf=gzip.decompress((ref/'data/z7.json.gz').read_bytes());assert hashlib.sha256(zf).hexdigest()==cert['Z7_sha256']
z=json.loads(zf);zd=int(z['denominator']);Z={(i,j):int(v) for i,j,v in z['entries']}
Zmat=np.zeros((N,N),dtype=object)
for i,ii in enumerate(ix):
    for j,jj in enumerate(ix):
        if ii//2187==jj//2187: Zmat[i,j]+=Z.get((ii%2187,jj%2187),0)
        if ii%3==jj%3: Zmat[i,j]-=Z.get((ii//3,jj//3),0)
assert np.array_equal(Zmat,Zmat.T) and not (Zmat@G).any()
def build(c):
    pieces=[((1-delta)/12,Pnum),(F(1,72),Bnum)]+[(v/F(2*6**len(w)),m) for v,w,m in zip(c,words,Ms)]
    zcoef=c[34]/zd;den=math.lcm(zcoef.denominator,*[v.denominator for v,m in pieces])
    mat=np.zeros((N,N),dtype=object)
    for v,m in pieces:
        mult=int(v*den);m=m.tocoo()
        for i,j,x in zip(m.row,m.col,m.data):mat[i,j]+=mult*int(x)
    mat+=Zmat*int(zcoef*den)
    assert np.array_equal(mat,mat.T) and not (mat@G).any()
    return mat,den
def ratmat(M,d):return [[F(int(x),d) for x in row] for row in M]
def jmat(M):return [[str(x) for x in r] for r in M]
def minors(M):
    X=sy.Matrix([[sy.Rational(x.numerator,x.denominator) for x in row] for row in M])
    return [F(str(X[:k,:k].det())) for k in range(1,len(M)+1)]
def add(A,ad,B,bd):
    den=math.lcm(ad,bd);return A*(den//ad)+B*(den//bd),den
def generate(M,md):
    from scipy.linalg import null_space,solve
    Mf=np.asarray(M,dtype=float)/float(md)
    # Orthogonal remaining space, with the original exact vectors rescaled for condition.
    Wf=np.asarray(W,dtype=float); Wf/=np.linalg.norm(Wf,axis=0)
    H=null_space(Wf.T)
    Lf=np.asarray(L,dtype=float)/ld
    high=H.T@Mf@H
    y=-H@solve(high,H.T@Mf@Lf,assume_a='pos')
    return np.rint(y*10**12).astype(np.int64)
def run(name,c,yr):
    M,md=build(c)
    if yr is None:yr=generate(M,md)
    Y,yd=projector_out(W,np.array(yr,dtype=object),10**12)
    # Columns T = L + approximate high correction remain linearly independent and physical.
    T,td=add(L,ld,Y,yd)
    assert not (G.T@T).any()
    MT=M@T
    U=ratmat(T.T@MT,md*td**2)
    R,rd=projector_out(W,MT,md*td)
    R2=ratmat(R.T@R,rd**2)
    gamma=F(9,10**7)
    lower=[[U[i][j]-R2[i][j]/gamma for j in range(4)] for i in range(4)]
    lo_minors=minors(lower);upper_minors=minors(U)
    if min(lo_minors)>0: outcome='positive exact lower enclosure';witness=None
    else:
        from scipy.linalg import eigh
        _,vs=eigh(np.array(U,dtype=float))
        t=np.rint(vs[:,0]*10**7).astype(np.int64)
        val=sum(F(int(t[i])*int(t[j]))*U[i][j] for i in range(4) for j in range(4))/int(t@t)
        outcome='negative exact upper enclosure' if val<0 else 'unresolved enclosure'
        witness=dict(t=t.tolist(),normalized_coordinate_quadratic=str(val),decimal=float(val))
    Uf=np.array(U,dtype=float);Lf=np.array(lower,dtype=float)
    rec=dict(name=name,coefficients_absolute=[str(x) for x in c],raw_y=np.array(yr,dtype=np.int64).tolist(),scale_y=10**12,scale_v=10**7,gamma=str(gamma),
             U=jmat(U),R2=jmat(R2),lower=jmat(lower),lower_leading_minors=list(map(str,lo_minors)),upper_leading_minors=list(map(str,upper_minors)),
             outcome=outcome,witness=witness,numerical_upper_min=float(np.linalg.eigvalsh(Uf)[0]),numerical_lower_min=float(np.linalg.eigvalsh(Lf)[0]),
             residual_error_max_row=float(max(sum(abs(x)/gamma for x in row) for row in R2)))
    print(name,rec['outcome'],'lower',rec['numerical_lower_min'],'upper',rec['numerical_upper_min'],'error row',rec['residual_error_max_row'],flush=True)
    return rec
cs=[('fail5',lowdoc['cases'][0]['coefficients_absolute']),('fail6',lowdoc['cases'][1]['coefficients_absolute'])]
p=json.loads((src/'omit13_16_17_28/certificate.json').read_text())
cs.append(('pass31',p['coefficients'][1:]+[str(1+F(p['coefficients'][0]))]))
path=base/'schur_residual.json'
old=json.loads(path.read_text()) if '--replay' in sys.argv else None
result=[]
for i,(name,c) in enumerate(cs):
    cc=list(map(F,c))
    # Bind this to the *same* high certificate coefficients/low vectors.
    h=json.loads((src.parent/'high_audit'/name/'certificate.json').read_text())
    assert h['basis_words']==words and F(h['delta'])==delta
    assert [F(x) for x in h['coefficients'][1:]]+[1+F(h['coefficients'][0])]==cc
    assert h['low_vectors']==[x['v'] for x in vraw]
    r=run(name,cc,None if old is None else old[i]['raw_y'])
    if old is not None:
        for k in ['U','R2','lower','lower_leading_minors','upper_leading_minors','outcome']:
            assert old[i][k]==r[k],(name,k)
    result.append(r)
assert all(r['outcome']=='negative exact upper enclosure' for r in result[:2]);assert result[2]['outcome']=='positive exact lower enclosure'
if old is None:path.write_text(json.dumps(result,indent=2)+'\n')
print('PASS: exact residual enclosure on all three frozen matrices',flush=True)
