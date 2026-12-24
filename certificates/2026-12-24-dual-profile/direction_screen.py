import numpy as np,json
from scipy import sparse
from itertools import product
from fractions import Fraction as F
from pathlib import Path
p=Path(__file__).resolve().parent
with np.load(p/'dual_profile_data.npz') as ar:X,G=[ar[a].astype(object) for a in ['X','G']]
rows=list(product((1,0,-1),repeat=8)); m0=[w for w in rows if sum(w)==0];m1=[w for w in rows if sum(w)==1]; inds={w:i for i,w in enumerate(m1)}
ix=np.where(np.array([sum(w) for w in rows])==0)[0]
I=[];J=[]
for j,w in enumerate(m0):
 for k,a in enumerate(w):
  if a<1:I.append(inds[w[:k]+(a+1,)+w[k+1:]]);J.append(j)
Sp=sparse.csr_matrix((np.ones(len(I),dtype=np.int64),(I,J)),shape=(len(m1),len(m0)));C=2*(Sp.T@Sp)
rev=np.array([m0.index(w[::-1]) for w in m0]);S=99999989206224
def mv(A,v):
 return np.array([sum(int(A.data[t])*v[A.indices[t]] for t in range(A.indptr[i],A.indptr[i+1])) for i in range(A.shape[0])],dtype=object)
Gram=G.T@G;det=Gram[0,0]*Gram[1,1]-Gram[0,1]*Gram[1,0];adj=np.array([[Gram[1,1],-Gram[0,1]],[-Gram[1,0],Gram[0,0]]],dtype=object)
certificate=json.loads((p/'block_certificate.json').read_text())['certificate'];us=[]
for cert in certificate:
 j=cert['spin'];r=cert['reflection'];v=np.array(list(map(int,cert['v'])),dtype=object)
 w=X@(X.T@v);w=w+r*w[rev];den=2
 for l in range(9):
  if l==j:continue
  w=mv(C,w)-l*(l+1)*w;den*=j*(j+1)-l*(l+1)
 w=det*w-G@adj@(G.T@w);den*=det
 assert any(w) and not any(mv(C,w)-j*(j+1)*w) and not any(w-r*w[rev]) and not any(G.T@w)
 num=sum(a*a for a in w);dv=sum(a*b for a,b in zip(w,v))
 beta=F(num,dv*den*S)
 assert beta>F(cert['weight_lower'])
 print('direction weight',j,r, float(beta));us.append((w,beta))
# Build 6 h on M=0.
eye=lambda n:sparse.eye(3**n,dtype=np.int64,format='csr')
sz=np.diag([1,0,-1]);e=np.diag([1,1],1)
a=np.kron(sz,sz)+np.kron(e,e.T)+np.kron(e.T,e)
bond=a@a+3*a+2*np.eye(9,dtype=np.int64)
hs=[sparse.kron(sparse.kron(eye(j),sparse.csr_matrix(bond)),eye(6-j),format='csr')[ix][:,ix] for j in range(7)]
def word_m(w):
 a=hs[w[0]]
 for j in w[1:]:a=a@hs[j]
 return (a+a.T).tocsr()
def cob(w):
 mir=[5-j for j in w];shift=lambda x:[a+1 for a in x]
 return (word_m(shift(w))-word_m(shift(mir))-word_m(w)+word_m(mir)).tocsr()
def sig(w):
 M=cob(w);out=[]
 for v,b in us:
  a=mv(M,v);out.append(F(sum(x*y for x,y in zip(a,v)),2*6**len(w)*sum(x*x for x in v)))
 return out
words=json.loads((p.parent/'2026-12-08-03500357/certificate.json').read_text())['basis_words']
assert len(words)==34
records=[]
for w in words:
 v=sig(w);records.append(dict(w=w,v=list(map(str,v))))
 print(w,[float(x) for x in v], 'ALL' if min(v)>0 or max(v)<0 else '')
(p/'direction_signatures.json').write_text(json.dumps(records,indent=2))
# exact two-word combination that improves all three selected directions
z=sig([0]);q=sig([1]);lead=[a-3*b for a,b in zip(z,q)]
assert all(a>0 for a in lead)
assert all(F(rec['v'][0])*F(rec['v'][2])<0 for rec in records)
weighted=sum(b*a for (_,b),a in zip(us,lead));beta_sum=sum(b for _,b in us)
assert weighted>0 and 0<beta_sum<1
print('combined D0-3D1', list(map(float,lead)), 'selected weighted gain',float(weighted),'remainder mean ≤',float(-weighted/(1-beta_sum)))
out=dict(single_words_opposed_0_2=len(records),combination='D([0])-3 D([1])',exact_improvements=list(map(str,lead)),exact_weights=[str(b) for _,b in us],weighted_gain=str(weighted),remaining_mean=str(-weighted/(1-beta_sum)),test_vectors=[[str(x) for x in w] for w,b in us])
(p/'screen_certificate.json').write_text(json.dumps(out,indent=2))
