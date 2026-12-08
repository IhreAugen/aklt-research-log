import json,hashlib,gzip
from itertools import product
from collections import defaultdict
from pathlib import Path
R=Path(__file__).resolve().parent
raw=gzip.decompress((R.parent/'data/z7.json.gz').read_bytes())
d=json.loads(raw)
ws=list(product((1,0,-1),repeat=7)); idx={w:i for i,w in enumerate(ws)}; m=list(map(sum,ws))
entries=[(i,j,int(a)) for i,j,a in d['entries']]
D={(i,j):a for i,j,a in entries}
assert d['dimension']==2187 and len(D)==len(entries)
assert all(a and m[i]==m[j] and D.get((j,i))==a for i,j,a in entries)
rise=[];fall=[]
for w in ws:
 rise.append([idx[w[:k]+(w[k]+1,)+w[k+1:]] for k in range(7) if w[k]<1])
 fall.append([idx[w[:k]+(w[k]-1,)+w[k+1:]] for k in range(7) if w[k]>-1])
comm=defaultdict(int)
for i,j,a in entries:
 for ii in rise[i]: comm[(ii,j)]+=a
 for jj in fall[j]: comm[(i,jj)]-=a
assert not any(comm.values())
del comm,D
# Standard spin-1 tensor with sqrt(2) factored from each nonzero-m channel.
plus=((0,1),(0,0));zero=((-1,0),(0,1));minus=((0,0),(-1,0))
tensors={1:plus,0:zero,-1:minus}
def mm(a,b): return tuple(tuple(sum(a[i][k]*b[k][j] for k in range(2)) for j in range(2)) for i in range(2))
G=[]
for w in ws:
 A=((1,0),(0,1))
 for s in w: A=mm(A,tensors[s])
 # number n of nonzero spins: sqrt(2)^n = sqrt(2)^(m parity) * 2^floor(n/2).
 # All amplitudes per boundary entry have fixed m (thus common removed scale).
 f=2**(sum(s!=0 for s in w)//2)
 G.append(tuple(A[i][j]*f for i in range(2) for j in range(2)))
ZG=[[0]*4 for _ in ws]
for i,j,a in entries:
 for k,v in enumerate(G[j]): ZG[i][k]+=a*v
assert all(not any(row) for row in ZG)
# Each spin-2 component yields one sparse constraint per outside word.
# Row pivoting over F_101 then gives a rigorous rank lower bound over Q.
P=101
clebsch={
 2:[(1,1,1)],1:[(1,0,1),(0,1,1)],0:[(1,-1,1),(0,0,2),(-1,1,1)],
 -1:[(0,-1,1),(-1,0,1)],-2:[(-1,-1,1)]}
piv={}
for i in range(6):
 for outer in product((1,0,-1),repeat=5):
  for terms in clebsch.values():
   r={idx[outer[:i]+(a,b)+outer[i:]]:c for a,b,c in terms}
   for k in range(4): assert sum(c*G[j][k] for j,c in r.items())==0
   while r:
    j=min(r); a=r[j]
    if j not in piv:
     inv=pow(a,-1,P);piv[j]={l:c*inv%P for l,c in r.items()};break
    for l,c in piv[j].items():
     u=(r.get(l,0)-a*c)%P
     if u:r[l]=u
     elif l in r:del r[l]
assert len(piv)==2183,len(piv)
# Exact column rank of G via separately evaluating a 4x4 minor.
from fractions import Fraction as F
rows=[[F(x) for x in row] for row in G]
k=0
for j in range(4):
 i=next(i for i in range(k,len(rows)) if rows[i][j])
 rows[k],rows[i]=rows[i],rows[k]
 pivot=rows[k][j]
 for i in range(k+1,len(rows)):
  c=rows[i][j]/pivot
  rows[i]=[a-c*b for a,b in zip(rows[i],rows[k])]
 k+=1
assert k==4
print(json.dumps(dict(status='PASS',sha256=hashlib.sha256(raw).hexdigest(),count=len(entries),
                      commutes_Sz_Splus_and_Sminus=True,seven_site_ground_rank=4,
                      local_spin2_constraint_rank_mod_101=len(piv),Z7_times_ground_zero=True),indent=2))
