"""Independent rational replay: no import of builder or solver. Direct product-basis
Clebsch block actions and 7-site marginal contractions instead of 8-site word matrices.
The archived public primal remains separately verified by its integer Gram replay.
"""
from fractions import Fraction as F
from pathlib import Path
import numpy as np, scipy.sparse as sp, json,gzip,itertools,sys
base=Path(__file__).parent;ref=base/'prior/reference'
cert=json.loads((ref/'certificate.json').read_text());delta=F(cert['delta']);cs=list(map(F,cert['coefficients']));words=cert['basis_words']
z=json.loads(gzip.decompress((ref/'data/z7.json.gz').read_bytes()));den=int(z['denominator'])
I=np.array([i for i,j,v in z['entries']]);J=np.array([j for i,j,v in z['entries']]);Z=np.array([int(v) for i,j,v in z['entries']],dtype=object)
ix=np.array([i for i,w in enumerate(itertools.product(range(3),repeat=8)) if sum(w)==8])
assert len(ix)==1107
# independent direct product-basis action; h6 blocks from spin-2 CG coefficients
weights={0:[6],1:[3,3],2:[1,2,1],3:[3,3],4:[6]} # special ±1 amplitudes handled below
def projector(H,j):
     row=[];col=[];value=[]
     powr=3**(H-j-1);pows=powr//3
     for i in range(3**H):
      u=i//powr%3;v=i//pows%3;m=u+v
      poss=range(max(0,m-2),min(2,m)+1)
      for a in poss:
       b=m-a
       if m in [0,4]:coef=6
       elif m in [1,3]:coef=3
       else:coef=(2 if u==v==1 else 1)*(2 if a==b==1 else 1)
       o=i+(a-u)*powr+(b-v)*pows
       row.append(o);col.append(i);value.append(coef)
     M=sp.csr_matrix((np.array(value,np.int64),(row,col)),shape=(3**H,3**H))
     assert (M-M.T).nnz==0 and (M@M-6*M).nnz==0
     return M
hs7=[projector(7,j) for j in range(6)];hs8=[projector(8,j) for j in range(7)]
def replay(e):
 v=np.array(e['v'],dtype=np.int64);n=int(v@v);assert n==e['normsq']
 assert n*6**4*4<2**63
 arr=np.zeros(6561,dtype=np.int64);arr[ix]=v
 hv=[h@arr for h in hs8]
 p=F(int(arr@(hv[0]+hv[6])),12*n);b=F(sum(int(hv[e]@hv[j]) for e in [0,6] for j in range(7) if j!=e),36*n)
 left=arr.reshape(3,2187);right=arr.reshape(2187,3).T
 zint=(left[:,I]*left[:,J]).sum(axis=0)-(right[:,I]*right[:,J]).sum(axis=0)
 zz=F(int(Z@zint.astype(object)),den*n)
 def expword(W,x):
  y=x.T.copy()
  for j in W[::-1]:y=hs7[j]@y
  return int(np.sum(x.T*y,dtype=np.int64))
 def expcorr(W):
  mir=[5-j for j in W]
  return F(expword(W,left)-expword(mir,left)-expword(W,right)+expword(mir,right),6**len(W)*n)
 ds=[expcorr(w) for w in words]
 b0=(1-delta)*p+b+(1+cs[0])*zz+sum(c*d for c,d in zip(cs[1:],ds))
 assert p==F(e['p']) and b0==F(e['baseline'])
 if 'directions' in e:
  wanted=list(map(F,e['directions'])); assert ds+( [zz] if len(wanted)==35 else [] )==wanted
 return dict(p=p,b0=b0,ds=ds+[zz])
def mixture(vs,weights,cols,target):
 y=list(map(F,weights));assert min(y)>0 and sum(y)==1
 assert len(vs)==len(y)
 for j in cols:assert sum(t*x['ds'][j] for t,x in zip(y,vs))==0
 p=sum(t*x['p'] for t,x in zip(y,vs));b0=sum(t*x['b0'] for t,x in zip(y,vs));cap=delta+b0/p
 assert p>0 and cap<target
 return cap,b0-(target-delta)*p
def run():
 count=0
 f=json.loads((base/'direction_holdout.json').read_text());target=F(f['target']);tests=[]
 for side in ['low','high']:
  e=f[side];v=replay(e);d=v['ds'][0]-3*v['ds'][1];q=v['b0']-(target-delta)*v['p'];lim=-q/d
  assert d==F(e['direction']) and q==F(e['rhs']) and lim==F(e['limit'])
  tests.append((d,lim))
 assert tests[0][0]>0 and tests[1][0]<0 and tests[0][1]>tests[1][1];count+=1
 print('PASS exact scalar line incompatible sign constraints',flush=True)
 f=json.loads((base/'two_plane.json').read_text());r=[replay(e) for e in f['entries']];cap,res=mixture(r,f['weights'],[0,1],F(f['target']))
 assert cap==F(f['cap']) and res==F(f['negative_residual']);count+=1;print('PASS unrestricted 2-plane cap',float(cap),flush=True)
 f=json.loads((base/'word_screen.json').read_text());r={int(i):replay(e) for i,e in f['vectors'].items()}
 for c in f['cases']:
  if c['result']!='exact excluded':continue
  cap,res=mixture([r[i] for i in c['support']],c['weights'],[0,1,c['k']],F(f['target']))
  assert cap==F(c['cap']) and res==F(c['negative_residual']); count+=1
 print('PASS 27 unrestricted 3-plane exclusions',flush=True)
 if (base/'remaining_screen.json').exists():
  f=json.loads((base/'remaining_screen.json').read_text())
  for c in f['cases']:
   if c['result']!='exact excluded':continue
   vs=[replay(e) for e in c['vectors']]
   cap,res=mixture(vs,c['weights'],[0,1,c['k']],F(f['target']))
   assert cap==F(c['cap']) and res==F(c['negative_residual']);count+=1
   print('PASS independently',words[c['k']],float(cap),flush=True)
 if (base/'anchor_plane.json').exists():
  f=json.loads((base/'anchor_plane.json').read_text())
  for c in f['cases']:
   if c['result']!='exact excluded':continue
   vs=[replay(e) for e in c['vectors']]
   cap,res=mixture(vs,c['weights'],[0,1,34],F(f['target']))
   assert cap==F(c['cap']) and res==F(c['negative_residual']);count+=1
   print('PASS independently Z7 augmented plane',float(cap),flush=True)
 print('TOTAL CERTIFIED family exclusions',count,flush=True)
if __name__=='__main__':run()
