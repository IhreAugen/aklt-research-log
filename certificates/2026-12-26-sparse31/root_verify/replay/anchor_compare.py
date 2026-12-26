import numpy as np, scipy.sparse as sp, json, gzip, math, time
from scipy.linalg import eigh
from scipy.optimize import linprog
from pathlib import Path
from itertools import product
from fractions import Fraction as F
base=Path(__file__).parent;ref=base/'prior/reference'
cert=json.loads((ref/'certificate.json').read_text())
words=cert['basis_words'];cs=np.array([float(F(a)) for a in cert['coefficients']])
ix=np.array([i for i,w in enumerate(product((1,0,-1),repeat=8)) if sum(w)==0])
D=len(ix)
allm0=[w for w in product((1,0,-1),repeat=8) if sum(w)==0];m1=[w for w in product((1,0,-1),repeat=8) if sum(w)==1];im1={w:i for i,w in enumerate(m1)}
rows=[];cols=[]
for j,w in enumerate(allm0):
 for k,a in enumerate(w):
  if a<1:rows.append(im1[w[:k]+(a+1,)+w[k+1:]]);cols.append(j)
S=sp.csr_matrix((np.ones(len(rows),dtype=np.int64),(rows,cols)),shape=(len(m1),D));C=2*S.T@S
rev=np.array([allm0.index(w[::-1]) for w in allm0])
eye=lambda n:sp.eye(3**n,dtype=np.int64,format='csr')
sz=np.diag([1,0,-1]);e=np.diag([1,1],1);z=np.kron(sz,sz)+np.kron(e,e.T)+np.kron(e.T,e);bond=z@z+3*z+2*np.eye(9,dtype=np.int64)
hs=[sp.kron(sp.kron(eye(j),sp.csr_matrix(bond)),eye(6-j),format='csr')[ix][:,ix] for j in range(7)]
def symword(w):
 a=hs[w[0]]
 for j in w[1:]:a=a@hs[j]
 return (a+a.T).tocsr()
def cob(w):
 mir=[5-j for j in w];shift=lambda x:[a+1 for a in x]
 return symword(shift(w))-symword(shift(mir))-symword(w)+symword(mir)

# integer word matrices; A=(1-delta) P + integer B/72
Pnum=hs[0]+hs[6];Bnum=sum(symword((j,e)) for e in [0,6] for j in range(7) if j!=e)
Ms=[cob(w) for w in words];denoms=[2*6**len(w) for w in words]
dd=F('3500357/10000000')
A=Pnum.toarray()*(1-float(dd))/12+Bnum.toarray()/72
Ds=[M.toarray()/s for M,s in zip(Ms,denoms)]
Z7raw=json.loads(gzip.decompress((ref/'data/z7.json.gz').read_bytes()));zd=int(Z7raw['denominator'])
Z7={(i,j):int(v) for i,j,v in Z7raw['entries']}
Z=np.zeros((D,D))
for i,ii in enumerate(ix):
 for j,jj in enumerate(ix):
  if ii//2187==jj//2187:Z[i,j]+=Z7.get((int(ii%2187),int(jj%2187)),0)/zd
  if ii%3==jj%3:Z[i,j]-=Z7.get((int(ii//3),int(jj//3)),0)/zd
G=[]
pauli={1:np.array([[0,2],[0,0]]),0:np.diag([-1,1]),-1:np.array([[0,0],[-1,0]])}
for w in allm0:
 a=np.eye(2,dtype=np.int64)
 for t in w:a=a@pauli[t]
 G.append(a.diagonal())
G=np.array(G);P_G=G@np.linalg.solve(G.T@G,G.T)
assert max(np.linalg.norm(d@G) for d in Ds+[Z,A])<1e-10
# all SU(2) and reflection sectors simultaneously; orthogonal bases
E,U=eigh(C.toarray()+np.eye(D)[rev]*0.25)
blocks=[]
for j in range(9):
 for r in [-1,1]:
  jj=np.flatnonzero(abs(E-j*(j+1)-r*.25)<1e-7)
  if not len(jj):continue
  u=U[:,jj];Ab=u.T@(A+P_G*.01)@u;Db=np.array([u.T@d@u for d in Ds]);Zb=u.T@Z@u
  b=dict(spin=j,refl=r,u=u,A=Ab,D=Db,Z=Zb)
  assert np.max(abs(u.T@u-np.eye(u.shape[1])))<1e-10
  blocks.append(b)
assert sum(b['u'].shape[1] for b in blocks)==D
print('blocks',[(b['spin'],b['refl'],b['u'].shape[1]) for b in blocks],flush=True)
# exact known primal and target .350036. Report lowest block values.
def spec(x,anchor,k,delta=float(dd)):
 found=[]
 for b in blocks:
  Q=b['A']+np.tensordot(x,b['D'],axes=(0,0))+anchor*b['Z']+(float(dd)-delta)*(b['u'].T@Pnum@b['u'])/12
  l,v=eigh(Q,subset_by_index=[0,min(k,len(Q))-1])
  for i,s in enumerate(l):
   vv=b['u']@v[:,i]
   vg=vv-P_G@vv
   if np.linalg.norm(vg)<1e-7:continue
   assert np.linalg.norm(vg)>.99999
   found.append((float(s),b['spin'],b['refl'],vg/np.linalg.norm(vg)))
 return sorted(found,key=lambda a:a[0])
print('archived public primal',[(a,b,c) for a,b,c,_ in spec(cs[1:],1+cs[0],1)[:5]],flush=True)
# cuts v integer and exact expectation numerator denominators
def cut(v):
 v=np.rint(v*1000000).astype(np.int64)
 assert max(abs(v))<=1000000
 n=int(v@v);assert 999990000000<n<1000010000000
 vv=lambda m:int(v@(m@v))
 # no lift in witness; zero kernel is acceptable
 p=vv(Pnum); b=vv(Bnum);p_q=F(p,12*n);b_q=F(b,72*n)
 coeff=[F(vv(M),s*n) for M,s in zip(Ms,denoms)]
 z=int(0) # exact anchor contraction deferred until necessary
 zz=float(v@Z@v)/n
 return dict(v=v,n=n,p=p_q,b=b_q,c=coeff,z=zz)
def qa(c,delta):return (1-delta)*c['p']+c['b']
def floats(cuts,delta):
 au=np.array([float(qa(c,delta)) for c in cuts]);B=np.array([[float(x) for x in c['c']] for c in cuts]);z=np.array([c['z'] for c in cuts]);return au,B,z
def search(anchor_mode,delta,k=5,iters=40):
 print('\nCASE',anchor_mode,delta,flush=True)
 cuts=[]
 # public primal eigencuts, plus anchor-free point eigencuts used in both
 for aa in [1+cs[0],0.0]:
  for _,_,_,v in spec(cs[1:],aa,k,delta=float(delta)):cuts.append(cut(v))
 x=cs[1:].copy();anchor=1+cs[0] if anchor_mode=='anchored' else 0.0
 box=4.0
 history=[]
 for it in range(iters):
  au,B,z=floats(cuts,delta)
  Dfit=np.column_stack((B,z)) if anchor_mode=='anchored' else B
  # minimize over negative cuts (unrestricted coordinates, optional anchor)
  eq=np.row_stack((Dfit.T,np.ones(len(cuts))))
  dual=linprog(au*1e4,A_eq=eq,b_eq=np.r_[np.zeros(Dfit.shape[1]),1.],bounds=(0,None),method='highs',options={'dual_feasibility_tolerance':1e-9,'primal_feasibility_tolerance':1e-9})
  du=None if not dual.success else float(dual.fun)/1e4
  d=linprog(np.r_[np.zeros(Dfit.shape[1]),-1.],A_ub=np.column_stack((-Dfit,np.ones(len(cuts)))),b_ub=au,bounds=[(-box,box)]*34+([(0,2)] if anchor_mode=='anchored' else [])+[(None,None)],method='highs',options={'dual_feasibility_tolerance':1e-9,'primal_feasibility_tolerance':1e-9})
  if not d.success:print('failed',d.message);break
  x=d.x[:34];anchor=d.x[-2] if anchor_mode=='anchored' else 0.
  vals=spec(x,anchor,k,delta=float(delta))
  status=dict(iter=it,ncuts=len(cuts),dual_bound=du,primal_cut=d.x[-1],true_min=vals[0][0],anchor=anchor)
  history.append(status);print(status,flush=True)
  if du is not None and du < -1e-7:
   inds=np.flatnonzero(dual.x>1e-11)
   print('dual support',len(inds),'min weight',min(dual.x[inds]),flush=True)
   # save support exact data for recovery
   name=f'{anchor_mode}_dual_data.json'
   payload=dict(delta=str(delta),indices=inds.tolist(),y=[float(dual.x[i]) for i in inds],negative_objective=du,
                 entries=[dict(p=str(cuts[i]['p']),b=str(cuts[i]['b']),c=list(map(str,cuts[i]['c'])),v=cuts[i]['v'].tolist(),z=cuts[i]['z']) for i in inds],history=history)
   (base/name).write_text(json.dumps(payload))
   break
  if vals[0][0]>=1e-10:break
  # expand all block low modes; no selective pruning
  for _,_,_,v in vals:cuts.append(cut(v))
 (base/f'{anchor_mode}_fit.json').write_text(json.dumps(dict(delta=str(delta),history=history,x=x.tolist(),anchor=anchor),indent=2))
 return x,anchor
if __name__=='__main__':
 import sys
 target=F(sys.argv[1]) if len(sys.argv)>1 else dd
 modes=sys.argv[2:] or ['unanchored','anchored']
 for mode in modes:search(mode,target)
