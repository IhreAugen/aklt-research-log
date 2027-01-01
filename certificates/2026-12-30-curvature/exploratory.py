"""Exploratory necessary ellipsoid: if 0<=Q<=trace(Q)*I, Q²<=TQ."""
from scipy.linalg import eigh
from scipy.optimize import minimize
Ttrace=0.0;ds=[];g0=[]
M0,d0=assemble(coeff,delta)
for k,t in T.items():
    n=np.sum(t*t,axis=0,dtype=np.int64)
    M=np.asarray(M0[k],float)/float(d0)
    Ttrace+=np.sum(np.diag(M)/n)
print('total M=0 lifted trace',Ttrace,flush=True)
for key in active:
    n=np.sum(T[key]*T[key],axis=0,dtype=np.int64)
    norm=np.sqrt(n.astype(float))
    norm2=norm[:,None]*norm[None,:]
    Q=np.asarray(M0[key],float)/float(d0)/norm2
    ds_k=[np.asarray(cache[-2][key],float)/int(z['denominator'])/norm2]+[np.asarray(w[key],float)/(2*6**len(b))/norm2 for w,b in zip(cache[2:-2],basis)]
    assert len(ds_k)==35
    Dm=np.stack(ds_k)
    ev,u=eigh(Q,subset_by_index=[0,0]);t=u[:,0]
    r=Q@t;Dmat=np.einsum('ijk,k->ji',Dm,t)
    # trace of the whole sector constant? numerical inspect
    trace_derivs=np.trace(Dm,axis1=1,axis2=2)
    ds.append((Q,Dm,t,r,Dmat,trace_derivs))
    eig=np.linalg.svd(Dmat,compute_uv=False)
    print('sector',key,'min',ev[0],'svd min max',eig[-1],eig[0],'tr',np.trace(Q),'trace derivatives',np.max(np.abs(trace_derivs)),flush=True)
# Ellipsoid outer necessary bound summed in four normalized reference vectors.
M=sum(d.T@d for _,_,_,_,d,_ in ds)
g=sum(Ttrace*(t@d)-2*(r@d) for _,_,t,r,d,_ in ds)
const=sum(Ttrace*(t@r)-r@r for _,_,t,r,d,_ in ds)
center=np.linalg.solve(M,g/2)
R2=const+center@M@center
rad=np.sqrt(np.diag(np.linalg.inv(M))*R2)
print('center, radii, required deletions', [(i,float(coeff[i] if i else 1+coeff[i]),center[i],rad[i]) for i in range(35)],flush=True)
# Tighten with a finite predeclared collection of individual sector trace
# bounds when direction trace is zero (here report only).
