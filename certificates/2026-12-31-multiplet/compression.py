"""SVD compression of the *selected correction itself*, not its dual."""
import numpy as np, json
from fractions import Fraction as F
from scipy.linalg import eigh
from scipy.optimize import linprog
def run_compression(candidate,rdir,Re,Ro,ire,iro,director,base,lowkeys,generate):
    fp=rdir/'compression_candidate.json'
    if not generate:
        rec=json.loads(fp.read_text())
        if rec['minimum']<2e-8:return None
        return dict(candidate,selected=rec['selected'],minimum=rec['minimum'],selected_directions=rec['directions'],coefficients=rec['coefficients'])
    M=np.zeros((48,42))
    for d,x in zip(candidate['selected_directions'],candidate['coefficients']):
        M+=float(F(x))*np.outer(Re@np.array(d['even'],float),Ro@np.array(d['odd'],float))/float(d['denominator'])
    u,s,vt=np.linalg.svd(M,full_matrices=False)
    def coord(a,b):
        aa=ire@a;bb=iro@b
        return np.rint(aa/np.max(np.abs(aa))*10**9).astype(np.int64).tolist(),np.rint(bb/np.max(np.abs(bb))*10**9).astype(np.int64).tolist()
    Ds=[]
    for i in range(len(candidate['coefficients'])):
        a,b=coord(u[:,i],vt[i])
        Ds.append(director(dict(kind='primal_SVD',index=i,even=a,odd=b)))
    def test(dirs,cur,tag):
        ds={k:np.stack([z[2][k] for z in dirs]) for k in lowkeys}
        n=len(dirs);cur=np.asarray(cur,float);hist=[];ac=[];bc=[];best=None
        for it in range(48):
            es=[]
            for k in lowkeys:
                Q=base[k]+np.einsum('i,ijk->jk',cur,ds[k])
                ev,U=eigh(Q,subset_by_index=[0,0]);vv=U[:,0];es.append((float(ev[0]),k))
                ac.append(np.r_[-1e7*np.einsum('i,kij,j->k',vv,ds[k],vv),1.]);bc.append(1e7*float(vv@base[k]@vv))
            val,key=min(es);rr=dict(it=it,x=cur.tolist(),minimum=val,key=list(key));hist.append(rr)
            if best is None or val>best['minimum']:best=rr
            lp=linprog(np.r_[np.zeros(n),-1.],A_ub=ac,b_ub=bc,bounds=[(-.01,.01)]*n+[(None,None)],method='highs')
            if not lp.success:break
            new=np.rint(lp.x[:-1]*1e12)/1e12
            if np.max(np.abs(new-cur))<1e-12:break
            cur=new
        print('compression',tag,'initial',hist[0]['minimum'],'best',best['minimum'],'iterations',len(hist),flush=True)
        return dict(best=best,history=hist)
    tests=[]
    for r in range(1,len(Ds)+1):
        ss=2*s[:r]
        results=test(Ds[:r],ss,'rank '+str(r))
        tests.append(dict(rank=r,**results))
    passes=[x for x in tests if x['best']['minimum']>=2e-8]
    chosen=min(passes,key=lambda x:x['rank']) if passes else max(tests,key=lambda x:x['best']['minimum'])
    r=chosen['rank'];best=chosen['best']
    # Direct physical SVD, refitted within fixed singular subspaces.
    coeff=[str(F(int(round(x*1e12)),10**12)) for x in best['x']]
    record=dict(singular_values=s[:len(Ds)].tolist(),tests=tests,selected='primal_SVD_rank_'+str(r),minimum=best['minimum'],directions=[x[0] for x in Ds[:r]],coefficients=coeff)
    fp.write_text(json.dumps(record,indent=2)+'\n')
    if best['minimum']<2e-8:return None
    return dict(candidate,selected=record['selected'],minimum=record['minimum'],selected_directions=record['directions'],coefficients=record['coefficients'])
