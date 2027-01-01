"""Exact base inertia and low-rank update test with quadratic solve residual.
Only creation of rational eigenvector/solve proposals uses floating point.
Every decision is based on exact rational row sums, inertia congruence, and
verified residual bound. No new n x n factor is needed per rank-one candidate.
"""
from pathlib import Path
from fractions import Fraction as F
import math,json,numpy as np
from scipy.linalg import eigh
def normgram(U,den):
    H=U.astype(object).T@U.astype(object)
    return F(max(map(int,np.abs(H).sum(axis=1))),den**2)
def inertia_cert(A_num,A_den,generator,stored=None,error=F(0),fden=2**42):
    Af=np.asarray(A_num,float)/float(A_den)
    if generator:
        ev,V=eigh(Af)
        U=np.rint(V*fden).astype(np.int64)
    else:U=stored
    n=len(A_num)
    assert U.shape==(n,n) and U.dtype==np.int64
    W=U.astype(object)
    C=W.T@A_num@W
    diag=np.diag(C);off=np.abs(C).sum(axis=1)-np.abs(diag)
    lower=F(min(int(abs(a)-b) for a,b in zip(diag,off)),A_den*fden**2)
    metric=normgram(U,fden)
    assert lower>metric*error,('inertia interval inconclusive',float(lower),float(metric*error))
    # U is invertible because its congruence of the exact center is
    # nonsingular. Homotopy from diagonal to congruence and to the true
    # matrix preserves inertia: strict diagonal dominance + error bound.
    neg=sum(int(a)<0 for a in diag)
    return U,dict(negative=neg,positive=n-neg,zero=0,gap=str(lower),metric=str(metric),
                   interval_error=str(error),gap_after_error=str(lower-metric*error))
def rounded_solve(A_num,A_den,W_num,W_den):
    A=np.asarray(A_num,float)/float(A_den);W=np.asarray(W_num,float)/float(W_den)
    Z=np.linalg.solve(A,W)
    mx=float(np.max(np.abs(Z)));shift=max(1,min(43,59-math.ceil(math.log2(max(1.,mx)))))
    den=2**shift
    return np.rint(Z*den).astype(np.int64),den
def inverse_center(A_num,A_den,W_num,W_den,Z_num,Z_den,A_inv_bound):
    # W=A Z+R. For symmetric A, exact identity:
    # W^T A^-1 W = W^T Z + Z^T R + R^T A^-1 R.
    # The first two terms are symmetric together, error is quadratic.
    Z=Z_num.astype(object)
    rn=W_num*(A_den*Z_den)-(A_num@Z)*W_den
    rd=W_den*A_den*Z_den
    errnorm=F(sum(int(a)**2 for a in rn.flat),rd**2)
    err=A_inv_bound*errnorm
    d1=W_den*Z_den;d2=rd*Z_den;den=math.lcm(d1,d2)
    Q=(W_num.T@Z)*(den//d1)+(Z.T@rn)*(den//d2)
    assert np.array_equal(Q,Q.T)
    return Q,den,err,errnorm
def validate_inertia(rdir,M0,den0,T,lowkeys,low_slices,cg,Pexact,candidate,make_dir,generate):
    tau=F(1,10**8);fbase=rdir/'inertia_base.npz';rbase=rdir/'inertia_base.json'
    arrbase={} if generate else dict(np.load(fbase,allow_pickle=False));bases={};br=[]
    for k,tt in T.items():
        n=np.sum(tt*tt,axis=0,dtype=np.int64);dim=len(n)
        sh=np.array([(int(a).bit_length()-1)//2 for a in n]);km=int(max(sh))
        mult=np.array([2**(km-int(s)) for s in sh],object)
        Qs=M0[k]*mult[:,None]*mult[None,:];qd=den0*2**(2*km)
        Gnum=n.astype(object)*mult*mult;gd=2**(2*km)
        cd=math.lcm(qd,gd*tau.denominator);assert (tau*F(cd,gd)).denominator==1
        A_num=Qs*(cd//qd)-np.diag(Gnum)*int(tau*F(cd,gd))
        label=f'J{k[0]}R{k[1]}'
        U,re=inertia_cert(A_num,cd,generate,arrbase.get(label))
        if generate:arrbase[label]=U
        if k not in lowkeys:assert re['negative']==0
        Ainv=F(re['metric'])/F(re['gap'])
        re.update(key=list(k),dimension=dim,inverse_bound=str(Ainv),scale_max=2**km)
        bases[k]=(A_num,cd,mult,2**km,Ainv,re['negative'])
        br.append(re)
        print('base inertia',k,re['negative'],'inverse bound',float(Ainv),flush=True)
    assert sum(r['negative'] for r in br)==4
    base_result=dict(target=str(tau),base='2026-12-27-schur29/pass29',records=br,
                     inode=sum(r['negative'] for r in br))
    if generate:
        np.savez_compressed(fbase,**arrbase);rbase.write_text(json.dumps(base_result,indent=2)+'\n')
    else:assert base_result==json.loads(rbase.read_text())
    # Reuse one base on the selected actual certificate and a bounded rejected
    # candidate from the same selected dictionary with coefficients scaled down.
    # The latter has negative index (not merely an LP failure).
    exact_coeff=list(map(F,candidate['coefficients']))
    selected=candidate['selected_directions']
    if candidate['minimum']<2e-8:
        print('No accepted rank-one candidate; stop at reusable baseline inertia.',flush=True);return
    cases=[('selected',exact_coeff),('small_control',[v/1000 for v in exact_coeff])]
    fupd=rdir/'inertia_updates.npz';rupd=rdir/'inertia_updates.json'
    arrupd={} if generate else dict(np.load(fupd,allow_pickle=False))
    metadata={} if generate else json.loads(rupd.read_text())
    output=[]
    for name,coeff in cases:
        recs=[]
        for key,tt in T.items():
            A_num,cd,mult,scale,Ainv,base_neg=bases[key]
            if key not in lowkeys:
                recs.append(dict(key=list(key),base_negative=base_neg,update_rank_bound=0,final_negative=base_neg,final_zero=0))
                continue
            colnum=[];coldens=[];kc=[]
            for val,d in zip(coeff,selected):
                if val==0:continue
                ue=np.array(d['even'],object);vo=np.array(d['odd'],object)
                ne=int(d['norm_even2']);no=int(d['norm_odd2']);norme=math.isqrt(ne);norme+=norme**2<ne;normo=math.isqrt(no);normo+=normo**2<no
                sl=low_slices[key];m,gamma=cg[key[0]]
                e=Pexact['L','E',m][sl]@ue;o=Pexact['L','O',m][sl]@vo
                # If one projected vector is zero, the direction is exactly zero.
                if not e.any() or not o.any():continue
                colnum.extend([e*mult,o*mult]);coldens.extend([scale*norme,scale*normo])
                kc.append(-2*gamma*val*norme*normo/F(int(d['denominator'])))
            r=len(kc)
            if r==0:
                recs.append(dict(key=list(key),base_negative=base_neg,update_rank_bound=0,final_negative=base_neg,final_zero=0))
                continue
            wd=math.lcm(*coldens);W=np.stack([x*(wd//d) for x,d in zip(colnum,coldens)],axis=1)
            label=name+f'_J{key[0]}R{key[1]}'
            if generate:
                Z,zd=rounded_solve(A_num,cd,W,wd);arrupd[label+'_Z']=Z
            else:
                rr=next(v for ca in metadata['cases'] if ca['name']==name for v in ca['records'] if v['key']==list(key))
                zd=rr['solve_denominator'];Z=arrupd[label+'_Z']
            Qm,qd,err,residual2=inverse_center(A_num,cd,W,wd,Z,zd,Ainv)
            Kinv=np.zeros((2*r,2*r),dtype=object)
            denK=math.lcm(*[(1/k).denominator for k in kc])
            for i,k in enumerate(kc):Kinv[2*i,2*i+1]=Kinv[2*i+1,2*i]=int(denK/k)
            sd=math.lcm(qd,denK);small=-Qm*(sd//qd)-Kinv*(sd//denK)
            U,sr=inertia_cert(small,sd,generate,arrupd.get(label+'_U'),error=err)
            if generate:arrupd[label+'_U']=U
            final_neg=base_neg+sr['negative']-r
            assert 0<=final_neg<=len(A_num)
            sr.update(key=list(key),base_negative=base_neg,update_rank_bound=2*r,final_negative=final_neg,final_zero=0,solve_denominator=zd,residual_frobenius2=str(residual2),base_inverse_bound=str(Ainv))
            recs.append(sr)
            print('low rank inertia',name,key,'update rank',2*r,'negative',final_neg,'small gap',float(F(sr['gap_after_error'])),'quadratic error',float(err),flush=True)
        total=sum(r['final_negative'] for r in recs)
        assert total==0 if name=='selected' else total>0
        output.append(dict(name=name,coefficients=list(map(str,coeff)),total_negative=total,records=recs))
    report=dict(target=str(tau),base_reused=True,cases=output,base_factor_bytes=fbase.stat().st_size,
                update_factor_entries=sum(a.size for a in arrupd.values()))
    if generate:
        np.savez_compressed(fupd,**arrupd);report['update_factor_bytes']=fupd.stat().st_size
        rupd.write_text(json.dumps(report,indent=2)+'\n')
    else:
        report['update_factor_bytes']=fupd.stat().st_size;assert report==metadata
    print('PASS reusable rank-two inertia: selected strictly positive, scaled controls strictly negative',flush=True)
