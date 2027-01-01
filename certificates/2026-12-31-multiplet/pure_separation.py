"""Rational certificate that every real pure single-sector dual kernel has
positive Q(delta=0.38), or is the zero subspace. No claim about mixed duals.

A positive penalty WW^T built from kernel constraints vanishes identically on
the desired subspace. Numerical QR and Cholesky only propose integer factors;
full row residual and modular-rank tests supply exact decisions.
"""
from itertools import product
from fractions import Fraction as F
import json,math,numpy as np
from scipy.linalg import qr,eigh
from fusion_multiplicity import rank_mod

def pure_separation(rdir,blocks,T,M0,den0,delta,full_constraints,metric,generate):
    threshold=F(19,50)
    assert threshold>delta
    fp=rdir/'pure_separation_result.json';facfile=rdir/'pure_separation_factors.npz'
    saved={} if generate else json.loads(fp.read_text())
    factors={} if generate else dict(np.load(facfile,allow_pickle=False))
    recs=[];count=0
    for k in T:
        J,eps=k;n,P,Q,B=metric(k);dim=len(n)
        js=[j for j in range(8) if abs(j-1)<=J<=j+1]
        options=[['E','O'] if all(blocks[j][s]['mults'][0].shape[1] for s in ['E','O']) else [next(s for s in ['E','O'] if not blocks[j][s]['mults'][0].shape[1])] for j in js]
        for sides in product(*options):
            ch=[list(pair) for pair in zip(js,sides)];raw,_=full_constraints(k,ch);tag=f'C{count:03d}';count+=1
            lowrank=rank_mod(raw)
            if lowrank==dim:
                recs.append(dict(tag=tag,key=list(k),choices=ch,status='exact_empty_kernel',modular_rank=lowrank));continue
            assert lowrank>=0
            # Q38 in raw integer T coordinates. The ground constraint is
            # included, so the P_G/100 lift contributes zero on the kernel.
            diff=threshold-delta;d0=math.lcm(den0,12*diff.denominator)
            q0=M0[k]*(d0//den0)-P*int(diff*F(d0,12))
            # Physical normalized constraint columns. QR may pick any subset;
            # an exact positive penalty from that subset suffices.
            if generate:
                Rphys=np.asarray(raw,float)/np.sqrt(n[:,None].astype(float))
                norms=np.linalg.norm(Rphys,axis=0);good=np.flatnonzero(norms>0)
                if len(good):
                    V=Rphys[:,good]/norms[good]
                    U,R,pi=qr(V,mode='economic',pivoting=True)
                    r=int(sum(abs(np.diag(R))>1e-10))
                    piv=good[pi[:r]].tolist()
                    assert r==lowrank,('numerical/modular rank mismatch',tag,r,lowrank)
                    inv=np.linalg.inv(R[:r,:r])/norms[piv,None]
                    mx=float(np.max(np.abs(inv)));shift=max(8,min(62,58-math.ceil(math.log2(max(mx,1e-20)))))
                    make=np.rint(inv*2**shift).astype(np.int64)
                else:piv=[];shift=1;make=np.zeros((0,0),np.int64)
                factors[tag+'_Z']=make
            else:
                old=next(x for x in saved['cases'] if x['tag']==tag)
                piv=old['pivots'];shift=old['white_shift'];make=factors[tag+'_Z']
            assert len(piv)==lowrank and make.dtype==np.int64 and make.shape==(len(piv),len(piv))
            W=raw[:,piv]@make.astype(object);wd=2**shift
            WW=W@W.T
            # Scaled exact raw coordinates avoid huge Gram norm variation.
            sh=np.array([(int(x).bit_length()-1)//2 for x in n]);km=int(max(sh));mult=np.array([2**(km-int(s)) for s in sh],object);gd=2**(2*km)
            if generate:
                qnum=Q-float(diff)*B
                Wf=np.asarray(W,float)/float(wd)/np.sqrt(n[:,None].astype(float));C=Wf@Wf.T
                for power in range(-8,31):
                    alpha=F(2**power) if power>=0 else F(1,2**(-power))
                    qe=qnum+float(alpha)*C
                    if eigh((qe+qe.T)/2,subset_by_index=[0,0],eigvals_only=True)[0]>1e-7:break
                else:raise AssertionError(('no stable penalty',tag))
            else:alpha=F(old['alpha'])
            pd=math.lcm(d0,wd**2*alpha.denominator)
            A=q0*(pd//d0)+WW*int(alpha*F(pd,wd**2))
            scaled=A*mult[:,None]*mult[None,:];den=pd*gd
            shift0=F(1,10**10);cd=math.lcm(den,shift0.denominator)
            S=scaled*(cd//den)-np.eye(dim,dtype=object)*int(shift0*cd)
            sf=2**47
            if generate:
                L=np.linalg.cholesky(np.asarray(S,float)/float(cd))
                fa=np.rint(L*sf).astype(np.int64);factors[tag+'_L']=fa
            else:fa=factors[tag+'_L']
            assert fa.dtype==np.int64 and fa.shape==(dim,dim)
            f=fa.astype(object);R=S*sf**2-(f@f.T)*cd
            err=F(max(map(int,np.abs(R).sum(axis=1))),cd*sf**2);assert err<shift0,('residual',tag,float(err))
            recs.append(dict(tag=tag,key=list(k),choices=ch,status='strict_positive_penalty_on_subspace',modular_rank=lowrank,
                             pivots=piv,white_shift=shift,alpha=str(alpha),exact_row_error=str(err),exact_scaled_margin=str(shift0-err)))
            print('PASS real-pure dual subspace positivity',tag,k,ch,'kernel dimension at most',dim-lowrank,'alpha',float(alpha),flush=True)
    report=dict(target_delta=str(threshold),case_count=count,exact_empty=sum(x['status']=='exact_empty_kernel' for x in recs),
                exact_positive=sum(x['status']=='strict_positive_penalty_on_subspace' for x in recs),cases=recs,scope='real pure single-total-spin/reflection dual witnesses with nonzero P; mixed states or complex pure states tested only against real corrections not covered')
    if generate:
        np.savez_compressed(facfile,**factors);fp.write_text(json.dumps(report,indent=2)+'\n')
    else:assert json.loads(json.dumps(report))==saved
    print('PASS real-pure vs mixed dual separation',count,'exact empty',report['exact_empty'],'exact positive',report['exact_positive'],flush=True)
