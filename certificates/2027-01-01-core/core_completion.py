"""Construct explicit eliminated j=3 correction by a Schur completion.
Numerical projection-lemma completion proposes coefficients; the original
full raw group Gram checker certifies strict positivity. Also test which
additional sectors are positive WITHOUT refitting any shared coefficient.
"""
from fractions import Fraction as F
import json,math,numpy as np
from scipy.linalg import null_space,eigh,solve
from range_exclusion import fl

def run_completion(out,npz,old,arrays,keys,base,chans,offset,calc,exact_group,target,whitemeta,generate,four=False):
    core=[(1,-1),(1,1)]+([(0,1)]if four else [])+[(2,1)];k=core[-1];tag='four_completion' if four else 'completion'
    ch=next(c for c in chans[k]if c['j']==3)
    assert all(not any(c['j']==3 for c in chans[h])for h in core[:-1])
    if generate:
        # Use archived dense-Newton proposal regardless of whether its
        # independent exact kernel certificate has completed.
        p=out.parent
        src='four_core_J0plus' if four else 'exclusive_core'
        with np.load(p/(src+'_factors.npz'),allow_pickle=False)as f:
            assert all(np.array_equal(arrays[name],f[name])for name in arrays if name.startswith('W'))
            seed=f[src+'_X']
        x0=np.load(p/(src+'_progress.npz'),allow_pickle=False)['x']
        sh0=max(16,min(55,58-math.ceil(math.log2(max(float(np.max(np.abs(x0))),1e-20)))))
        assert np.array_equal(seed,np.rint(x0*2**sh0).astype(np.int64))
        x=seed.astype(float)/2**sh0;assert not x[ch['sl']].any()
        E,O=ch['A'],ch['B'];rE=fl(ch['Eraw']).rank();rO=fl(ch['Oraw']).rank()
        rEO=fl(np.concatenate([ch['Eraw'],ch['Oraw']],axis=1)).rank()
        S3=null_space(np.concatenate([E,O],axis=1).T,rcond=1e-11)
        S1=null_space(np.vstack([E.T,S3.T]),rcond=1e-11)
        S2=null_space(np.vstack([O.T,S3.T]),rcond=1e-11)
        S4=null_space(np.concatenate([S3,S1,S2],axis=1).T,rcond=1e-11)
        assert S3.shape[1]==len(E)-rEO
        assert S1.shape[1]==rEO-rE and S2.shape[1]==rEO-rO
        assert S4.shape[1]==rE+rO-rEO
        S=np.concatenate([S3,S1,S2,S4],axis=1);assert S.shape==(len(E),len(E))
        n0,n1,n2,n4=[a.shape[1]for a in [S3,S1,S2,S4]]
        B=S.T@calc(k,x)@S
        C=B[n0:,n0:]-B[n0:,:n0]@solve(B[:n0,:n0],B[:n0,n0:],assume_a='pos') if n0 else B
        a=slice(0,n1);b=slice(n1,n1+n2);c=slice(n1+n2,n1+n2+n4)
        mins=[float(eigh(C[t,t],subset_by_index=[0,0],eigvals_only=True)[0])for t in (a,b)if t.stop>t.start]
        print('completion Schur diagonals',mins,'S dimensions',[n0,n1,n2,n4],flush=True);assert min(mins)>0
        K=np.zeros((rE,rO))
        # Row blocks S2,S4; column blocks S1,S4.
        K[:n2,:n1]=-C[b,a]
        if n4:
            K[:n2,n1:]=-C[b,c];K[n2:,:n1]=-C[c,a]
            K[n2:,n1:]=(max(1e-6,min(mins))*np.eye(n4)-C[c,c])/2
        LA=np.concatenate([S2,S4],axis=1).T@E
        RB=O.T@np.concatenate([S1,S4],axis=1)
        X=solve(LA,K)@np.linalg.inv(RB)/float(ch['multiplier'])
        x[ch['sl']]=X.ravel()
        mins={h:float(eigh(calc(h,x),subset_by_index=[0,0],eigvals_only=True)[0])for h in keys}
        proposal=dict(subspace_dimensions=[n0,n1,n2,n4],exact_concat_rank=rEO,core_minimum=min(mins[h]for h in core),
                      condition_S=float(np.linalg.cond(S)),all_numeric_minima=[dict(key=list(h),minimum=v)for h,v in mins.items()])
        print('completed group initial minima',proposal,flush=True)
        assert min(mins[h]for h in core)>1e-10
        shift=max(16,min(55,58-math.ceil(math.log2(max(float(np.max(np.abs(x))),1e-20)))))
        xi=np.rint(x*2**shift).astype(np.int64);arrays[tag+'_X']=xi
        group=[h for h in keys if mins[h]>2e-9];assert set(core)<=set(group)
    else:
        proposal=old['proposal'];shift=old['coefficient_shift'];xi=arrays[tag+'_X'];group=list(map(tuple,old['positive_group']))
    # Validate exact core, then each extra separately so a marginal extra
    # failure never discards the core conclusion.
    checks=exact_group(core,xi,shift,tag)
    good=list(core);bad=[]
    for h in group:
        if h in core:continue
        try:checks+=exact_group([h],xi,shift,tag);good.append(h)
        except (AssertionError,np.linalg.LinAlgError):
            if not generate:raise
            bad.append(list(h))
    report=dict(target_delta=str(target),scope='explicit projection lemma completion of the eliminated local j=3 coefficient; exact common group in original matrices, no refitting on adjacent sectors; not a globally feasible gap certificate unless all blocks pass',
                whitening=whitemeta,proposal=proposal,coefficient_shift=shift,
                positive_group=[list(h)for h in good],checks=checks,failed_extra_exact=bad)
    if generate:np.savez_compressed(npz,**arrays);out.write_text(json.dumps(report,indent=2)+'\n')
    else:assert report==old
    print('PASS exact completed group',good,flush=True)
