"""Four-sector completion search: use only one exclusive channel at a time.

The tested group consists of the necessary core and one additional sector.
Eliminate the largest unique full matrix channel on the additional sector
with the strict projection lemma. Any other exclusive channel stays in the
shared-variable problem; simultaneous independent kernel splitting is NOT
performed. If positivity found, reconstruct a full correction by Schur
completion and independently check the original matrices exactly.
"""
import math,json
from fractions import Fraction as F
import numpy as np
from scipy.linalg import null_space,eigh,solve
from core_newton import run_core
from range_exclusion import fl

def run_leaf(out,npz,old,arrays,keys,base,chans,offset,calc,exact_group,target,whitemeta,generate,label):
    k=(2,-1) if label=='bothlow' else (int(label[0]),-1 if label.endswith('minus')else 1)
    core=[(1,-1),(1,1),(2,1)]+([(0,1)]if label=='bothlow'else [])+[k]
    leafs=[c for c in chans[k] if not any(any(a['j']==c['j'] for a in chans[h])for h in core[:-1])]
    ch=max(leafs,key=lambda a:a['shape'][0]*a['shape'][1]) if leafs else None
    group=core[:];b2={h:base[h]for h in core};c2={h:chans[h]for h in core}
    restrictions=[]
    if ch:
        group=group[:-1]
        for side,mat in [('E',ch['A']),('O',ch['B'])]:
            raw=ch[side+'raw'];rank=fl(raw).rank()
            Q=null_space(mat.T,rcond=1e-11)
            assert Q.shape==(len(mat),len(mat)-rank) and rank==raw.shape[1]
            assert np.linalg.norm(mat.T@Q)<1e-9
            h=(*k,side);group.append(h);b2[h]=dict(A=Q.T@base[k]['A']@Q,B=Q.T@base[k]['B']@Q)
            c2[h]=[dict(a,A=Q.T@a['A'],B=Q.T@a['B'])for a in chans[k]if a['j']!=ch['j']]
            restrictions.append(int(Q.shape[1]))
    def calc2(h,x):
        if len(h)==2:return calc(h,x)
        H=b2[h]['A'].copy()
        for a in c2[h]:
            R=float(a['multiplier'])*a['A']@x[a['sl']].reshape(a['shape'])@a['B'].T
            H+=R+R.T
        return (H+H.T)/2
    tag='leaf_scan_'+label
    def complete(x):
        if not ch:return x
        assert not x[ch['sl']].any()
        E,O=ch['A'],ch['B'];rE=fl(ch['Eraw']).rank();rO=fl(ch['Oraw']).rank()
        rEO=fl(np.concatenate([ch['Eraw'],ch['Oraw']],axis=1)).rank()
        S3=null_space(np.concatenate([E,O],axis=1).T,rcond=1e-11)
        S1=null_space(np.vstack([E.T,S3.T]),rcond=1e-11)
        S2=null_space(np.vstack([O.T,S3.T]),rcond=1e-11)
        S4=null_space(np.concatenate([S3,S1,S2],axis=1).T,rcond=1e-11)
        n0,n1,n2,n4=[a.shape[1]for a in [S3,S1,S2,S4]]
        assert (n0,n1,n2,n4)==(len(E)-rEO,rEO-rE,rEO-rO,rE+rO-rEO)
        S=np.concatenate([S3,S1,S2,S4],axis=1)
        B=S.T@calc(k,x)@S
        C=B[n0:,n0:]-B[n0:,:n0]@solve(B[:n0,:n0],B[:n0,n0:],assume_a='pos') if n0 else B
        a=slice(0,n1);b=slice(n1,n1+n2);c=slice(n1+n2,n1+n2+n4)
        mins=[float(eigh(C[t,t],subset_by_index=[0,0],eigvals_only=True)[0])for t in(a,b)if t.stop>t.start]
        assert min(mins)>0
        K=np.zeros((rE,rO));K[:n2,:n1]=-C[b,a]
        if n4:
            K[:n2,n1:]=-C[b,c];K[n2:,:n1]=-C[c,a]
            K[n2:,n1:]=(max(1e-6,min(mins))*np.eye(n4)-C[c,c])/2
        X=solve(np.concatenate([S2,S4],axis=1).T@E,K)@np.linalg.inv(O.T@np.concatenate([S1,S4],axis=1))/float(ch['multiplier'])
        x=x.copy();x[ch['sl']]=X.ravel()
        print('Schur completion dimensions',n0,n1,n2,n4,'min',mins,flush=True)
        return x
    def check(pseudo,xi,shift,nam):
        assert list(pseudo)==group and nam==tag
        if generate:
            x=complete(xi.astype(float)/2**shift)
            shift2=max(16,min(55,58-math.ceil(math.log2(max(float(np.max(np.abs(x))),1e-20)))))
            xi2=np.rint(x*2**shift2).astype(np.int64)
            arrays[tag+'_completed_X']=xi2;arrays[tag+'_completed_shift']=np.array(shift2,dtype=np.int64)
            rest=[h for h in keys if h not in core and eigh(calc(h,x),subset_by_index=[0,0],eigvals_only=True)[0]>2e-9]
        else:
            xi2=arrays[tag+'_completed_X'];shift2=int(arrays[tag+'_completed_shift'])
            rest=[tuple(r['key'])for r in old['trials'][0]['blocks']if tuple(r['key'])not in core]
        checks=exact_group(core,xi2,shift2,tag+'_completed')
        for h in rest:
            try:checks+=exact_group([h],xi2,shift2,tag+'_completed')
            except (AssertionError,np.linalg.LinAlgError):
                if not generate:raise
        return checks
    # Fixed seed from original completed three/four-sector proof.
    src=out.parent/('leaf_scan_2minus.json' if label=='bothlow' else 'four_completion.json');meta=json.loads(src.read_text())
    if generate:
        with np.load(src.with_name(src.stem+'_factors.npz'),allow_pickle=False)as fd:
            x0=(fd['leaf_scan_2minus_completed_X'].astype(float)/2**int(fd['leaf_scan_2minus_completed_shift']) if label=='bothlow' else fd['four_completion_X'].astype(float)/2**meta['coefficient_shift'])
            pos=0
            # Whitening may differ by BLAS build, convert with explicit coordinate change.
            for j in range(8):
                name=f'W{j}E'
                if name not in arrays:continue
                ne,no=arrays[name].shape[0],arrays[f'W{j}O'].shape[0];L=ne*no
                X=x0[pos:pos+L].reshape(ne,no)
                transforms=[]
                for side in ('E','O'):
                    a=next(t['shift']for t in whitemeta if t['j']==j and t['side']==side)
                    b=next(t['shift']for t in meta['whitening']if t['j']==j and t['side']==side)
                    transforms.append(np.linalg.solve(arrays[f'W{j}{side}'].astype(float)/2**a,fd[f'W{j}{side}'].astype(float)/2**b))
                x0[pos:pos+L]=(transforms[0]@X@transforms[1].T).ravel();pos+=L
            assert pos==offset
        if ch:x0[ch['sl']]=0
        np.savez_compressed(out.parent/(tag+'_seed_progress.npz'),x=x0)
        np.savez_compressed(out.parent/(tag+'_seed_factors.npz'),**{name:arrays[name]for name in arrays if name.startswith('W')})
    scope=f'Necessary core plus {k}'+(' and (0,1)'if label=='bothlow'else '')+'. '+(f'Only exclusive j={ch["j"]} removed; restriction sizes {restrictions}; all other channels retained. 'if ch else 'No exclusive channel; full common matrix. ')+'Exact positive outcomes require original full-block integer certificate; other outcomes neither disprove nor prove feasibility.'
    print(scope,flush=True)
    run_core(out,npz,old,arrays,group,b2,c2,offset,calc2,check,target,whitemeta,generate,
        groups_override=[(tag,group)],iterations=(260,55),scope=scope,direct=True,resume_prefix=tag+'_seed')
