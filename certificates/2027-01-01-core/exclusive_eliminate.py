"""Lossless elimination of a parity cross channel occurring in one sector.

Suppose W=ZZ^T>=0 and E^T W O=0. Row spans of E^T Z and O^T Z
are orthogonal. Split factor columns by their orthogonal row-space
decomposition: W is a sum of two PSD matrices supported in ker E^T
and ker O^T. The converse is immediate. This is the dual of the strict
projection/elimination lemma; no independent splitting is asserted for
multiple exclusive channels unless the required projectors commute.
"""
from fractions import Fraction as F
import numpy as np, math
from scipy.linalg import null_space,eigh
from range_exclusion import fl
from core_newton import run_core

def run_eliminated(out,npz,old,arrays,keys,base,chans,offset,raw_q,calc,exact_group,target,whitemeta,generate,four=False,j3minus=False,masswarm=False):
    # Unique necessary three-sector core. Channel 3 is absent from both J=1 blocks.
    core=[(1,-1),(1,1)]+([(0,1)]if four else [])+[(2,1)]+([(3,-1)]if j3minus else []);k=core[-1];jleaf=4 if j3minus else 3
    participants=[h for h in core if any(c['j']==jleaf for c in chans[h])]
    assert participants==[k]
    special=next(c for c in chans[k] if c['j']==jleaf)
    n=base[k]['n'];d=len(n)
    b2={};ch2={};pseudo=[]
    Kinfo=[]
    for h in core[:-1]:
        b2[h]=base[h];ch2[h]=chans[h];pseudo.append(h)
    for side,mat,raw in [('E',special['A'],special['E']),('O',special['B'],special['O'])]:
        Q=null_space(mat.T,rcond=1e-11)
        rr=fl(raw).rank();assert Q.shape==(d,d-rr) and rr==raw.shape[1]
        assert np.linalg.norm(mat.T@Q)<1e-9
        h=(*k,side);pseudo.append(h)
        b2[h]=dict(A=Q.T@base[k]['A']@Q,B=Q.T@base[k]['B']@Q)
        ch2[h]=[dict(c,A=Q.T@c['A'],B=Q.T@c['B']) for c in chans[k] if c['j']!=jleaf]
        Kinfo.append(dict(side=side,original_dimension=d,exact_channel_rank=rr,restriction_dimension=d-rr))
        print('exclusive channel restriction',side,Kinfo[-1],flush=True)
    def calc2(h,x):
        if len(h)==2:return calc(h,x)
        H=b2[h]['A'].copy()
        for c in ch2[h]:
            R=float(c['multiplier'])*c['A']@x[c['sl']].reshape(c['shape'])@c['B'].T
            H+=R+R.T
        return (H+H.T)/2
    def exact2(group,xi,shift,tag):
        assert list(group)==pseudo
        # The coefficient of the eliminated channel is exactly zero.
        assert not xi[special['sl']].any()
        checks=exact_group(core[:-1],xi,shift,tag)
        q,den,n=raw_q(k,xi,shift);norm=np.sqrt(n[:,None]*n[None,:])
        qf=np.asarray(q,float)/float(den)/norm
        for side,mat,raw,ds in [('E',special['A'],special['E'],special['sE']),('O',special['B'],special['O'],special['sO'])]:
            h=(*k,side);name=tag+f'_J{k[0]}R{k[1]:+d}_{side}'
            if generate:
                penalty=mat@mat.T
                for power in range(-16,29):
                    alpha=F(2**power)if power>=0 else F(1,2**(-power))
                    if eigh(qf+float(alpha)*penalty,subset_by_index=[0,0],eigvals_only=True)[0]>2e-9:break
                else:raise AssertionError('no stable restricted positivity penalty')
            else:
                prior=next(x for x in old['trials']if x['tag']==tag)
                rec=next(x for x in prior['blocks']if x['key']==list(h));alpha=F(rec['penalty_alpha'])
            D=math.lcm(den,2**(2*ds)*alpha.denominator)
            S=q*(D//den)+(raw@raw.T)*int(alpha*F(D,2**(2*ds)))
            sh=np.array([(int(x).bit_length()-1)//2 for x in n]);km=int(max(sh))
            mult=np.array([2**(km-int(a))for a in sh],object)
            S=S*mult[:,None]*mult[None,:];d1=D*2**(2*km)
            tau=F(1,10**12);cd=math.lcm(d1,tau.denominator)
            Z=S*(cd//d1)-np.eye(d,dtype=object)*int(tau*cd);sf=2**47
            if generate:
                fa=np.rint(np.linalg.cholesky(np.asarray(Z,float)/float(cd))*sf).astype(np.int64);arrays[name]=fa
            else:fa=arrays[name]
            assert fa.shape==(d,d) and fa.dtype==np.int64
            fi=fa.astype(object);R=Z*sf**2-(fi@fi.T)*cd
            err=F(max(map(int,np.abs(R).sum(axis=1))),cd*sf**2);assert err<tau
            checks.append(dict(key=list(h),penalty_alpha=str(alpha),exact_row_error=str(err),
                               exact_scaled_margin=str(tau-err),restriction_dimension=next(x['restriction_dimension']for x in Kinfo if x['side']==side)))
        return checks
    # Kinfo is a deterministic exact audit bound, reflected in scope text.
    scope=('Lossless single exclusive j=3 channel on J2+: PSD decomposition into the E/O parity kernels. '
           'Shared other channels; exact positive penalties certify restrictions, not full q outside this group. '
           f'Restriction dimensions {[r["restriction_dimension"]for r in Kinfo]}; failures numeric only.')
    if four:scope+=' Additional sector (0,+).'
    if j3minus:scope='Lossless exclusive j=4 channel on J3- in core plus (3,-); other shared channels; bound applies only to this group; two kernel restrictions, numeric failure not exclusion.'
    if generate and j3minus:
        seedmeta=__import__("json").loads((out.parent/"four_completion.json").read_text())
        with np.load(out.parent/"four_completion_factors.npz",allow_pickle=False) as fd:
            assert all(np.array_equal(arrays[name],fd[name])for name in arrays if name.startswith("W"))
            seed=fd["four_completion_X"].astype(float)/2**seedmeta["coefficient_shift"]
        assert not seed[special["sl"]].any()
        np.savez_compressed(out.parent/"four_completion_progress.npz",x=seed)
    if generate and masswarm:
        import json
        from scipy.optimize import minimize_scalar
        prior=out.parent.parent/'2026-12-31-multiplet'
        meta=json.loads((prior/'mass_bound.json').read_text())
        f=dict(np.load(prior/'mass_bound_factors.npz',allow_pickle=False))
        xx=np.zeros(offset);pos=0
        for j in range(8):
            name=f'W{j}E'
            if name not in arrays:continue
            n1=arrays[name].shape[0];n2=arrays[f'W{j}O'].shape[0];L=n1*n2
            def transform(side):
                ns=next(t['shift']for t in whitemeta if t['j']==j and t['side']==side)
                os=next(t['shift']for t in meta['whitening']if t['j']==j and t['side']==side)
                Wnew=arrays[f'W{j}{side}'].astype(float)/2**ns
                Wold=f[f'W{j}{side}'].astype(float)/2**os
                return np.linalg.solve(Wnew,Wold)
            X=f['mass_X'][pos:pos+L].reshape(n1,n2).astype(float)/2**meta['coeff_shift']
            xx[pos:pos+L]=(transform('E')@X@transform('O').T).ravel();pos+=L
        assert pos==offset
        xx[special['sl']]=0
        seedprev=np.load(out.parent/'four_core_J3minus_progress.npz',allow_pickle=False)['x']
        with np.load(out.parent/'four_core_J3minus_factors.npz',allow_pickle=False)as z:
            assert all(np.array_equal(arrays[a],z[a])for a in arrays if a.startswith('W'))
        def quality(x):
            e=np.concatenate([eigh(calc2(h,x),eigvals_only=True,check_finite=False)for h in pseudo])
            z=np.minimum(e-3e-8,0);return float(z@z/2),float(e.min())
        q0,q1=quality(seedprev),quality(xx)
        opt=minimize_scalar(lambda t:quality((1-t)*seedprev+t*xx)[0],bounds=(0,1),method='bounded',options={'xatol':1e-9})
        mix=(1-opt.x)*seedprev+opt.x*xx;qm=quality(mix)
        # If blending at the already refined point does not produce a
        # material decrease, use the genuinely different mass seed route.
        use_mix=qm[0]<.95*q0[0]
        seed=mix if use_mix else xx
        audit=dict(previous=list(q0),mass_seed=list(q1),segment_minimum=list(qm),segment_mass_fraction=float(opt.x),chosen='mix'if use_mix else 'mass_only',scope='numerical seed comparison only; prior mass certificate is strict on all except J2+, and j4 ignored on exclusive kernels')
        (out.parent/'four_J3minus_mass_seed_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
        np.savez_compressed(out.parent/'four_mass_warm_progress.npz',x=seed)
        np.savez_compressed(out.parent/'four_mass_warm_factors.npz',**{name:arrays[name]for name in arrays if name.startswith('W')})
        print('mass warm seed quality',audit,flush=True)
    run_core(out,npz,old,arrays,pseudo,b2,ch2,offset,calc2,exact2,target,whitemeta,generate,
             groups_override=[((('four_core_J3minus_mass' if masswarm else 'four_core_J3minus') if j3minus else 'four_core_J0plus' if four else 'exclusive_core'),pseudo)],
             iterations=((400,80) if masswarm else (600,120) if (four or j3minus) else (60,100)),scope=scope,direct=True,
             resume_prefix=("four_mass_warm" if masswarm else "four_completion" if j3minus else "exclusive_core" if four else "exclusive_core_pass1"))
