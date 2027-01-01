"""Exact restricted-kernel certificate of the positive dense-Newton proposal.

Unlike the large-penalty attempt, directly build a rational kernel congruence,
reduce its integer basis by LLL, then independently check dyadic Cholesky
residuals. LLL and numerical basis conditioning are only preconditioners:
rank, null-space equations, and strict positivity are verified exactly.
"""
from fractions import Fraction as F
import math,json,hashlib
import numpy as np
from scipy.linalg import qr,eigh
from flint import fmpz_mat
from range_exclusion import fl

def arr(A):return np.array([[int(A[i,j])for j in range(A.ncols())]for i in range(A.nrows())],object)
def khash(A):return hashlib.sha256((';'.join(','.join(map(str,r))for r in A)).encode()).hexdigest()

def run_certify(out,npz,old,arrays,base,chans,raw_q,exact_group,target,whitemeta,generate):
    core=[(1,-1),(1,1),(2,1)];k=core[-1];tag='exclusive_core'
    seedf=out.parent/'exclusive_core_factors.npz';prog=out.parent/'exclusive_core_progress.npz'
    assert all(any(c['j']==3 for c in chans[h])==(h==k) for h in core)
    ch=next(c for c in chans[k]if c['j']==3)
    if generate:
        with np.load(seedf,allow_pickle=False)as dat:
            assert all(np.array_equal(arrays[name],dat[name])for name in arrays if name.startswith('W'))
            xi=dat[tag+'_X']
        x=np.load(prog,allow_pickle=False)['x']
        shift=max(16,min(55,58-math.ceil(math.log2(max(float(np.max(np.abs(x))),1e-20)))))
        assert np.array_equal(xi,np.rint(x*2**shift).astype(np.int64))
        arrays[tag+'_X']=xi
    else:xi=arrays[tag+'_X'];shift=old['coefficient_shift']
    assert not xi[ch['sl']].any() and xi.dtype==np.int64
    checks=exact_group(core[:-1],xi,shift,tag)
    q,den,n=raw_q(k,xi,shift);d=len(n);records=[]
    for side,raw in [('E',ch['Eraw']),('O',ch['Oraw'])]:
        A=fl(raw.T);rank=A.rank();K0,rd=A.nullspace();assert rd==d-rank and rd>0
        K=fmpz_mat([[K0[i,j]for j in range(rd)]for i in range(d)])
        assert (A*K).is_zero() and K.rank()==rd
        # LLL of the row lattice improves conditioning; exact span and
        # independence are independently checked on output.
        K=K.transpose().lll().transpose()
        assert (A*K).is_zero() and K.rank()==rd
        ka=arr(K);hash0=khash(ka)
        sc=[max(int(abs(ka[i,j])).bit_length()+(int(n[i]).bit_length()+1)//2 for i in range(d))for j in range(rd)]
        km=max(sc);S=np.array([[float(F(int(ka[i,j]),2**sc[j]))*math.sqrt(int(n[i])) for j in range(rd)]for i in range(d)])
        label=tag+'_'+side
        if generate:
            _,R=qr(S,mode='economic');inv=np.linalg.inv(R)
            mx=float(np.max(np.abs(inv)));ws=max(8,min(55,58-math.ceil(math.log2(max(mx,1e-20)))))
            W=np.rint(inv*2**ws).astype(np.int64);arrays[label+'_W']=W
        else:
            rec=next(r for r in old['kernel_checks']if r['side']==side);ws=rec['whitening_shift'];W=arrays[label+'_W']
        assert W.shape==(rd,rd) and W.dtype==np.int64 and fl(W).rank()==rd
        Ka=ka*np.array([2**(km-i)for i in sc],object)[None,:];K2=fl(Ka)*fl(W)
        assert (A*K2).is_zero()
        M=arr(K2.transpose()*fl(q)*K2)
        Den=den*2**(2*(km+ws))
        # Exact scaled strict positivity. Choose the guard far below the
        # actual reduced physical margin, but much larger than roundoff.
        tau=F(1,10**9);cd=math.lcm(Den,tau.denominator)
        Snum=M*(cd//Den)-np.eye(rd,dtype=object)*int(tau*cd)
        sf=2**47
        if generate:
            ff=np.array([[float(F(int(a),cd))for a in row]for row in Snum])
            print('exact kernel congruence proposed',side,'rank',rd,'numeric shifted min',float(eigh(ff,subset_by_index=[0,0],eigvals_only=True)[0]),flush=True)
            fa=np.rint(np.linalg.cholesky(ff)*sf).astype(np.int64);arrays[label+'_L']=fa
        else:fa=arrays[label+'_L']
        assert fa.shape==(rd,rd) and fa.dtype==np.int64
        fi=fa.astype(object);R=Snum*sf**2-(fi@fi.T)*cd
        err=F(max(map(int,np.abs(R).sum(axis=1))),cd*sf**2);assert err<tau,(side,float(err))
        records.append(dict(side=side,sector=list(k),rank_of_channel=rank,restriction_dimension=rd,
            exact_kernel_hash=hash0,scales=sc,whitening_shift=ws,
            exact_row_error=str(err),exact_scaled_margin=str(tau-err)))
        print('PASS exact exclusive kernel strict positivity',side,rd,float(tau-err),flush=True)
    report=dict(target_delta=str(target),scope='The only remaining three-sector core is excluded at target .350124. j=3 is exclusive to J2+; PSD dual decomposition into two parity kernels is exact. Common other channels, strict positivity verified separately on J1± and each kernel. All other triples excluded at .3502 by previous exact certificates; therefore at least four distinct sectors are necessary. Not a global physical gap bound.',
        coefficient_shift=shift,whitening=whitemeta,core=[list(x)for x in core],full_block_checks=checks,
        kernel_checks=records)
    if generate:
        np.savez_compressed(npz,**arrays);out.write_text(json.dumps(report,indent=2)+'\n')
    else:assert report==old
    print('PASS exact four-sector necessity at .350124',flush=True)
