"""Exact positive lower bound on mandatory cross-sector cancellation.
Use the .36 common positive certificate on all sectors except J2+ and
the .38 independent J2+ certificate. For a dual at quotient <=.350124,
their different local coefficients must pair nontrivially with the
sector's local response. Cauchy-Schwarz in physical multiplicity norm
turns this into a basis-independent quantitative lower bound.
"""
from fractions import Fraction as F
import math,json
import numpy as np
from range_exclusion import fl

def arr(A):return np.array([[int(A[i,j])for j in range(A.ncols())]for i in range(A.nrows())],object)

def run(rdir,blocks,generate):
    path=rdir.parent/'2027-01-01-core'/'cancellation_bound.json'
    m=json.loads((rdir/'mass_bound.json').read_text());s=json.loads((rdir/'sector_independent_primal.json').read_text())
    assert m['omitted_key']==[2,1] and F(m['target_delta'])==F(9,25)
    sec=next(x for x in s['sectors']if x['key']==[2,1]);assert sec['status']=='exact_positive' and F(sec['target_delta'])==F(19,50)
    mf=dict(np.load(rdir/'mass_bound_factors.npz',allow_pickle=False))
    sf=dict(np.load(rdir/'sector_independent_primal_factors.npz',allow_pickle=False))
    # Full common raw local cross-parity coefficients of rest certificate.
    shift=m['coeff_shift'];off=0;rest={}
    for j,block in blocks.items():
        if not all(block[b]['mults'][0].shape[1]for b in ('E','O')):continue
        de=block['E']['mults'][0].shape[1];do=block['O']['mults'][0].shape[1];l=de*do
        se=next(x['shift']for x in m['whitening']if x['j']==j and x['side']=='E')
        so=next(x['shift']for x in m['whitening']if x['j']==j and x['side']=='O')
        Y=fl(mf[f'W{j}E'])*fl(mf['mass_X'][off:off+l].reshape(de,do))*fl(mf[f'W{j}O'].T)
        rest[j]=(arr(Y),2**(se+so+shift));off+=l
    assert off==len(mf['mass_X'])
    # In independent-sector code local channel uses R+R^T without
    # the common multiplier -2*c. Convert to the SAME raw coordinates:
    # Y_J=-Z/(2*c), with zero outside selected exact local pivot columns.
    offset=0;parts=[];total=F(0)
    for ch in sec['channels']:
        j=ch['j'];e=ch['E'];o=ch['O'];ep=e['pivots'];op=o['pivots'];nn,mm=ch['shape']
        Z=fl(sf[f'J2R+1_E{j}'])*fl(sf['J2R+1_X'][offset:offset+nn*mm].reshape(nn,mm))*fl(sf[f'J2R+1_O{j}'].T)
        offset+=nn*mm
        raw,den=rest[j];c=F(ch['positive_magnetic_scale']);assert c>0
        scale= -1/(2*c*2**(e['shift']+o['shift']+sec['coeff_shift']))
        other=np.zeros(raw.shape,object);other[np.ix_(ep,op)]=arr(Z)*scale.numerator
        d=math.lcm(den,scale.denominator)
        Y=other*(d//scale.denominator)-raw*(d//den)
        UE=blocks[j]['E']['mults'][0];UO=blocks[j]['O']['mults'][0]
        EE=fl(UE);OO=fl(UO);GE=EE.transpose()*EE;GO=OO.transpose()*OO;YY=fl(Y)
        z=arr(GE*YY*GO);normsq=F(int(np.sum(Y*z)),d*d);assert normsq>=0;total+=normsq
        parts.append(dict(j=j,physical_coefficient_difference_frobenius_squared=str(normsq),decimal=float(normsq)))
    assert offset==len(sf['J2R+1_X']) and total>0
    prec=10**6
    U=F(math.isqrt((total.numerator*prec*prec)//total.denominator)+1,prec)
    assert U*U>total
    upper=F(350124,10**6);lower=(F(9,25)-upper)/U
    report=dict(assumed_dual_quotient_upper=str(upper),partition='J=2 reflection+ versus all other sectors',
                positive_threshold_rest=m['target_delta'],positive_threshold_J2=sec['target_delta'],
                physical_coefficient_difference_squared=parts,total_squared=str(total),norm_upper=str(U),
                response_over_endpoint_weight_lower=str(lower),decimal=float(lower),
                scope='strict lower bound on sqrt(sum_j ||4 R_E^{-T} L_{j,J2+} R_O^{-1}||_F^2)/Tr(W P), where R_i^T R_i are local M0 Gram matrices. Applies to every real symmetry-averaged ground-projected feasible dual at quotient <=.350124, not only optima. Does not bound physical spectral gap.')
    if generate:path.write_text(json.dumps(report,indent=2)+'\n')
    else:assert report==json.loads(path.read_text())
    print('PASS exact mandatory cross-sector response lower',float(lower),'norm Y bound',float(U),flush=True)
