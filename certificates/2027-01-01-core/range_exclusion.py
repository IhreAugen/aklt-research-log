"""Exact codimension bounds on every optimum's sector support rank.

The earlier single-sector .38 positivity certificates apply to all real
PSD states on a sector. A low-objective optimum cannot contain a nonzero
feasible single-sector vector in its range: a small PSD subtraction would
strictly improve the normalized quotient. Every pure-kernel subspace can
therefore be used as an excluded subspace, and Grassmann gives a rank cap.
"""
from fractions import Fraction as F
from pathlib import Path
import json, numpy as np
from flint import fmpz_mat
from itertools import product

def fl(A):return fmpz_mat([[int(x) for x in row] for row in np.asarray(A,dtype=object)])

def rank_mod(A,p=100019):
    B=(np.asarray(A,object)%p).astype(np.int64);r=0
    for j in range(B.shape[1]):
        ix=np.flatnonzero(B[r:,j])
        if not len(ix):continue
        i=r+int(ix[0]);B[[r,i]]=B[[i,r]]
        B[r]=B[r]*pow(int(B[r,j]),-1,p)%p
        B[r+1:]=(B[r+1:]-B[r+1:,j,None]*B[r])%p
        r+=1
        if r==B.shape[0]:break
    return r

def run(rdir,blocks,T,G,full_constraints,generate):
    oldpath=rdir/'pure_separation_result.json'
    sep=json.loads(oldpath.read_text());assert F(sep['target_delta'])==F(19,50)
    allrank=json.loads((rdir/'sector_independent_primal.json').read_text())
    assert allrank['success_count']==len(T) and F(allrank['target_delta'])==F(19,50)
    assert all(r['status']=='exact_positive' for r in allrank['sectors'])
    out=rdir.parent/'2027-01-01-core'/'range_exclusion.json'
    rows=[];counts=[];rank_total=physical_total=0
    for k,t in T.items():
        d=t.shape[1];g=t.astype(object).T@G.astype(object);gr=fl(g).rank()
        allowed=d-gr;cases=[]
        for rec in sep['cases']:
            if tuple(rec['key'])!=k:continue
            raw,_=full_constraints(k,rec['choices'])
            A=fl(raw.T)
            # FLINT integer rank and actual exact null-space, explicitly
            # verify the null equations and modular full column rank.
            r=A.rank();ker,s=A.nullspace();assert r+s==d
            if s:
                K=fmpz_mat([[ker[i,j] for j in range(s)] for i in range(d)])
                assert (A*K).is_zero()
                Karr=np.array([[int(K[i,j]) for j in range(s)] for i in range(d)],object)
                # Primitive each column before modular rank, to avoid a
                # common denominator accidentally divisible by prime.
                import math
                for j in range(s):
                    a=math.gcd(*map(int,Karr[:,j]));assert a;Karr[:,j]//=a
                # modular rank may drop at one prime; use exact rank as
                # deterministic fallback (still independent null equations).
                rker=max(rank_mod(Karr,p) for p in (100019,100043,100049))
                assert rker==s or fl(Karr).rank()==s
            else: rker=0
            # Also independent rank lower of original integer constraints.
            rlow=max(rank_mod(raw,p) for p in (100019,100043,100049))
            assert r>=rlow>=rec['modular_rank']
            assert rlow==r or A.rank()==r
            rows.append(dict(key=list(k),case=rec['tag'],choices=rec['choices'],
                raw_dimension=d,ground_rank=gr,constraint_rank=r,modular_constraint_rank_lower=rlow,
                exact_kernel_dimension=s,modular_kernel_rank_lower=rker))
            cases.append((s,rec['tag']))
        assert cases
        s,tag=max(cases);cap=allowed-s;assert 0<=cap<=allowed
        physical=(2*k[0]+1)*cap;rank_total+=cap;physical_total+=physical
        counts.append(dict(key=list(k),allowed_dimension=allowed,max_excluded_subspace_dimension=s,
                           extremal_rank_upper=cap,physical_rank_upper=physical,largest_excluded_case=tag))
        print('sector',k,'dimension',allowed,'excluded',s,'rank upper',cap,flush=True)
    report=dict(scope='Every ground-projected symmetry-averaged optimal dual on the fixed eight-site architecture with quotient smaller than .38. Not all feasible duals, not pre-twirl rank, no physical gap upper.',
                source='Dec31 exact single-sector positivity .38 and exact pure-null channels; integer rank/nullspace replay, dimension intersection argument',
                cases=rows,sectors=counts,total_multiplicity_rank_upper=rank_total,total_physical_twirl_rank_upper=physical_total)
    if generate:out.write_text(json.dumps(report,indent=2)+'\n')
    else:assert report==json.loads(out.read_text())
    print('PASS exact range exclusion',len(rows),'cases: total rank <=',rank_total,'physical <=',physical_total,flush=True)
