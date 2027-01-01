"""Exact Sylvester/Bareiss certificate on the complete defect Gram spaces.
The width-6 family cannot reach the fixed local-dual target .350124;
the exact width-7 Krylov construction can. This is a threshold within
spin-one, reflection-odd, momentum-pi AKLT local replacement tensors,
not a universal SDP or spectral-gap threshold.
"""
from pathlib import Path
from fractions import Fraction as F
import json,hashlib,argparse
from flint import fmpz_mat

def bareiss_positive(A):
    M=[list(map(int,row))for row in A];n=len(M);prev=1;pivots=[]
    assert all(len(row)==n for row in M) and all(M[i][j]==M[j][i]for i in range(n)for j in range(n))
    for k in range(n):
        piv=M[k][k]
        if piv<=0:return False,pivots+[piv]
        pivots.append(piv)
        for i in range(k+1,n):
            for j in range(i,n):
                x,r=divmod(piv*M[i][j]-M[i][k]*M[k][j],prev)
                assert r==0;M[i][j]=M[j][i]=x
        prev=piv
    return True,pivots

def run():
    root=Path(__file__).parent
    source=json.loads((root/'full_defect.json').read_text());kr=json.loads((root/'krylov_defect.json').read_text())
    assert max(x['width']for x in source['results'])>=6
    target=F(350124,10**6);assert target==F(87531,250000)
    rows=[]
    for r in source['results']:
        l=r['width'];A=r['exact_A'];B=r['exact_B'];n=len(A)
        M=[[int(a)*target.denominator-int(b)*target.numerator for a,b in zip(x,y)]for x,y in zip(A,B)]
        yes,piv=bareiss_positive(M);assert yes and len(piv)==n
        # Independent leading determinant checks, exact FLINT (not a
        # numerical Cholesky tolerance). Bareiss pivots are determinants.
        for k,d in enumerate(piv,1):assert int(fmpz_mat([u[:k]for u in M[:k]]).det())==d
        rows.append(dict(width=l,dimension=n,target=str(target),positive=True,
                         pivot_sha256=hashlib.sha256(('\n'.join(map(str,piv))+'\n').encode()).hexdigest(),
                         leading_minor_decimal_digits=[len(str(x))for x in piv]))
        print('PASS exact all-defect exclusion width',l,'dimension',n,flush=True)
    q=next(x for x in kr['results']if x['krylov_dimension']==7)
    assert F(q['exact_ratio'])<target
    return dict(fixed_target=str(target),full_defect_positive_pencils=rows,
                width7_exact_witness_ratio=q['exact_ratio'],minimum_width=7,
                scope='N=14, exact spin 1, reflection odd, momentum pi, single block replacement tensor ansatz. Width6 spans all such tensors and all narrower padded tensors. Width7 Krylov is a local operator of support <=7 because each commutator extends by at most one site. Not the minimum rank or support of unrestricted SDP duals.')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--generate',action='store_true');a=p.parse_args()
    f=Path(__file__).with_suffix('.json');r=run()
    if a.generate:f.write_text(json.dumps(r,indent=2)+'\n')
    else:assert r==json.loads(f.read_text())
    print('PASS exact minimal defect width 7 in specified family')
