"""Exact raw-lift control on the actual 14-site near-threshold ring witnesses.

The invariant swap separator of PROJECTED_LIFT.md gives a lower bound on
ground trace of any raw lift. For raw ring states it is independently
compared with their actual ground trace. No near-optimal nonlift claim.
"""
import math,json,argparse,itertools
from pathlib import Path
from fractions import Fraction as F
import numpy as np
from flint import fmpq_mat
from projected_lift import ls_apply
from krylov_defect import make_model,maxabs,quad
from sewing_obstruction import fl

def trace_q(M):return sum(F(str(M[i,i]))for i in range(M.nrows()))
def run():
    d=Path(__file__).parent;src=json.loads((d/'krylov_defect.json').read_text())
    ids,lookup,H,_,_,v,orbit=make_model(14)
    V=[v];kns=[1,5,7,9]
    for f in src['factors'][:max(kns)-1]:
        assert maxabs(V[-1])*int(np.abs(H).sum(axis=1).max())<2**62
        x=H@V[-1];assert int(np.gcd.reduce(np.abs(x)))==f
        V.append(x//f)
    # Exact unnormalized ground columns in the spherical gauge of the ring.
    A0=np.array([[[0,2],[0,0]],[[-1,0],[0,1]],[[0,0],[-1,0]]],np.int64)
    A=np.eye(2,dtype=np.int64)[None]
    for _ in range(8):A=np.einsum('aij,bjk->abik',A,A0).reshape(-1,2,2)
    A=A.reshape(-1,4)
    LA=np.column_stack([ls_apply(8,61,21,A[:,i])for i in range(4)])
    assert not(A.T@LA).any()
    G=fmpq_mat(fl(A.T@A)).inv()
    pairs=list(itertools.combinations(range(7),2))
    def permuted(x,i,j):
        return x.reshape([3]*8+[4]).swapaxes(i,j).reshape(-1,4)
    Las=[permuted(A,i+1,j+1)-permuted(A,i,j)for i,j in pairs]
    assert all(not (A.T@a).any() for a in Las)
    left=ids//729;right=ids%729
    # Swapping any adjacent pair preserves M=0. Exact translation
    # eigenvectors have identical expectation of all translated swaps.
    swaps=[]
    for i in (4,5,6):
        p=3**(13-i);q=p//3
        x=ids//p%3;y=ids//q%3
        w=lookup[ids+(y-x)*p+(x-y)*q];assert (w>=0).all()
        swaps.append(w)
    results=[]
    for kn in kns:
        rec=next(x for x in src['results']if x['krylov_dimension']==kn);c=list(map(int,rec['coefficient']))
        vv=np.zeros(len(ids),object)
        for a,x in zip(c,V):vv+=a*x.astype(object)
        assert np.array_equal(vv[orbit],-vv)
        ev=[sum(map(int,vv*vv[w]))for w in swaps]
        assert ev[0]==ev[1]==ev[2]
        b=np.zeros((4,729),object);e=np.zeros((4,729),object)
        for i in range(4):
            np.add.at(b[i],right,vv*A[left,i].astype(object))
            np.add.at(e[i],right,vv*LA[left,i].astype(object))
        bf=fl(b);ef=fl(e)
        r=trace_q(G*fmpq_mat(bf*bf.transpose()))
        aa=trace_q(G*fmpq_mat(ef*ef.transpose()))
        cross=trace_q(G*fmpq_mat(ef*bf.transpose()))
        p=F(quad(src['H1'],c),6*14);assert p>0 and r>=0 and aa>=0
        bound=cross*cross/aa if aa else F(0)
        assert (aa or not cross) and r>=bound
        # Invariant L,P mean all these scalar contractions also apply
        # to the full SU(2)/reflection twirl. Raw L expectation is zero;
        # P L P=0, so compressed L response is -2*cross.
        # Entire 21 site-swap coboundary response span, optimized exactly
        # using its small rational Gram. All are SU(2) invariant.
        Es=[]
        for lam in Las:
            ei=np.zeros((4,729),object)
            for i in range(4):
                vals=lam[left,i];mask=vals!=0
                np.add.at(ei[i],right[mask],vv[mask]*vals[mask].astype(object))
            Es.append(fl(ei))
        C=[trace_q(G*fmpq_mat(e*bf.transpose()))for e in Es]
        K=[[None]*len(Es)for _ in Es]
        for i in range(len(Es)):
            for j in range(i+1):K[i][j]=K[j][i]=trace_q(G*fmpq_mat(Es[i]*Es[j].transpose()))
        def fm(K):return fmpq_mat([[str(x)for x in row]for row in K])
        ind=[]
        for i in range(len(Es)):
            ii=ind+[i];M=fm([[K[j][k]for k in ii]for j in ii])
            if M.det()>0:ind=ii
        if ind:
            KK=fm([[K[i][j]for j in ind]for i in ind]);cc=fm([[C[i]]for i in ind]);w=KK.inv()*cc
            # Check exact normal equations on the entire dependent span.
            for j in range(len(Es)):
                assert sum(K[j][i]*F(str(w[t,0]))for t,i in enumerate(ind))==C[j]
            opt=F(str((cc.transpose()*w)[0,0]))
            weights=[dict(pair=list(map(int,pairs[i])),coefficient=str(w[t,0]))for t,i in enumerate(ind)]
        else:opt=F(0);weights=[]
        assert bound<=opt<=r
        rr=dict(krylov_dimension=kn,endpoint_quotient=rec['exact_ratio'],
                actual_raw_ground_trace_over_P=str(r/p),decimal_actual=float(r/p),
                required_ground_trace_over_P_lower=str(bound/p),decimal_lower=float(bound/p),
                compressed_separator_response_over_P=str(-2*cross/p),
                compressed_response_squared_norm_over_P=str(aa/p),
                swap_space_rank=len(ind),swap_space_optimum_lower=str(opt/p),decimal_swap_space_optimum=float(opt/p),
                optimal_swap_coefficients=weights,
                scope='exact maximum lower bound in all 21 site-swap coboundary span plus single separator control; actual raw ring supplies lift; not a minimum over all raw lifts')
        results.append(rr)
        print('control',kn,'actual',rr['decimal_actual'],'lower',rr['decimal_lower'],'optimized',rr['decimal_swap_space_optimum'],'rank',rr['swap_space_rank'],flush=True)
    return dict(scope='Exact control of linear-lift obstruction on actual near-threshold ring witnesses. A positive lower bound is not a proof of nonliftability.',results=results)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--generate',action='store_true');a=p.parse_args()
    f=Path(__file__).with_suffix('.json');r=run()
    if a.generate:f.write_text(json.dumps(r,indent=2)+'\n')
    else:assert r==json.loads(f.read_text())
    print('PASS exact raw-lift controls',flush=True)
