"""Post-hoc diagnostic: higher inverse-upper envelopes on the frozen second-model data."""
from exact_inverse_envelope import *
def replay():
    frozen=json.loads((HERE/'rational_subspaces.json').read_text());out=[]
    for pair,orig,cand in inputs():
        M0,d0=ex.assemble(cand['words'],list(map(F,orig['coefficients'])))
        M1,d1=ex.assemble(cand['words'],list(map(F,cand['coefficients'])))
        cert=next(r for r in frozen if r['pair']==pair);rows=[]
        for label,ii in sectors():
            Q0=matrix(M0,d0,ii);Q1=matrix(M1,d1,ii)
            r=next(x for x in cert['sectors'] if x['label']==label)
            V,W=basis(r['low_vectors'],r['pivot']);assert V.rows==W.rows==len(ii) and V.cols+W.cols==len(ii)
            if V.cols:assert strict(V.T*V)
            a,b=sp.Rational(r['a']),sp.Rational(r['b'])
            if W.cols:
                H0=W.T*Q0*W;H1=W.T*Q1*W
                assert a>0 and b>=a and strict(H0) and strict(H1-a*H0) and strict(b*H0-H1)
            if not V.cols: rows.append(dict(label=label,positivity=[True]*5));continue
            L=V.T*Q1*V
            if not W.cols: rows.append(dict(label=label,positivity=[strict(L)]*5));continue
            R=W.T*Q1*V;I0=H0.inv(method='DM');Z=I0*R;assert H0*Z==R
            # B_j = R^T H0^-1/2 T^j H0^-1/2 R; recurrence Z_j = H0^-1/2 T^j H0^-1/2 R.
            Zj=Z;B=[];ps=[]
            for j in range(5):
                Bj=R.T*Zj;assert Bj==Bj.T;B.append(Bj)
                upper=sum(B[:-1],sp.zeros(V.cols))/b+Bj/a
                ps.append(strict(L-upper))
                Znext=Zj-I0*H1*Zj/b
                assert H0*(Zj-Znext)==H1*Zj/b
                Zj=Znext
            rows.append(dict(label=label,positivity=ps))
        counts=[all(x['positivity'][m] for x in rows) for m in range(5)]
        # Confirm monotone positivity (nonpositivity may resolve at later m).
        assert all(not counts[i] or counts[i+1] for i in range(4))
        out.append(dict(pair=pair,pass_m_0_to_4=counts,sectors=rows))
        print(pair,counts,flush=True)
    (HERE/'higher_envelope.json').write_text(json.dumps(out,indent=2)+'\n')
    print('counts by order 0..4',[sum(x['pass_m_0_to_4'][m] for x in out) for m in range(5)])
if __name__=='__main__': replay()
