"""Real rank-two mixed duals in a single total spin/reflection block.

For a weight matrix Z Z^T (two columns), cancellation of the complete local
spin-j correction means E_j^T Z Z^T O_j=0. In two-dimensional mixing space,
the two row spaces are orthogonal: either E/O is zero, or both are lines. Fix
the first split line to (1,0) by common O(2) gauge. Other split lines are
sampled at explicit rational directions. Each fixed configuration is a
linear kernel in vec(Z). The grid is finite, not a global rank-two proof.
"""
from itertools import product
from fractions import Fraction as F
import numpy as np, sympy as sy, math, json
from scipy.linalg import eigh, qr, null_space, solve_triangular, block_diag
from sympy.polys.matrices import DomainMatrix
from sympy import ZZ

# Lines have integer representatives; sign and nonzero scale are immaterial.
LINES=[(1,0),(0,1),(1,1),(1,-1),(1,2),(1,-2),(2,1),(2,-1)]
def reduce_cols(A,tol=1e-10):
    if not A.shape[1]:return np.zeros((A.shape[0],0))
    q,r,_=qr(A,mode='economic',pivoting=True)
    d=abs(np.diag(r))
    n=int(sum(d>tol*max(1.,d[0] if len(d) else 1.)))
    return q[:,:n]

def exact_projection(raw,v,scale=2**55):
    # Exact kernel repair with a full-rank modular minor, not an inverse
    # of the squared Gram condition number. Free coordinates are rounded,
    # pivot coordinates solved by fraction-free linear equations.
    C=np.asarray(raw,object)
    def pivs(B):
        A=(B%100019).astype(np.int64);r=0;ids=[]
        for j in range(A.shape[1]):
            hit=np.flatnonzero(A[r:,j])
            if not len(hit):continue
            i=r+int(hit[0]);A[[r,i]]=A[[i,r]]
            A[r]=A[r]*pow(int(A[r,j]),-1,100019)%100019
            A[r+1:]=(A[r+1:]-A[r+1:,j,None]*A[r])%100019
            r+=1;ids.append(j)
            if r==A.shape[0]:break
        return ids
    piv=pivs(C);B=C[:,piv];r=len(piv)
    q=np.rint(v*scale).astype(np.int64).astype(object)
    if r:
        # Choose a well-conditioned row minor numerically, independently
        # check its modular rank, fall back to exact modular pivots.
        Bf=np.asarray(B,float);norms=np.linalg.norm(Bf,axis=0)
        _,_,pi=qr((Bf/norms).T,mode='economic',pivoting=True)
        rows=pi[:r].tolist()
        if len(pivs(B[rows,:].T))!=r:rows=pivs(B.T)
        assert len(rows)==r
        free=[i for i in range(len(q)) if i not in rows]
        K=sy.Matrix(B[rows,:].T.tolist())
        rhs=sy.Matrix((-(B[free,:].T@q[free])).tolist())
        num,den=DomainMatrix.from_Matrix(K).convert_to(ZZ).solve_den(DomainMatrix.from_Matrix(rhs).convert_to(ZZ))
        a=np.array(list(num.to_Matrix()),object);d=int(den)
        z=q*d;z[rows]=a
    else:z=q
    assert not(C.T@z).any()
    g=math.gcd(*map(int,z));assert g
    return z//g

def choices_for(blocks,k):
    J,_=k
    js=[j for j in range(8) if abs(j-1)<=J<=j+1]
    poss=[('E','O','S') if all(blocks[j][s]['mults'][0].shape[1] for s in ('E','O')) else ('Z',) for j in js]
    for states in product(*poss):
        split=[i for i,s in enumerate(states) if s=='S']
        # No split is just two vectors in the same pure kernel. Pure
        # full-subspace enumeration already supplies the optimal control.
        if not split:continue
        for other in product(LINES,repeat=len(split)-1):
            angles=dict(zip(split,[(1,0),*other]))
            yield [[j,s,list(angles[i]) if i in angles else []] for i,(j,s) in enumerate(zip(js,states))]

def scan_rank_two(rdir,blocks,T,M0,den0,delta,factors,metric,G,lefts,rights,generate,nonaligned=False):
    out=rdir/('rank_two_nonaligned_dual.json' if nonaligned else 'rank_two_single_sector_dual.json')
    cache={}
    def constraints(k,ch,want_raw=False):
        t=T[k];d=t.shape[1];n=np.sum(t*t,axis=0,dtype=np.int64).astype(float)
        if k not in cache:
            gg=t.astype(object).T@G.astype(object)
            gn=reduce_cols(np.asarray(gg,float)/np.sqrt(n[:,None]))
            cache[k]={'ground':(gg,gn)}
        def get(j,s):
            if (j,s) not in cache[k]:
                raw,num=factors(k,j,s)
                cache[k][j,s]=(raw,reduce_cols(num))
            return cache[k][j,s][0 if want_raw else 1]
        g=cache[k]['ground'][0 if want_raw else 1]
        zeros=lambda a:np.zeros_like(a)
        pair=lambda a,b:np.concatenate([a,b],axis=0)
        both=lambda a:[pair(a,zeros(a)),pair(zeros(a),a)]
        C=both(g)
        for j,s,angle in ch:
            if s=='Z':continue
            if s in ('E','O'):C+=both(get(j,s));continue
            a,b=angle;norm=1 if want_raw else math.hypot(a,b)
            ae,ao=get(j,'E'),get(j,'O')
            # E rows parallel (a,b), O rows parallel (-b,a).
            u,v=(-b,a) if want_raw else (-b/norm,a/norm)
            p,q=(a,b) if want_raw else (a/norm,b/norm)
            C.extend([pair(u*ae,v*ae),pair(p*ao,q*ao)])
        return np.concatenate(C,axis=1)
    if generate and nonaligned:
        scan=json.loads((rdir/'rank_two_single_numeric_scan.json').read_text())
        candidates=[x for x in scan['cases'] if x['status']=='proposal' and any(s=='S' and angle[0]*angle[1]!=0 for _,s,angle in x['choices'])]
        candidates.sort(key=lambda x:x['delta_upper_numeric'])
        chosen=[candidates[0]]
        for x in candidates[1:]:
            if abs(x['delta_upper_numeric']-chosen[0]['delta_upper_numeric'])>1e-6:
                chosen.append(x);break
        specs=[];errors=[];cases=chosen
        for row in chosen:
            k=tuple(row['key']);ch=row['choices'];d=T[k].shape[1];n,P,Q,B=metric(k)
            C=constraints(k,ch);N=null_space(C.T,rcond=1e-11)
            Aq=N.T@block_diag(Q,Q)@N;Bq=N.T@block_diag(B,B)@N
            L=np.linalg.cholesky((Aq+Aq.T)/2);V=solve_triangular(L,Bq,lower=True);V=solve_triangular(L,V.T,lower=True).T
            ev,U=eigh((V+V.T)/2,subset_by_index=[len(V)-1,len(V)-1])
            vec=N@solve_triangular(L.T,U[:,0],lower=False);vec/=np.linalg.norm(vec)
            val=float(delta)+1/float(ev[0])
            x=exact_projection(constraints(k,ch,True),vec/np.tile(np.sqrt(n.astype(float)),2))
            specs.append(dict(key=list(k),choices=ch,v1=list(map(str,x[:d])),v2=list(map(str,x[d:])),delta_upper_numeric=val))
    elif generate:
        cases=[];top={}

        for k in T:
            d=T[k].shape[1];n,P,Q,B=metric(k)
            Q2=block_diag(Q,Q);B2=block_diag(B,B)
            best=[];ct=0
            for ch in choices_for(blocks,k):
                C=constraints(k,ch)
                N=null_space(C.T,rcond=1e-11);ct+=1
                case=dict(key=list(k),choices=ch,null_dimension=N.shape[1])
                if not N.shape[1]:
                    cases.append(dict(case,status='numerically_empty'));continue
                Aq=N.T@Q2@N;Bq=N.T@B2@N
                try:L=np.linalg.cholesky((Aq+Aq.T)/2)
                except np.linalg.LinAlgError:
                    cases.append(dict(case,status='numeric_cholesky_fail'));continue
                V=solve_triangular(L,Bq,lower=True);V=solve_triangular(L,V.T,lower=True).T
                ev,U=eigh((V+V.T)/2,subset_by_index=[len(V)-1,len(V)-1])
                if ev[0]<=1e-15:
                    cases.append(dict(case,status='no_positive_weight'));continue
                val=1/float(ev[0]);v=N@solve_triangular(L.T,U[:,0],lower=False);v/=np.linalg.norm(v)
                val+=float(delta);cases.append(dict(case,status='proposal',delta_upper_numeric=val))
                best.append((val,k,ch,v/np.tile(np.sqrt(n.astype(float)),2)))
            best.sort(key=lambda x:x[0])
            print('rank-two sector',k,'cases',ct,'best',best[0][0] if best else None,flush=True)
            if best:top[k]=best[:3]
        ranking=sorted([x for row in top.values() for x in row],key=lambda x:x[0]);assert ranking
        (rdir/'rank_two_single_numeric_scan.json').write_text(json.dumps(dict(lines=LINES,cases=cases,numeric_best=[dict(value=v,key=list(k),choices=ch) for v,k,ch,_ in ranking[:25]]),indent=2)+'\n')
        specs=[];errors=[]
        # Use the best 3 independent sector choices plus best 3 overall
        # (duplicates removed). Avoid exactifying all numerically identical grids.
        selected=ranking[:3]+[row[0] for _,row in sorted(top.items(),key=lambda kv:kv[1][0][0])[:3]]
        seen=set()
        for val,k,ch,v in selected:
            key=(k,json.dumps(ch))
            if key in seen:continue
            seen.add(key)
            try:x=exact_projection(constraints(k,ch,True),v)
            except (AssertionError,ValueError,ZeroDivisionError) as e:
                errors.append(dict(key=list(k),choices=ch,proposal=val,error=type(e).__name__))
                print('rank-two exact projection rejected',k,val,type(e).__name__,flush=True);continue
            d=T[k].shape[1]
            specs.append(dict(key=list(k),choices=ch,v1=list(map(str,x[:d])),v2=list(map(str,x[d:])),delta_upper_numeric=val))
        assert specs
    else:
        prev=json.loads(out.read_text());cases=prev['cases'];specs=prev['specs'];errors=prev['projection_rejections']
    rec=[]
    for sp in specs:
        k=tuple(sp['key']);J,_=k;ch=sp['choices'];t=T[k]
        Z=np.array([list(map(int,sp['v1'])),list(map(int,sp['v2']))],object).T
        x=np.concatenate([Z[:,0],Z[:,1]])
        assert not(x@constraints(k,ch,True)).any()
        w=t.astype(object)@Z
        assert not(w.T@G.astype(object)).any()
        assert {int(j) for j,_,_ in ch}=={j for j in range(8) if abs(j-1)<=J<=j+1}
        # For each magnetic component, exact cancellation of all E-O
        # entries separately. Include BOTH endpoints so no reflection or
        # floating Clebsch ratios are needed for witness validation.
        checks=0
        for j,s,_ in ch:
            ee,oo=blocks[j]['E']['mults'],blocks[j]['O']['mults']
            if not (ee[0].shape[1] and oo[0].shape[1]):continue
            for m in ee:
                for ix in (lefts,rights):
                    a=w.T@ee[m][ix,:].astype(object)
                    b=w.T@oo[m][ix,:].astype(object)
                    assert not(a.T@b).any();checks+=a.shape[1]*b.shape[1]
        n,P,Q,B=metric(k)
        norm=int(sum(Z[:,i]@(n.astype(object)*Z[:,i]) for i in range(2)))
        ray=F(int(sum(Z[:,i]@M0[k]@Z[:,i] for i in range(2))),den0*norm)
        weight=F(int(sum(Z[:,i]@P@Z[:,i] for i in range(2))),12*norm)
        assert norm>0 and weight>0
        exact=delta+ray/weight
        Gram=Z.T@Z
        rank=2 if int(Gram[0,0]*Gram[1,1]-Gram[0,1]*Gram[1,0])>0 else 1
        rec.append(dict(key=list(k),choices=ch,rank=rank,exact_delta_upper=str(exact),decimal=float(exact),
                        normalized_weight=str(weight),normalized_rayleigh=str(ray),norm2=str(norm),exact_zero_entries=checks))
        print('PASS exact rank-two single-sector dual',k,'rank',rank,'delta upper',float(exact),flush=True)
    report=dict(scope='real PSD density of rank at most two within one fixed global spin and reflection sector; finite rational line grid, not global rank-two optimum',lines=[list(x) for x in LINES],cases=cases,specs=specs,projection_rejections=errors,exact_witnesses=rec)
    if generate:out.write_text(json.dumps(report,indent=2)+'\n')
    else:assert report==prev
    print('PASS rank-two finite-line-grid exact witness subset',flush=True)
