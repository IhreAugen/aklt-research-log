"""Two real pure rays in different global spin/reflection sectors.

Multiplicity-free SU(2) coupling gives a rational scalar times one E-O outer
product in each shared local spin channel. Cancellation of two nonzero
outer products forces the two E factors proportional and the O factors
oppositely proportional. For fixed rational proportionality t, exact
constraints are linear in the two rays. Finite grid is a search only.
"""
from itertools import product,combinations
from fractions import Fraction as F
import numpy as np, math,json
from scipy.linalg import eigh,null_space,solve_triangular,block_diag
from rank_two_dual import exact_projection,reduce_cols
POS=[F(1,4),F(1,2),F(1),F(2),F(4)]

def scan_cross_rank_two(rdir,blocks,T,M0,den0,delta,metric,G,lefts,rights,generate):
    out=rdir/'rank_two_cross_sector_dual.json'
    chan_cache={}; qrs={}; metric_cache={}
    for j,fac in blocks.items():
        for s,b in fac.items():
            U=b['mults'][0]
            if U.shape[1]:
                _,R=np.linalg.qr(U.astype(float),mode='reduced')
                qrs[j,s]=np.linalg.inv(R)
    def proportional(A,B):
        ii=np.flatnonzero(B)
        if not len(ii):assert not A.any();return F(0)
        q=F(int(A.flat[int(ii[0])]),int(B.flat[int(ii[0])]))
        assert np.array_equal(A*q.denominator,B*q.numerator)
        return q
    def channel(k,j):
        if (k,j) in chan_cache:return chan_cache[k,j]
        if not(abs(j-1)<=k[0]<=j+1):
            chan_cache[k,j]=None;return None
        t=T[k].astype(object);n=np.sum(T[k]*T[k],axis=0,dtype=np.int64).astype(float)
        mats={}
        for s,b in blocks[j].items():
            mats[s]={}
            for m,U in b['mults'].items():
                A=t.T@U[lefts,:].astype(object);R=t.T@U[rights,:].astype(object)
                assert np.array_equal(R,k[1]*(1 if s=='E' else -1)*A)
                mats[s][m]=A
        if not all(any(A.any() for A in mats[s].values()) for s in ('E','O')):
            chan_cache[k,j]=None;return None
        m0=next(m for m in mats['E'] if mats['E'][m].any() and mats['O'][m].any())
        E,O=mats['E'][m0],mats['O'][m0]
        c=F(0);rat=[]
        for m in mats['E']:
            a=proportional(mats['E'][m],E);b=proportional(mats['O'][m],O)
            assert a==b,(k,j,m,a,b)
            nu=blocks[j]['E']['norm_multiplier'] if m else 1
            assert nu>0
            c+=a*b/nu;rat.append([m,str(a),nu])
        assert c>0
        num={s:np.asarray(A,float)@qrs[j,s]/np.sqrt(n[:,None]) for s,A in [('E',E),('O',O)]}
        cdata=dict(raw={'E':E,'O':O},num=num,scale=c,reference=m0,ratios=rat)
        chan_cache[k,j]=cdata;return cdata
    def met(k):
        if k not in metric_cache:metric_cache[k]=metric(k)
        return metric_cache[k]
    def configurations(k,l):
        js=sorted(set([j for j in range(8) if channel(k,j) is not None or channel(l,j) is not None]))
        poss=[]
        for j in js:
            p,q=channel(k,j),channel(l,j)
            if p is not None and q is not None:poss.append(['EE','EO','OE','OO','S'])
            elif p is not None:poss.append(['E-','O-'])
            else:poss.append(['-E','-O'])
        for sts in product(*poss):
            spl=[i for i,s in enumerate(sts) if s=='S']
            if not spl:continue
            for a in product(POS,repeat=1):
                for other in product([t*z for t in POS for z in (1,-1)],repeat=len(spl)-1):
                    ratios=dict(zip(spl,(*a,*other)))
                    yield [[j,s,str(ratios[i]) if i in ratios else None] for i,(j,s) in enumerate(zip(js,sts))]
    def constraint(k,l,cfg,raw=False):
        dk,dl=T[k].shape[1],T[l].shape[1]
        dtype=object if raw else float;tag='raw' if raw else 'num'
        def pair(A,B):return np.concatenate([A,B],axis=0)
        def nrm(A):
            if raw:return A
            z=np.linalg.norm(A,axis=0);good=z>1e-13
            return A[:,good]/z[good]
        def side(k,s):
            t=T[k].astype(object);g=t.T@G.astype(object)
            return g if raw else reduce_cols(np.asarray(g,float)/np.sqrt(met(k)[0][:,None]))
        a,b=side(k,0),side(l,1);C=[pair(a,np.zeros((dl,a.shape[1]),dtype)),pair(np.zeros((dk,b.shape[1]),dtype),b)]
        for j,s,tstr in cfg:
            p,q=channel(k,j),channel(l,j)
            if s!='S':
                if s[0]!='-':
                    A=p[tag][s[0]];C.append(pair(A,np.zeros((dl,A.shape[1]),dtype)))
                if s[1]!='-':
                    A=q[tag][s[1]];C.append(pair(np.zeros((dk,A.shape[1]),dtype),A))
                continue
            r=F(tstr);rr=p['scale']/q['scale']/r
            if raw:
                C.append(pair(-r.numerator*p[tag]['E'],r.denominator*q[tag]['E']))
                C.append(pair(rr.numerator*p[tag]['O'],rr.denominator*q[tag]['O']))
            else:
                C.append(pair(-float(r)*p[tag]['E'],q[tag]['E']))
                C.append(pair(float(rr)*p[tag]['O'],q[tag]['O']))
        return np.concatenate(C,axis=1) if raw else np.concatenate([nrm(z) for z in C],axis=1)
    if generate and (rdir/'rank_two_cross_numeric_scan.json').exists():
        scan=json.loads((rdir/'rank_two_cross_numeric_scan.json').read_text());cases=scan['cases']
        rows=sorted([z for z in cases if z['status']=='proposal'],key=lambda z:z['delta_upper_numeric'])
        assert rows
        chosen=rows[:2];covered={tuple(map(tuple,z['keys'])) for z in chosen}
        for z in rows:
            p=tuple(map(tuple,z['keys']))
            if p not in covered:chosen.append(z);covered.add(p)
            if len(covered)==3:break
        specs=[];errors=[]
        for row in chosen:
            k,l=map(tuple,row['keys']);ch=row['choices'];nk,Pk,Qk,Bk=met(k);nl,Pl,Ql,Bl=met(l)
            N=null_space(constraint(k,l,ch).T,rcond=1e-11)
            A=N.T@block_diag(Qk,Ql)@N;B=N.T@block_diag(Bk,Bl)@N
            L=np.linalg.cholesky((A+A.T)/2);V=solve_triangular(L,B,lower=True);V=solve_triangular(L,V.T,lower=True).T
            ev,U=eigh((V+V.T)/2,subset_by_index=[len(V)-1,len(V)-1])
            val=float(delta)+1/float(ev[0]);assert abs(val-row['delta_upper_numeric'])<1e-7
            vec=N@solve_triangular(L.T,U[:,0],lower=False);vec/=np.linalg.norm(vec)
            try:z=exact_projection(constraint(k,l,ch,True),vec/np.sqrt(np.r_[nk,nl].astype(float)))
            except (AssertionError,ValueError,ZeroDivisionError) as e:
                errors.append(dict(keys=row['keys'],choices=ch,proposal=val,error=type(e).__name__));continue
            d=T[k].shape[1]
            specs.append(dict(keys=row['keys'],choices=ch,v1=list(map(str,z[:d])),v2=list(map(str,z[d:])),delta_upper_numeric=val))
            print('cross exact projection prepared',k,l,val,flush=True)
        assert specs
    elif generate:
        cases=[];ranked=[]
        # Low-energy sectors first, plus the neighbouring J=3 controls.
        # All pairs are fixed before seeing results.
        keys=[k for k in T if k[0]<=2]
        for k,l in combinations(keys,2):
            nk,Pk,Qk,Bk=met(k);nl,Pl,Ql,Bl=met(l)
            Q2=block_diag(Qk,Ql);B2=block_diag(Bk,Bl);best=[];ct=0
            for ch in configurations(k,l):
                C=constraint(k,l,ch);N=null_space(C.T,rcond=1e-11);ct+=1
                row=dict(keys=[list(k),list(l)],choices=ch,null_dimension=N.shape[1])
                if not N.shape[1]:cases.append(dict(row,status='numerically_empty'));continue
                A=N.T@Q2@N;B=N.T@B2@N
                try:L=np.linalg.cholesky((A+A.T)/2)
                except np.linalg.LinAlgError:
                    cases.append(dict(row,status='numeric_cholesky_fail'));continue
                V=solve_triangular(L,B,lower=True);V=solve_triangular(L,V.T,lower=True).T
                ev,U=eigh((V+V.T)/2,subset_by_index=[len(V)-1,len(V)-1])
                if ev[0]<=1e-15:cases.append(dict(row,status='no_positive_weight'));continue
                val=float(delta)+1/float(ev[0]);vec=N@solve_triangular(L.T,U[:,0],lower=False);vec/=np.linalg.norm(vec)
                cases.append(dict(row,status='proposal',delta_upper_numeric=val))
                best.append((val,k,l,ch,vec/np.sqrt(np.r_[nk,nl].astype(float))))
            best.sort(key=lambda x:x[0]);ranked+=best[:3]
            print('cross rank-two sectors',k,l,'cases',ct,'best',best[0][0] if best else None,flush=True)
        ranked.sort(key=lambda x:x[0]);assert ranked
        (rdir/'rank_two_cross_numeric_scan.json').write_text(json.dumps(dict(grid=list(map(str,POS)),cases=cases,best=[dict(value=v,keys=[list(k),list(l)],choices=ch) for v,k,l,ch,_ in ranked[:20]]),indent=2)+'\n')
        specs=[];errors=[];pairs=set();seen=set()
        selected=ranked[:3]
        for row in ranked:
            tag=(row[1],row[2])
            if tag not in pairs:
                selected.append(row);pairs.add(tag)
            if len(pairs)>=3:break
        for v,k,l,cfg,x in selected:
            tag=(k,l,json.dumps(cfg))
            if tag in seen:continue
            seen.add(tag)
            try:z=exact_projection(constraint(k,l,cfg,True),x)
            except (AssertionError,ValueError,ZeroDivisionError) as e:
                errors.append(dict(keys=[list(k),list(l)],choices=cfg,proposal=v,error=type(e).__name__));continue
            d=T[k].shape[1]
            specs.append(dict(keys=[list(k),list(l)],choices=cfg,v1=list(map(str,z[:d])),v2=list(map(str,z[d:])),delta_upper_numeric=v))
        assert specs
    else:
        prev=json.loads(out.read_text());cases=prev['cases'];specs=prev['specs'];errors=prev['projection_rejections']
    rec=[]
    for sp in specs:
        k,l=map(tuple,sp['keys']);v1=np.array(list(map(int,sp['v1'])),object);v2=np.array(list(map(int,sp['v2'])),object);cfg=sp['choices']
        assert not(np.r_[v1,v2]@constraint(k,l,cfg,True)).any()
        w=[T[k].astype(object)@v1,T[l].astype(object)@v2];assert all(not(x@G.astype(object)).any() for x in w)
        # Independently sum the exact outer products over every magnetic
        # component at both endpoints. Multiply by common positive integer;
        # do not rely on the chosen reference or numeric normalization.
        checks=0
        for j in range(8):
            E,O=blocks[j]['E']['mults'],blocks[j]['O']['mults']
            if not(E[0].shape[1] and O[0].shape[1]):continue
            nu=blocks[j]['E']['norm_multiplier'] if j else 1
            for ix in (lefts,rights):
                D=np.zeros((E[0].shape[1],O[0].shape[1]),object)
                for m in E:
                    for x in w:
                        a=x@E[m][ix,:].astype(object);b=x@O[m][ix,:].astype(object)
                        D+=(nu if m==0 else 1)*np.outer(a,b)
                assert not D.any(),(j,k,l)
                checks+=D.size
        nk,Pk,_,_=met(k);nl,Pl,_,_=met(l)
        norm=int(v1@(nk.astype(object)*v1)+v2@(nl.astype(object)*v2))
        ray=F(int(v1@M0[k]@v1+v2@M0[l]@v2),den0*norm)
        weight=F(int(v1@Pk@v1+v2@Pl@v2),12*norm)
        assert norm>0 and weight>0
        exact=delta+ray/weight;rank=int(v1.any())+int(v2.any())
        rec.append(dict(keys=[list(k),list(l)],choices=cfg,rank=rank,exact_delta_upper=str(exact),decimal=float(exact),
                        normalized_weight=str(weight),normalized_rayleigh=str(ray),norm2=str(norm),exact_zero_entries=checks))
        print('PASS exact cross-sector rank-two dual',k,l,'rank',rank,'upper',float(exact),flush=True)
    report=dict(scope='two real pure rays from different total spin/reflection sectors with exact full correction cancellation; finite proportionality grid; J<=2 sector pairs only',positive_grid=list(map(str,POS)),cases=cases,specs=specs,projection_rejections=errors,exact_witnesses=rec)
    if generate:out.write_text(json.dumps(report,indent=2)+'\n')
    else:assert report==prev
    print('PASS rank-two cross-sector exact witness subset',flush=True)
