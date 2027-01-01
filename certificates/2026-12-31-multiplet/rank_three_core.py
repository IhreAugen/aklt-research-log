"""Three distinct real rays on the ring-indicated core J0+, J1-, J2+.

In a local j channel with three nonzero rank-one responses, obtain E and O
factor matrices with three columns weighted by the magnetic scalar (put all
weights on one side). E O^T=0 implies rank(E)+rank(O)<=3, so at least one
side has rank one. Nonzero factors on that side are proportional. Fixed
rational proportions make the relations linear in the three rays.
For the selected core, j=1 is the only three-way channel; j=2 has two rays;
j=0 and j=3 one each. The search focuses on all-three j1 cancellation,
with finite ratios 1/2,1,2 and exact reconstruction afterwards.
"""
from itertools import product
from fractions import Fraction as F
import numpy as np,json,math
from scipy.linalg import eigh,null_space,solve_triangular,block_diag
from rank_two_dual import exact_projection,reduce_cols
KEYS=[(0,1),(1,-1),(2,1)]
GRID=[F(1,2),F(1),F(2)]

def rank_three_core(rdir,blocks,T,M0,den0,delta,metric,G,lefts,rights,generate,necessary=False):
    prefix='necessary_rank_three' if necessary else 'rank_three_core'
    out=rdir/(prefix+'.json');keys=[(1,-1),(1,1),(2,1)] if necessary else KEYS
    d=[T[k].shape[1] for k in keys]
    mt=[metric(k) for k in keys];n=[x[0] for x in mt]
    Q=block_diag(*[x[2] for x in mt]);B=block_diag(*[x[3] for x in mt])
    dim=sum(d);chan={}
    def prop(A,B):
        idx=np.flatnonzero(B)
        if not len(idx):assert not A.any();return F(0)
        i=int(idx[0]);r=F(int(A.flat[i]),int(B.flat[i]));assert np.array_equal(A*r.denominator,B*r.numerator);return r
    for j,fac in blocks.items():
        if not all(fac[s]['mults'][0].shape[1] for s in ('E','O')):continue
        inv={}
        for s in ('E','O'):
            _,R=np.linalg.qr(fac[s]['mults'][0].astype(float));inv[s]=np.linalg.inv(R)
        acts={}
        for i,k in enumerate(keys):
            J,eps=k
            if not(abs(j-1)<=J<=j+1):continue
            t=T[k].astype(object);raw={}
            for s in ('E','O'):
                raw[s]={}
                for m,U in fac[s]['mults'].items():
                    A=t.T@U[lefts,:].astype(object);R=t.T@U[rights,:].astype(object)
                    assert np.array_equal(R,eps*(1 if s=='E' else -1)*A)
                    raw[s][m]=A
            if not all(any(A.any() for A in raw[s].values()) for s in ('E','O')):continue
            m0=next(m for m in raw['E'] if raw['E'][m].any() and raw['O'][m].any())
            E,O=raw['E'][m0],raw['O'][m0];c=F(0)
            for m in raw['E']:
                a=prop(raw['E'][m],E);b=prop(raw['O'][m],O);assert a==b
                nu=fac['E']['norm_multiplier'] if m else 1;c+=a*b/nu
            assert c>0
            num={s:np.asarray(A,float)@inv[s]/np.sqrt(n[i][:,None]) for s,A in [('E',E),('O',O)]}
            acts[i]=dict(raw=dict(E=E,O=O),num=num,scale=c)
        if acts:chan[j]=acts
    assert {j:list(a) for j,a in chan.items()}==({0:[0,1],1:[0,1,2],2:[0,1,2],3:[2]} if necessary else {0:[1],1:[0,1,2],2:[1,2],3:[2]})
    def constraint(ch,raw=False):
        mode='raw' if raw else 'num';dtype=object if raw else float
        C=[]
        def cat(parts):
            m=next(x.shape[1] for x in parts.values())
            return np.concatenate([parts.get(i,np.zeros((d[i],m),dtype)) for i in range(3)],axis=0)
        def normcol(A):
            if raw:return A
            norms=np.linalg.norm(A,axis=0);good=norms>1e-13
            return A[:,good]/norms[good]
        for i,k in enumerate(keys):
            a=T[k].astype(object).T@G.astype(object)
            if not raw:a=reduce_cols(np.asarray(a,float)/np.sqrt(n[i][:,None]))
            C.append(cat({i:a}))
        for j,typ,dat in ch:
            a=chan[j]
            if typ=='Z':
                for i,s in dat:C.append(cat({i:a[i][mode][s]}))
            elif typ=='P':
                i,k,r0=dat;r=F(r0);s=a[i]['scale']/a[k]['scale']/r
                if raw:
                    C.append(cat({i:-r.numerator*a[i][mode]['E'],k:r.denominator*a[k][mode]['E']}))
                    C.append(cat({i:s.numerator*a[i][mode]['O'],k:s.denominator*a[k][mode]['O']}))
                else:
                    C.append(cat({i:-float(r)*a[i][mode]['E'],k:a[k][mode]['E']}))
                    C.append(cat({i:float(s)*a[i][mode]['O'],k:a[k][mode]['O']}))
            else:
                side,aa,bb=dat;other='O' if side=='E' else 'E';rat=[F(1),F(aa),F(bb)]
                for k in (1,2):
                    r=rat[k]
                    if raw:C.append(cat({0:-r.numerator*a[0][mode][side],k:r.denominator*a[k][mode][side]}))
                    else:C.append(cat({0:-float(r)*a[0][mode][side],k:a[k][mode][side]}))
                weights=[a[i]['scale']*rat[i] for i in range(3)]
                m=math.lcm(*[w.denominator for w in weights]) if raw else 1
                C.append(cat({i:(int(m*w) if raw else float(w))*a[i][mode][other] for i,w in enumerate(weights)}))
        return np.concatenate(C,axis=1) if raw else np.concatenate([normcol(x) for x in C],axis=1)
    def choices():
        if necessary:
            # Fixed finite panel: vary j=1 proportionality, hold j=2 equal,
            # test both zero-factor and nonzero canceling j=0 possibilities.
            for side,aa,bb,side2,s3 in product(('E','O'),GRID,GRID,('E','O'),('E','O')):
                for s,t in product(('E','O'),repeat=2):
                    yield [[0,'Z',[[0,s],[1,t]]],[1,'T',[side,str(aa),str(bb)]],[2,'T',[side2,'1','1']],[3,'Z',[[2,s3]]]]
                for r,sg in product(GRID,(-1,1)):
                    yield [[0,'P',[0,1,str(r*sg)]],[1,'T',[side,str(aa),str(bb)]],[2,'T',[side2,'1','1']],[3,'Z',[[2,s3]]]]
            return
        for s0,s3,side,aa,bb in product(('E','O'),('E','O'),('E','O'),GRID,GRID):
            for s,t in product(('E','O'),repeat=2):
                yield [[0,'Z',[[1,s0]]],[1,'T',[side,str(aa),str(bb)]],[2,'Z',[[1,s],[2,t]]],[3,'Z',[[2,s3]]]]
            for a,z in product(GRID,(-1,1)):
                yield [[0,'Z',[[1,s0]]],[1,'T',[side,str(aa),str(bb)]],[2,'P',[1,2,str(a*z)]],[3,'Z',[[2,s3]]]]
    if necessary and not generate:
        scan=json.loads((rdir/(prefix+'_numeric_scan.json')).read_text())
        assert scan['keys']==[list(k) for k in keys]
        assert [r['choices'] for r in scan['cases']]==list(choices())
        vals=sorted(r['delta_upper_numeric'] for r in scan['cases'] if r['status']=='proposal')
        assert len(vals)==702 and abs(vals[0]-0.9710926143275611)<1e-12
        print('PASS necessary-core numeric scan inventory (not a positivity replay)',len(scan['cases']),len(vals),vals[0],flush=True)
        return
    if generate:
        cases=[];ranked=[]
        for ii,ch in enumerate(choices()):
            N=null_space(constraint(ch).T,rcond=1e-11)
            row=dict(choices=ch,null_dimension=N.shape[1])
            if not N.shape[1]:cases.append(dict(row,status='numerically_empty'));continue
            Aq=N.T@Q@N;Bq=N.T@B@N
            try:L=np.linalg.cholesky((Aq+Aq.T)/2)
            except np.linalg.LinAlgError:cases.append(dict(row,status='numeric_cholesky_fail'));continue
            V=solve_triangular(L,Bq,lower=True);V=solve_triangular(L,V.T,lower=True).T
            ev,U=eigh((V+V.T)/2,subset_by_index=[len(V)-1,len(V)-1])
            if ev[0]<=1e-15:cases.append(dict(row,status='no_positive_weight'));continue
            val=float(delta)+1/float(ev[0]);vec=N@solve_triangular(L.T,U[:,0],lower=False);vec/=np.linalg.norm(vec)
            cases.append(dict(row,status='proposal',delta_upper_numeric=val))
            ranked.append((val,ch,vec/np.sqrt(np.concatenate(n).astype(float))))
        ranked.sort(key=lambda x:x[0])
        (rdir/(prefix+'_numeric_scan.json')).write_text(json.dumps(dict(keys=keys,cases=cases,best=[dict(value=v,choices=ch) for v,ch,_ in ranked[:8]]),indent=2)+'\n')
        print('rank-three core cases',len(cases),'nonempty',len(ranked),'best',ranked[0][0] if ranked else None,flush=True)
        # Necessary-core last scan deliberately remains numerical: the best proposal
        # is far from the ring cap, so no exact projection is claimed.
        if necessary:return
        specs=[];errors=[];seen=[]
        for val,ch,x in ranked:
            if any(abs(val-v)<1e-8 for v in seen):continue
            seen.append(val)
            try:z=exact_projection(constraint(ch,True),x)
            except (AssertionError,ValueError,ZeroDivisionError) as e:
                errors.append(dict(choices=ch,proposal=val,error=type(e).__name__));continue
            cols=np.split(z,np.cumsum(d)[:-1]);specs.append(dict(choices=ch,cols=[list(map(str,c)) for c in cols],delta_upper_numeric=val))
            if len(specs)==(1 if necessary else 2):break
    else:
        prev=json.loads(out.read_text());cases=prev['cases'];specs=prev['specs'];errors=prev['projection_rejections']
    rec=[]
    for row in specs:
        cols=[np.array(list(map(int,v)),object) for v in row['cols']]
        assert not(np.concatenate(cols)@constraint(row['choices'],True)).any()
        w=[T[k].astype(object)@v for k,v in zip(keys,cols)]
        assert all(not(x@G.astype(object)).any() for x in w)
        checks=0
        for j,fac in blocks.items():
            E,O=fac['E']['mults'],fac['O']['mults']
            if not(E[0].shape[1] and O[0].shape[1]):continue
            nu=fac['E']['norm_multiplier'] if j else 1
            for ix in (lefts,rights):
                D=np.zeros((E[0].shape[1],O[0].shape[1]),object)
                for m in E:
                    for x in w:D+=(nu if m==0 else 1)*np.outer(x@E[m][ix,:].astype(object),x@O[m][ix,:].astype(object))
                assert not D.any()
                checks+=D.size
        norm=int(sum(v@(a.astype(object)*v) for v,a in zip(cols,n)))
        ray=F(int(sum(v@M0[k]@v for k,v in zip(keys,cols))),den0*norm)
        weight=F(int(sum(v@x[1]@v for v,x in zip(cols,mt))),12*norm)
        assert norm>0 and weight>0
        upper=delta+ray/weight
        rec.append(dict(rank=sum(bool(v.any()) for v in cols),exact_delta_upper=str(upper),decimal=float(upper),normalized_weight=str(weight),normalized_rayleigh=str(ray),norm2=str(norm),exact_zero_entries=checks))
        print('PASS exact core rank-three witness',rec[-1]['rank'],float(upper),flush=True)
    report=dict(keys=[list(k) for k in keys],scope=('three indispensable sectors, one real ray per sector; j1 varies, fixed equal proportionality in j2, j0 two-ray/zero-factor cases, j3 pure zero; finite grid, not exhaustive' if necessary else 'three fixed ring-indicated sectors, one real ray per sector; j1 all-three proportionality fixed rational grid; not exhaustive rank-three'),grid=list(map(str,GRID)),cases=cases,specs=specs,projection_rejections=errors,exact_witnesses=rec)
    if generate:out.write_text(json.dumps(report,indent=2)+'\n')
    else:assert report==prev
    print('PASS rank-three core finite-grid investigation',len(rec),'exact candidates',flush=True)
