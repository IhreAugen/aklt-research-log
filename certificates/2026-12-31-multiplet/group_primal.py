"""Common-coefficient certificates on proper unions of global sectors.

A positive restriction of q(delta) to a group excludes all exact duals
supported inside that group, for any ranks. Unlike independent-sector
certificates, these share every local coefficient on their group. Omitting
one sector (or a connected set) diagnoses which blocks are necessary for
the full-window mixed obstruction. Controls include the mathematically
infeasible full group. No claim about global positivity from proper groups.
"""
from fractions import Fraction as F
import numpy as np, math, json
from scipy.linalg import qr,eigh
from scipy.optimize import minimize
from itertools import combinations

TARGET=F(351,1000)

def group_primal(rdir,blocks,T,M0,den0,delta,metric,lefts,rights,generate,paircover=False,triplecover=False,massmode=False,supportrefine=False,energymode=False,corerefine=False,newtoncore=False,eliminatecore=False,certifycore=False,completecore=False,fourcore=False,completefour=False,j3minus=False,masswarm=False,leafscan=None):
    prefix='leaf_scan_'+leafscan if leafscan else 'four_core_J3minus_mass' if masswarm else 'four_core_J3minus' if j3minus else 'four_completion' if completefour else 'four_core_J0plus' if fourcore else 'core_completion' if completecore else 'exclusive_core_certificate' if certifycore else 'exclusive_core' if eliminatecore else 'core_newton' if newtoncore else 'core_refine' if corerefine else 'energy_bound' if energymode else ('support_refine' if supportrefine else ('mass_bound' if massmode else ('triple_cover' if triplecover else ('pair_cover' if paircover else 'group_primal'))))
    data_dir=rdir.parent/'2027-01-01-core' if (newtoncore or eliminatecore or certifycore or completecore or fourcore or completefour or j3minus or leafscan) else rdir
    out=data_dir/(prefix+'.json');npz=data_dir/(prefix+'_factors.npz')
    old={} if generate else json.loads(out.read_text())
    target=F(87531,250000) if (corerefine or newtoncore or eliminatecore or certifycore or completecore or fourcore or completefour or j3minus or leafscan) else F(json.loads((rdir/'mass_bound.json').read_text())['target_delta']) if energymode else (F(1751,5000) if supportrefine else ((F(9,25) if generate else F(old['target_delta'])) if massmode else TARGET))
    arrays={} if generate else dict(np.load(npz,allow_pickle=False))
    keys=list(T);base={};chans={};local={};offset=0;whitemeta=[]
    for j,fac in blocks.items():
        if not all(fac[s]['mults'][0].shape[1] for s in ('E','O')):continue
        loc={}
        for s in ('E','O'):
            U=fac[s]['mults'][0];name=f'W{j}{s}'
            if generate:
                _,R=qr(U.astype(float),mode='economic')
                inv=np.linalg.inv(R);mx=float(np.max(np.abs(inv)))
                shift=max(8,min(62,58-math.ceil(math.log2(max(mx,1e-20)))))
                W=np.rint(inv*2**shift).astype(np.int64);arrays[name]=W
            else:
                shift=next(x['shift'] for x in old['whitening'] if x['j']==j and x['side']==s);W=arrays[name]
            assert W.dtype==np.int64 and W.shape==(U.shape[1],U.shape[1])
            loc[s]=(W.astype(object),shift)
            whitemeta.append(dict(j=j,side=s,shift=shift,dim=U.shape[1]))
        shape=(fac['E']['mults'][0].shape[1],fac['O']['mults'][0].shape[1]);length=shape[0]*shape[1]
        local[j]=dict(E=loc['E'],O=loc['O'],shape=shape,sl=slice(offset,offset+length));offset+=length
    def prop(A,B):
        ii=np.flatnonzero(B)
        if not len(ii):assert not A.any();return F(0)
        i=int(ii[0]);q=F(int(A.flat[i]),int(B.flat[i]));assert np.array_equal(A*q.denominator,B*q.numerator)
        return q
    for k in keys:
        J,eps=k;t=T[k].astype(object);n,P,Q,B=metric(k)
        base[k]=dict(n=n,P=P,Q=Q,B=B,A=Q-float(target-delta)*B)
        ch=[]
        for j,d in local.items():
            if not(abs(j-1)<=J<=j+1):continue
            raw={}
            for s in ('E','O'):
                raw[s]={}
                for m,U in blocks[j][s]['mults'].items():
                    A=t.T@U[lefts,:].astype(object);R=t.T@U[rights,:].astype(object)
                    assert np.array_equal(R,eps*(1 if s=='E' else -1)*A)
                    raw[s][m]=A
            if not all(any(A.any() for A in raw[s].values()) for s in ('E','O')):continue
            m0=next(m for m in raw['E'] if raw['E'][m].any() and raw['O'][m].any())
            E,O=raw['E'][m0],raw['O'][m0];c=F(0)
            for m in raw['E']:
                a=prop(raw['E'][m],E);b=prop(raw['O'][m],O);assert a==b
                nu=blocks[j]['E']['norm_multiplier'] if m else 1;c+=a*b/nu
            assert c>0
            F1=E@d['E'][0];F2=O@d['O'][0];s1=d['E'][1];s2=d['O'][1]
            A=np.asarray(F1,float)/float(2**s1)/np.sqrt(n[:,None].astype(float))
            Bp=np.asarray(F2,float)/float(2**s2)/np.sqrt(n[:,None].astype(float))
            ch.append(dict(j=j,reference=m0,multiplier=-2*c,E=F1,O=F2,Eraw=E,Oraw=O,A=A,B=Bp,sE=s1,sO=s2,shape=d['shape'],sl=d['sl']))
        chans[k]=ch
    def calc(k,x):
        H=base[k]['A'].copy()
        for ch in chans[k]:
            A,B=ch['A'],ch['B'];X=x[ch['sl']].reshape(ch['shape'])
            R=float(ch['multiplier'])*(A@X@B.T);H+=R+R.T
        return (H+H.T)/2
    def solve(group,seed,mu,limit):
        best=[-1e99,None];trace=[]
        def fun(x):
            grad=np.zeros(offset);f=0.;mn=1e99
            for k in group:
                H=calc(k,x);ev,U=eigh(H,check_finite=False)
                mn=min(mn,float(ev[0]));en=np.minimum(ev-mu,0.)
                if not en.any():continue
                N=(U*en)@U.T;f+=float(en@en)/2
                for ch in chans[k]:
                    g=2*float(ch['multiplier'])*(ch['A'].T@N@ch['B'])
                    grad[ch['sl']]+=g.reshape(-1)
            if mn>best[0]:best[:]=[mn,x.copy()]
            trace.append((mn,f,float(np.linalg.norm(grad))))
            return f,grad
        fun(seed)
        if best[0]>mu/2:return best,dict(iterations=0,evaluations=len(trace),message='seed positive',first=list(trace[0]),last=list(trace[-1]))
        opt=minimize(fun,seed,method='L-BFGS-B',jac=True,options={'maxiter':limit,'ftol':1e-19,'gtol':1e-12,'maxcor':20})
        return best,dict(iterations=int(opt.nit),evaluations=len(trace),message=str(opt.message),first=list(trace[0]),last=list(trace[-1]))
    def raw_q(k,xnum,shift):
        n=base[k]['n'];P=base[k]['P'];diff=target-delta;d0=math.lcm(den0,12*diff.denominator)
        q0=M0[k]*(d0//den0)-P*int(diff*F(d0,12))
        dens=[d0]+[2**(ch['sE']+ch['sO']+shift)*ch['multiplier'].denominator for ch in chans[k]]
        den=math.lcm(*dens);Qnum=q0*(den//d0)
        for ch in chans[k]:
            X=xnum[ch['sl']].reshape(ch['shape']).astype(object)
            R=ch['E']@X@ch['O'].T
            Qnum+=(R+R.T)*int(ch['multiplier']*F(den,2**(ch['sE']+ch['sO']+shift)))
        assert np.array_equal(Qnum,Qnum.T)
        return Qnum,den,n
    def exact_group(group,xnum,shift,tag):
        records=[]
        for k in group:
            J,eps=k;Qnum,den,n=raw_q(k,xnum,shift);dim=len(n)
            sh=np.array([(int(x).bit_length()-1)//2 for x in n]);km=int(max(sh));mult=np.array([2**(km-int(s)) for s in sh],object)
            scaled=Qnum*mult[:,None]*mult[None,:];d1=den*2**(2*km)
            shift0=F(1,10**11);cd=math.lcm(d1,shift0.denominator);S=scaled*(cd//d1)-np.eye(dim,dtype=object)*int(shift0*cd);sf=2**47
            name=tag+f'_J{J}R{eps:+d}'
            if generate:
                L=np.linalg.cholesky(np.asarray(S,float)/float(cd));fa=np.rint(L*sf).astype(np.int64);arrays[name]=fa
            else:fa=arrays[name]
            assert fa.dtype==np.int64 and fa.shape==(dim,dim)
            f=fa.astype(object);r=S*sf**2-(f@f.T)*cd
            err=F(max(int(a) for a in np.abs(r).sum(axis=1)),cd*sf**2);assert err<shift0,(tag,k,float(err))
            records.append(dict(key=list(k),exact_row_error=str(err),exact_scaled_margin=str(shift0-err)))
        return records
    if leafscan:
        import sys
        sys.path.insert(0,str(data_dir))
        from leaf_scan import run_leaf
        run_leaf(out,npz,old,arrays,keys,base,chans,offset,calc,exact_group,target,whitemeta,generate,leafscan)
        return
    if (completecore or completefour):
        import sys
        sys.path.insert(0,str(data_dir))
        from core_completion import run_completion
        run_completion(out,npz,old,arrays,keys,base,chans,offset,calc,exact_group,target,whitemeta,generate,four=completefour)
        return
    if certifycore:
        import sys
        sys.path.insert(0,str(data_dir))
        from exclusive_certify import run_certify
        run_certify(out,npz,old,arrays,base,chans,raw_q,exact_group,target,whitemeta,generate)
        return
    if (eliminatecore or fourcore or j3minus):
        import sys
        sys.path.insert(0,str(data_dir))
        from exclusive_eliminate import run_eliminated
        run_eliminated(out,npz,old,arrays,keys,base,chans,offset,raw_q,calc,exact_group,target,whitemeta,generate,four=fourcore,j3minus=j3minus,masswarm=masswarm)
        return
    if newtoncore:
        import sys
        sys.path.insert(0,str(data_dir))
        from core_newton import run_core
        run_core(out,npz,old,arrays,keys,base,chans,offset,calc,exact_group,target,whitemeta,generate)
        return
    if energymode:
        prior=json.loads((rdir/'mass_bound.json').read_text());ar=dict(np.load(rdir/'mass_bound_factors.npz',allow_pickle=False))
        assert all(np.array_equal(arrays[name],ar[name]) for name in arrays if name.startswith('W'))
        omit=tuple(prior['omitted_key']);xi=ar['mass_X'];sh=prior['coeff_shift']
        Qnum,den,n=raw_q(omit,xi,sh);P=base[omit]['P'];weight=base[omit]['B']
        q=np.asarray(Qnum,float)/float(den)/np.sqrt(n[:,None]*n[None,:])
        if generate:
            trials=[];chosen=None
            # First attempt an actual P-weight bound (no trace correction).
            # If the P-kernel obstructs it, test explicitly labeled hybrids.
            for eta in [F(0),F(1,10000),F(1,1000),F(1,100),F(1,10)]:
                W=weight+float(eta)*np.eye(len(n));hi=F(1,100)
                while hi<=F(4):
                    v=float(eigh(q+float(hi)*W,subset_by_index=[0,0],eigvals_only=True)[0])
                    if v>1e-7:break
                    hi*=2
                else:
                    trials.append(dict(eta=str(eta),status='no_positive_test'));continue
                lo=F(0)
                for _ in range(8):
                    mid=(lo+hi)/2;v=float(eigh(q+float(mid)*W,subset_by_index=[0,0],eigvals_only=True)[0])
                    if v>1e-7:hi=mid
                    else:lo=mid
                L=F(math.ceil(float(hi)*1000)+1,1000)
                v=float(eigh(q+float(L)*W,subset_by_index=[0,0],eigvals_only=True)[0])
                assert v>1e-7
                trials.append(dict(eta=str(eta),L=str(L),numeric_min=v,status='proposal'))
                chosen=(eta,L)
                if eta==0:break
            assert chosen is not None;eta,L=chosen
        else:trials=old['trials'];eta=F(old['eta']);L=F(old['L'])
        # Certify q_omitted + L(P+eta I) >= 0, using exact metric and P.
        d1=math.lcm(den,12*L.denominator,(L*eta).denominator)
        A=Qnum*(d1//den)+P*int(L*F(d1,12))+np.diag(n.astype(object))*int(L*eta*d1)
        ex=np.array([(int(x).bit_length()-1)//2 for x in n]);km=int(max(ex));mult=np.array([2**(km-int(v)) for v in ex],object)
        A=A*mult[:,None]*mult[None,:];dd=d1*2**(2*km);shift0=F(1,10**11);cd=math.lcm(dd,shift0.denominator)
        S=A*(cd//dd)-np.eye(len(n),dtype=object)*int(shift0*cd);sf=2**47
        if generate:
            f=np.rint(np.linalg.cholesky(np.asarray(S,float)/float(cd))*sf).astype(np.int64);arrays['L']=f
        else:f=arrays['L']
        fi=f.astype(object);R=S*sf**2-(fi@fi.T)*cd
        err=F(max(int(a) for a in np.abs(R).sum(axis=1)),cd*sf**2);assert err<shift0
        u=F(prior['assumed_dual_upper']);lower=(target-u)/L
        report=dict(target_delta=str(target),scope='paired with exact mass_bound complement certificate; q(2,+)+L(P+eta I)>0; for any dual upper<=U, [P-weight(2,+)+eta trace(2,+)]/total P-weight >= (target-U)/L',whitening=whitemeta,eta=str(eta),L=str(L),trials=trials,exact_scaled_margin=str(shift0-err),assumed_upper=str(u),required_weight_ratio=str(lower),decimal=float(lower))
        if generate:np.savez_compressed(npz,**arrays);out.write_text(json.dumps(report,indent=2)+'\n')
        else:assert report==old
        print('PASS exact sector endpoint-weight lower',float(lower),'eta',float(eta),'L',float(L),flush=True)
        return
    if supportrefine:
        labels=('group_primal','pair_cover','triple_cover')+(('support_refine',) if corerefine else ())
        priors=[json.loads((rdir/f'{x}.json').read_text()) for x in labels]
        assert all(F(x['target_delta'])>=target for x in priors)
        allprev=[r for p in priors for r in p['trials'] if r['status']=='exact_positive']
        known=[set(map(tuple,r['group'])) for r in allprev]
        independent=json.loads((rdir/'sector_independent_primal.json').read_text())
        assert F(independent['target_delta'])>=target and independent['success_count']==len(keys)
        family={k:{c['j'] for c in chans[k]} for k in keys}
        def parts(s):
            todo=set(s);out=[]
            while todo:
                frontier={todo.pop()};component=set(frontier)
                while frontier:
                    new={b for b in todo if any(not family[b].isdisjoint(family[a]) for a in frontier)}
                    todo-=new;component|=new;frontier=new
                out.append(component)
            return out
        def covered(s):
            s=set(s)
            if len(s)==1:return True
            if any(s<=g for g in known):return True
            cs=parts(s)
            return len(cs)>1 and all(len(c)==1 or any(c<=g for g in known) for c in cs)
        seeds=[('zero',np.zeros(offset))]
        if generate:
            for label,pr in zip(labels,priors):
                ar=dict(np.load(rdir/f'{label}_factors.npz',allow_pickle=False))
                if not all(np.array_equal(arrays[name],ar[name]) for name in arrays if name.startswith('W')):continue
                for r in pr['trials']:
                    if r['status']=='exact_positive':
                        seeds.append((label+':'+r['tag'],ar[r['tag']+'_X'].astype(float)/2**r['coeff_shift']))
        def bestseed(group):
            return max(seeds,key=lambda z:min(float(eigh(calc(k,z[1]),subset_by_index=[0,0],eigvals_only=True)[0]) for k in group))
        trials=[];attempted=set()
        if generate:
            def attempt(tag,req,limit,extend):
                label,seed=bestseed(req);best,stat=solve(req,seed,1e-6,limit);v,x=best
                prop=dict(minimum=float(v),seed=label,**stat)
                print('support refine',tag,len(req),'min',v,'iters',stat['iterations'],flush=True)
                if v<=1e-7:
                    trials.append(dict(tag=tag,requested=[list(k) for k in req],status='bounded_search_no_certificate',proposal=prop));return
                sh=max(16,min(55,58-math.ceil(math.log2(max(float(np.max(np.abs(x))),1e-20)))))
                xi=np.rint(x*2**sh).astype(np.int64);arrays[tag+'_X']=xi
                group=[k for k in keys if float(eigh(calc(k,xi.astype(float)/2**sh),subset_by_index=[0,0],eigvals_only=True)[0])>1e-7] if extend else req
                assert set(req)<=set(group);checks=exact_group(group,xi,sh,tag);known.append(set(group));seeds.append((tag,xi.astype(float)/2**sh))
                trials.append(dict(tag=tag,requested=[list(k) for k in req],group=[list(k) for k in group],status='exact_positive',proposal=prop,coeff_shift=sh,blocks=checks))
                print('PASS exact support refine',tag,len(group),flush=True)
            # At the last target, try only the surviving triple and fourth dominant omission.
            if corerefine:
                core=[(1,-1),(1,1),(2,1)]
                if not covered(core):attempt('unique_core',core,1800,True)
                req=[l for l in keys if l!=(0,1)]
                if not covered(req):attempt('omit_J0R+1',req,1800,False)
            # Fixed four dominant sectors (one already indispensable).
            for k in ([] if corerefine else [(0,1),(1,-1),(1,1)]):
                req=[l for l in keys if l!=k]
                if not covered(req):attempt(f'omit_J{k[0]}R{k[1]:+d}',req,1000,False)
            for r in (() if corerefine else (3,4)):
                sets=list(combinations(keys,r));todo=[s for s in sets if not covered(s)]
                # Only small residual covers justify a bounded second stage.
                if len(todo)>8:
                    print('stop support size',r,'uncovered before search',len(todo),flush=True);break
                for i,req in enumerate(todo):
                    if covered(req):continue
                    attempt(f'S{r}_{i:02d}',list(req),800,True)
                if any(not covered(s) for s in sets):break
        else:
            for r in old['trials']:
                if r['status']!='exact_positive':trials.append(r);continue
                tag=r['tag'];group=list(map(tuple,r['group']));xi=arrays[tag+'_X'];assert xi.dtype==np.int64 and xi.shape==(offset,)
                checks=exact_group(group,xi,r['coeff_shift'],tag);known.append(set(group))
                trials.append(dict(r,blocks=checks));print('PASS exact support refine',tag,len(group),flush=True)
        tally=[]
        for r in range(1,5):
            sets=list(combinations(keys,r));un=[s for s in sets if not covered(s)]
            tally.append(dict(size=r,total=len(sets),covered=len(sets)-len(un),uncovered_first=[[list(k) for k in s] for s in un[:20]]))
        essential=[list(k) for k in keys if any(g>=set(keys)-{k} for g in known)]
        report=dict(target_delta=str(target),scope=('inherit all prior certificates; fixed budget unique triple and omission of (0,+) at target .350124; failures numerical only' if corerefine else 'prior .351 group certificates remain valid since endpoint weight is PSD; test three dominant omissions and at most eight unresolved supports per size 3/4 at this lower target; all failures numerical only'),whitening=whitemeta,trials=trials,coverage=tally,essential_sectors=essential)
        if generate:np.savez_compressed(npz,**arrays);out.write_text(json.dumps(report,indent=2)+'\n')
        else:assert report==old
        print('PASS lower-target support refinement',[(r['size'],r['covered'],r['total']) for r in tally],'essential',essential,flush=True)
        return
    if massmode:
        omit=(2,1);group=[k for k in keys if k!=omit];tag='mass'
        if generate:
            g=json.loads((rdir/'group_primal.json').read_text());prior=next(r for r in g['trials'] if r['tag']=='omit_J2R+1')
            assert prior['status']=='exact_positive'
            ar=dict(np.load(rdir/'group_primal_factors.npz',allow_pickle=False))
            same=all(np.array_equal(arrays[name],ar[name]) for name in arrays)
            seed=ar['omit_J2R+1_X'].astype(float)/2**prior['coeff_shift'] if same else np.zeros(offset)
            best,stat=solve(group,seed,1e-6,750);v,x=best
            stronger=dict(target=str(target),minimum=float(v),**stat)
            print('mass-bound stronger omitted-sector target',float(target),'min',v,flush=True)
            if v>1e-7:
                sh=max(16,min(55,58-math.ceil(math.log2(max(float(np.max(np.abs(x))),1e-20)))))
                xi=np.rint(x*2**sh).astype(np.int64)
            else:
                assert same
                target=F(g['target_delta']);sh=prior['coeff_shift'];xi=ar['omit_J2R+1_X']
                for k in keys:base[k]['A']=base[k]['Q']-float(target-delta)*base[k]['B']
            arrays[tag+'_X']=xi
            val=float(eigh(calc(omit,xi.astype(float)/2**sh),subset_by_index=[0,0],eigvals_only=True)[0])
            Lbound=F(max(1,math.ceil(max(0.,-val)*1000)+1),1000)
        else:
            stronger=old['stronger_target_attempt'];sh=old['coeff_shift'];xi=arrays[tag+'_X'];Lbound=F(old['omitted_norm_bound'])
        checks=exact_group(group,xi,sh,tag)
        Qnum,den,n=raw_q(omit,xi,sh)
        d1=math.lcm(den,Lbound.denominator)
        S=Qnum*(d1//den)+np.diag(n.astype(object))*int(Lbound*d1)
        # exact omitted block lower q >= -L I on the physical metric.
        ex=np.array([(int(x).bit_length()-1)//2 for x in n]);km=int(max(ex));mult=np.array([2**(km-int(v)) for v in ex],object)
        S=S*mult[:,None]*mult[None,:];d2=d1*2**(2*km);shift0=F(1,10**11);cd=math.lcm(d2,shift0.denominator)
        S=S*(cd//d2)-np.eye(len(n),dtype=object)*int(shift0*cd);sf=2**47
        if generate:
            f=np.rint(np.linalg.cholesky(np.asarray(S,float)/float(cd))*sf).astype(np.int64);arrays['omitted_L']=f
        else:f=arrays['omitted_L']
        fi=f.astype(object);R=S*sf**2-(fi@fi.T)*cd
        err=F(max(int(a) for a in np.abs(R).sum(axis=1)),cd*sf**2);assert err<shift0
        upper=F(350124,10**6);assert target>upper
        lower=(target-upper)/Lbound
        report=dict(target_delta=str(target),scope='common coefficients positive on all sectors except (2,+), omitted physical matrix bounded below by -L I, exact sector weight divided by endpoint energy weight for any ground-projected dual with objective <=.350124',whitening=whitemeta,coeff_shift=sh,stronger_target_attempt=stronger,positive_blocks=checks,omitted_key=list(omit),omitted_norm_bound=str(Lbound),omitted_exact_margin=str(shift0-err),assumed_dual_upper=str(upper),mass_over_weight_lower=str(lower),decimal=float(lower))
        if generate:np.savez_compressed(npz,**arrays);out.write_text(json.dumps(report,indent=2)+'\n')
        else:assert report==old
        print('PASS exact required sector mass / endpoint weight',float(lower),'target',float(target),'L',float(Lbound),flush=True)
        return
    if triplecover:
        groups=json.loads((rdir/'group_primal.json').read_text())
        pairs=json.loads((rdir/'pair_cover.json').read_text())
        independent=json.loads((rdir/'sector_independent_primal.json').read_text())
        assert F(groups['target_delta'])>=target and F(pairs['target_delta'])>=target
        assert F(independent['target_delta'])>=target and independent['success_count']==len(keys)
        known=[set(map(tuple,r['group'])) for r in groups['trials']+pairs['trials'] if r['status']=='exact_positive']
        family={k:{c['j'] for c in chans[k]} for k in keys}
        sets=list(combinations(keys,3))
        def components(s):
            todo=set(s);out=[]
            while todo:
                frontier={todo.pop()};component=set(frontier)
                while frontier:
                    new={b for b in todo if any(not family[b].isdisjoint(family[a]) for a in frontier)}
                    todo-=new;component|=new;frontier=new
                out.append(component)
            return out
        def is_covered(s):
            s=set(s)
            if len(s)==1:return True
            if any(s<=g for g in known):return True
            cs=components(s)
            return len(cs)>1 and all(len(c)==1 or any(c<=g for g in known) for c in cs)
        initially={s for s in sets if is_covered(s)};covered=set(initially);attempted=set();trials=[]
        if generate:
            cap=25;seed=np.zeros(offset)
            for it in range(cap):
                todo=[s for s in sets if s not in covered and s not in attempted]
                if not todo:break
                req=min(todo,key=lambda p:sum(float(eigh(base[k]['A'],subset_by_index=[0,0],eigvals_only=True)[0]) for k in p))
                attempted.add(req);tag=f'T{it:02d}'
                best,stat=solve(list(req),seed,1e-6,500);v,x=best;proposal=dict(minimum=float(v),**stat)
                print('triple cover search',tag,req,'min',v,'iters',stat['iterations'],flush=True)
                if v<=1e-7:
                    trials.append(dict(tag=tag,requested=[list(k) for k in req],status='bounded_search_no_certificate',proposal=proposal));continue
                sh=max(16,min(55,58-math.ceil(math.log2(max(float(np.max(np.abs(x))),1e-20)))))
                xi=np.rint(x*2**sh).astype(np.int64);arrays[tag+'_X']=xi
                group=[k for k in keys if float(eigh(calc(k,xi.astype(float)/2**sh),subset_by_index=[0,0],eigvals_only=True)[0])>1e-7]
                assert set(req)<=set(group)
                checks=exact_group(group,xi,sh,tag);known.append(set(group))
                new={s for s in sets if is_covered(s)};added=len(new-covered);covered=new
                trials.append(dict(tag=tag,requested=[list(k) for k in req],group=[list(k) for k in group],status='exact_positive',proposal=proposal,coeff_shift=sh,blocks=checks,triples_newly_covered=added))
                print('PASS triple cover group',tag,len(group),'added',added,'covered',len(covered),flush=True)
        else:
            for r in old['trials']:
                tag=r['tag']
                if r['status']!='exact_positive':trials.append(r);continue
                group=list(map(tuple,r['group']));xi=arrays[tag+'_X'];assert xi.dtype==np.int64 and xi.shape==(offset,)
                checks=exact_group(group,xi,r['coeff_shift'],tag);known.append(set(group))
                new={s for s in sets if is_covered(s)};added=len(new-covered);covered=new
                assert added==r['triples_newly_covered']
                trials.append(dict(r,blocks=checks));print('PASS triple cover group',tag,len(group),'covered',len(covered),flush=True)
        # Unrestricted real mixed dual support must meet every omitted-set
        # condition. Enumerate small supports without additional solves.
        tally=[]
        for r in range(1,5):
            candidates=list(combinations(keys,r))
            uncovered=[s for s in candidates if not is_covered(s)]
            tally.append(dict(size=r,covered=len(candidates)-len(uncovered),total=len(candidates),uncovered_first=[[list(k) for k in s] for s in uncovered[:10]]))
        report=dict(target_delta=str(target),scope='all triples; exact common-coefficient group certificates, plus disconnected components with disjoint local channels, verified from the independent/omission/pair artifacts; finite bounded search only',whitening=whitemeta,trials=trials,initially_covered=len(initially),covered_triples=len(covered),total_triples=len(sets),uncovered=[[list(k) for k in s] for s in sets if s not in covered],small_support_coverage=tally)
        if generate:np.savez_compressed(npz,**arrays);out.write_text(json.dumps(report,indent=2)+'\n')
        else:assert report==old
        print('PASS exact triple cover',len(covered),'of',len(sets),'small support totals',[(r['size'],r['covered'],r['total']) for r in tally],flush=True)
        return
    if paircover:
        groups=json.loads((rdir/'group_primal.json').read_text())
        assert F(groups['target_delta'])>=target
        independent=json.loads((rdir/'sector_independent_primal.json').read_text())
        assert F(independent['target_delta'])>=target and independent['success_count']==len(keys)
        prior=[set(map(tuple,r['group'])) for r in groups['trials'] if r['status']=='exact_positive']
        pairs=list(combinations(keys,2))
        # For disjoint active local-j sets the exact independent sector
        # witnesses can be combined without changing either sector.
        family={k:{c['j'] for c in chans[k]} for k in keys}
        disjoint={p for p in pairs if family[p[0]].isdisjoint(family[p[1]])}
        initially=set(p for p in pairs if p in disjoint or any(set(p)<=g for g in prior))
        covered=set(initially);trials=[];attempted=set()
        if generate:
            cap=20
            seed=np.zeros(offset)
            for it in range(cap):
                un=[p for p in pairs if p not in covered and p not in attempted]
                if not un:break
                p=min(un,key=lambda pair:sum(float(eigh(base[k]['A'],subset_by_index=[0,0],eigvals_only=True)[0]) for k in pair))
                attempted.add(p);tag=f'P{it:02d}'
                best,stat=solve(list(p),seed,1e-6,400)
                v,x=best;proposal=dict(minimum=float(v),**stat)
                print('pair cover search',tag,p,'min',v,'iters',stat['iterations'],flush=True)
                if v<=1e-7:
                    trials.append(dict(tag=tag,requested=[list(k) for k in p],status='bounded_search_no_certificate',proposal=proposal));continue
                sh=max(16,min(55,58-math.ceil(math.log2(max(float(np.max(np.abs(x))),1e-20)))))
                xi=np.rint(x*2**sh).astype(np.int64);arrays[tag+'_X']=xi
                # Extend to every numerically positive block; exact
                # verification decides coverage, not this screen.
                group=[k for k in keys if float(eigh(calc(k,xi.astype(float)/2**sh),subset_by_index=[0,0],eigvals_only=True)[0])>1e-7]
                assert set(p)<=set(group)
                checks=exact_group(group,xi,sh,tag)
                new={q for q in pairs if set(q)<=set(group)}
                added=len(new-covered);covered|=new
                trials.append(dict(tag=tag,requested=[list(k) for k in p],group=[list(k) for k in group],status='exact_positive',proposal=proposal,coeff_shift=sh,blocks=checks,pairs_newly_covered=added))
                print('PASS pair cover group',tag,len(group),'added',added,'covered',len(covered),flush=True)
        else:
            for r in old['trials']:
                tag=r['tag']
                if r['status']!='exact_positive':trials.append(r);continue
                group=list(map(tuple,r['group']));xi=arrays[tag+'_X']
                assert xi.dtype==np.int64 and xi.shape==(offset,)
                checks=exact_group(group,xi,r['coeff_shift'],tag)
                new={q for q in pairs if set(q)<=set(group)};added=len(new-covered);covered|=new
                assert added==r['pairs_newly_covered']
                trials.append(dict(r,blocks=checks));print('PASS pair cover group',tag,len(group),'covered',len(covered),flush=True)
        report=dict(target_delta=str(target),scope='all unordered pairs of 17 global spin/reflection blocks; exact group positivity plus independently certified disjoint channel combinations; no inference from failed search',whitening=whitemeta,trials=trials,initially_covered=len(initially),disjoint_pair_count=len(disjoint),covered_pairs=len(covered),total_pairs=len(pairs),uncovered=[[list(k) for k in p] for p in pairs if p not in covered])
        if generate:np.savez_compressed(npz,**arrays);out.write_text(json.dumps(report,indent=2)+'\n')
        else:assert report==old
        print('PASS exact pair cover',len(covered),'of',len(pairs),flush=True)
        return
    # Predeclared group scope: full control and omit each block where the
    # unmodified base has a negative target mode, plus two spin-3 blocks.
    # The group list depends on known structural low sectors, not success.
    if generate:
        plan=[('full_control',keys)]+[(f'omit_J{k[0]}R{k[1]:+d}',[l for l in keys if l!=k]) for k in keys if k[0]<=3]
        trials=[];seed=np.zeros(offset)
        for tag,group in plan:
            # Same zero seed and iteration limit for all groups. Full
            # mathematical infeasibility at delta=.351 is the control.
            best,stat=solve(group,seed,1e-6,750)
            v,x=best;proposal=dict(minimum=float(v),**stat)
            print('group search',tag,'min',v,'iters',stat['iterations'],flush=True)
            if tag=='full_control':
                assert v<1e-7,('unexpected positive full proposal',v)
            if v<=1e-7:
                trials.append(dict(tag=tag,group=[list(k) for k in group],status='bounded_search_no_certificate',proposal=proposal));continue
            sh=max(16,min(55,58-math.ceil(math.log2(max(float(np.max(np.abs(x))),1e-20)))))
            xi=np.rint(x*2**sh).astype(np.int64);arrays[tag+'_X']=xi
            checks=exact_group(group,xi,sh,tag)
            trials.append(dict(tag=tag,group=[list(k) for k in group],status='exact_positive',proposal=proposal,coeff_shift=sh,blocks=checks))
            print('PASS exact proper group',tag,len(group),flush=True)
    else:
        trials=[]
        for r in old['trials']:
            group=list(map(tuple,r['group']));tag=r['tag']
            if r['status']!='exact_positive':
                trials.append(r);continue
            xi=arrays[tag+'_X'];assert xi.dtype==np.int64 and xi.shape==(offset,)
            checks=exact_group(group,xi,r['coeff_shift'],tag)
            trials.append(dict(r,blocks=checks));print('PASS exact proper group',tag,len(group),flush=True)
    success=[x for x in trials if x['status']=='exact_positive']
    # If all groups except k are certified, a dual with upper <= target
    # necessarily has nonzero support in k. This is an exact cover argument.
    necessary=[x['tag'].removeprefix('omit_') for x in success if x['tag'].startswith('omit_')]
    covered_pairs=sum(any(set(pair)<=set(map(tuple,r['group'])) for r in success) for pair in combinations(keys,2))
    report=dict(target_delta=str(target),scope='common local coefficients shared only within each proper group, exact full restriction, no positivity assertion for omitted sectors; failures bounded numeric only',variables=offset,whitening=whitemeta,trials=trials,exact_success_count=len(success),necessary_sector_labels=necessary,covered_pairs=covered_pairs,total_pairs=len(list(combinations(keys,2))))
    if generate:np.savez_compressed(npz,**arrays);out.write_text(json.dumps(report,indent=2)+'\n')
    else:assert report==old
    print('PASS group certificates',len(success),'necessary sectors',necessary,'pairs covered',covered_pairs,flush=True)
