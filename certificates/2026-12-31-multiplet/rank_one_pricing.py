"""Physical-norm rank-one pricing in the complete j=1 multiplicity block.
All compression and final positivity are integer/rational; only proposal uses SVD/LP.
The old exact dual already passed in the parent audit.
"""
def run_rank_one_pricing():
    from scipy.linalg import eigh
    from scipy.optimize import linprog
    import time
    rdir=outdir.parent/'2026-12-31-multiplet'
    tstart=time.perf_counter()
    M0,den0=(snapshot_M0,snapshot_den0) if "snapshot_M0" in globals() else assemble(coeff,delta)
    keylist=list(T);lowkeys=[k for k in T if k[0]<=2]
    lowix=np.where(labels<=2)[0];highix=np.where(labels>2)[0]
    assert all(T[k].shape[0]==len(w0) for k in T)
    VV=V[:,lowix]; lowoff=np.cumsum([0]+[T[k].shape[1] for k in lowkeys])
    assert lowoff[-1]==len(lowix)
    # Original exact Gram metric and orthonormalized multiplicity bases.
    ge=E[0].astype(object).T@E[0].astype(object);go=O[0].astype(object).T@O[0].astype(object)
    qe,re=np.linalg.qr(E[0].astype(float),mode='reduced');qo,ro=np.linalg.qr(O[0].astype(float),mode='reduced')
    ire=np.linalg.inv(re);iro=np.linalg.inv(ro)
    Ao=np.asarray(A,dtype=float)/float(common)
    whiten=ire.T@Ao@iro
    us,ss,vhs=np.linalg.svd(whiten,full_matrices=False)
    print('old dual singular values',ss[:10],'Gram condition',np.linalg.cond(re),np.linalg.cond(ro),flush=True)
    # Exact normalized unit comparison and rank-one price upper via
    # rational congruence block, Sylvester/Bareiss positivity.
    # Exact congruence with a dyadic integer matrix. The congruence is
    # numerically chosen but strict diagonal dominance is verified exactly.
    def congruence_margin(X,Q):
        B0=Q.astype(object).T@X@Q.astype(object)
        assert np.array_equal(B0,B0.T)
        ds=np.diag(B0)
        return min(int(2*x-y) for x,y in zip(ds,np.abs(B0).sum(axis=1)))
    bestunit=max((F(int(A[i,j])**2,4*common**2*int(ge[i,i])*int(go[j,j])),i,j) for i in range(48) for j in range(42))
    fprice=rdir/'pricing_result.json'
    qpath=rdir/'pricing_congruence.npz'
    if args.multiplet_generate:
        for fac in (1.000001,1.0001,1.01,1.1):
            upper=F(math.ceil(float(ss[0])*fac*10**12),10**12)
            cd=math.lcm(upper.denominator,common)
            block=np.block([[ge*int(upper*cd),A*(cd//common)],[A.T*(cd//common),go*int(upper*cd)]])
            Bw=np.block([[float(upper)*np.eye(48),whiten],[whiten.T,float(upper)*np.eye(42)]])
            _,Uw=np.linalg.eigh(Bw)
            Q=np.block([[ire,np.zeros((48,42))],[np.zeros((42,48)),iro]])@Uw
            Q=np.rint(Q/np.max(np.abs(Q))*2**50).astype(np.int64)
            margin=congruence_margin(block,Q)
            if margin>0:break
        else:raise AssertionError('failed exact price upper')
        np.savez_compressed(qpath,Q=Q)
    else:
        saved=json.loads(fprice.read_text());upper=F(saved['sigma_upper'])
        cd=math.lcm(upper.denominator,common)
        block=np.block([[ge*int(upper*cd),A*(cd//common)],[A.T*(cd//common),go*int(upper*cd)]])
        with np.load(qpath,allow_pickle=False) as z:Q=z['Q']
        assert Q.shape==(90,90) and Q.dtype==np.int64
        margin=congruence_margin(block,Q)
        assert margin>0
    print('certified old dual sigma upper',float(upper),flush=True)
    # Precompute actual embedding in M_total=0 and exact compressions.
    # Selection rule verified for EVERY basis vector of the two irreps.
    emb={};Pf={};Pexact={}
    for side,idx in (('L',lefts),('R',rights)):
        for par,Bs,invR in (('E',E,ire),('O',O,iro)):
            for m in (-1,0,1):
                X=Bs[m][idx,:]
                assert not (X.astype(object).T@G.astype(object)).any()
                # All embedding vectors are in total J<=2 (could mix parity).
                P=V.astype(object).T@X.astype(object)
                assert not P[highix].any()
                Pexact[side,par,m]=P[lowix]
                emb[side,par,m]=X
                Pf[side,par,m]=X.astype(float)@invR
    for m in (-1,0,1):
        assert np.array_equal(emb['L','E',m][rev],emb['R','E',m])
        assert np.array_equal(emb['L','O',m][rev],-emb['R','O',m])
    print('exact multiplet projections/ground and high support PASS',time.perf_counter()-tstart,flush=True)
    # Representation-theoretic rank-one readout: every definite J/reflection
    # M=0 vector has the SAME three CG amplitude ratios in each multiplicity.
    # Reflection then identifies the two endpoint contractions with opposite
    # relative signs. Verify on the entire exact block basis, not only rays.
    cg={0:(0,3),1:(1,2),2:(1,6)}
    low_slices={k:slice(int(lo),int(hi)) for k,lo,hi in zip(lowkeys,lowoff[:-1],lowoff[1:])}
    cg_tests=0
    for k,sl in low_slices.items():
        J,parity=k
        for pr in ('E','O'):
            for side in ('L','R'):
                cb={m:Pexact[side,pr,m][sl] for m in (-1,0,1)}
                if J==0:
                    assert np.array_equal(cb[-1],-cb[0]) and np.array_equal(cb[1],-cb[0])
                elif J==1:
                    assert not cb[0].any() and np.array_equal(cb[-1],-cb[1])
                else:
                    assert np.array_equal(cb[-1],cb[1]) and np.array_equal(cb[0],2*cb[1])
                cg_tests+=1
            for m in (-1,0,1):
                assert np.array_equal(Pexact['R',pr,m][sl],(parity if pr=='E' else -parity)*Pexact['L',pr,m][sl])
    Acheck=np.zeros_like(A)
    factors_left=[];factors_right=[]
    for row,w,N0 in zip(out['exact_dual']['rays'],yw,nm):
        key=tuple(row['key']); sl=low_slices[key];m,gamma= cg[key[0]]
        v=np.array(row['v'],object)
        el=v@Pexact['L','E',m][sl];ol=v@Pexact['L','O',m][sl]
        sc=F(-4*gamma)*w/N0*common
        assert sc.denominator==1
        Acheck+=sc.numerator*np.outer(el,ol)
        factors_left.append(el);factors_right.append(ol)
    assert np.array_equal(Acheck,A)
    def rank_mod(Z,prime=100019):
        B0=(np.asarray(Z,object)%prime).astype(np.int64);r=0
        for i in range(B0.shape[1]):
            loc0=np.flatnonzero(B0[r:,i])
            if not len(loc0):continue
            j=r+int(loc0[0]);B0[[r,j]]=B0[[j,r]]
            B0[r]=B0[r]*pow(int(B0[r,i]),-1,prime)%prime
            B0[r+1:]=(B0[r+1:]-B0[r+1:,i,None]*B0[r])%prime
            r+=1
            if r==B0.shape[0]:break
        return r
    rank_lo=rank_mod(A);rank_hi=len(yw)
    assert rank_lo<=rank_hi
    cg_record=dict(exact_basis_CG_relation_tests=cg_tests,rays=len(yw),rank_lower_mod_100019=rank_lo,rank_upper_by_outer_sum=rank_hi,
        exact_same_response=True,rank_one_per_fixed_J_reflection_state=True,rank_at_most_two_primal_update_per_sector=True)
    print('exact CG rank-one per state, dual rank interval',rank_lo,rank_hi,flush=True)
    def get_coords(U,Vv):
        ue=ire@U;vo=iro@Vv
        # Integer coefficients; normalization is physical and independent of
        # this rounding. Replays consume stored exact coefficients, not SVD.
        ue=np.rint(ue/np.max(np.abs(ue))*100000).astype(np.int64)
        vo=np.rint(vo/np.max(np.abs(vo))*100000).astype(np.int64)
        return ue.tolist(),vo.tolist()
    def director(spec):
        ue=np.array(spec['even'],object);vo=np.array(spec['odd'],object)
        ne=int(ue@ge@ue);no=int(vo@go@vo);assert ne>0 and no>0
        sq=ne*no;ceil=math.isqrt(sq);ceil+=ceil*ceil<sq
        dnorm=2*ceil  # bound ||D(Y)|| <= 2 ||u|| ||v||
        assert dnorm**2>=4*sq
        nlow=len(lowix);Mat=np.zeros((nlow,nlow),object)
        for side,sgn in [('L',-1),('R',1)]:
            for m in (-1,0,1):
                p=Pexact[side,'E',m]@ue;q=Pexact[side,'O',m]@vo
                M=np.outer(p,q)
                Mat+=sgn*(M+M.T)
        raws={}
        for k,lo,hi in zip(lowkeys,lowoff[:-1],lowoff[1:]):
            assert not Mat[lo:hi,:lo].any() and not Mat[lo:hi,hi:].any()
            raws[k]=Mat[lo:hi,lo:hi]
            mref,gamma=cg[k[0]]
            ee=Pexact['L','E',mref][lo:hi]@ue
            oo=Pexact['L','O',mref][lo:hi]@vo
            rank_two=-2*gamma*(np.outer(ee,oo)+np.outer(oo,ee))
            assert np.array_equal(raws[k],rank_two)
        resp=F(int(ue@A@vo),common*dnorm)
        info=dict(**spec,denominator=str(dnorm),norm_even2=str(ne),norm_odd2=str(no),response=str(resp))
        nums={}
        for k in lowkeys:
            n=np.sum(T[k]*T[k],axis=0,dtype=np.int64).astype(float)
            nums[k]=np.asarray(raws[k],float)/float(dnorm)/np.sqrt(n[:,None]*n[None,:])
        return info,raws,nums
    def price_grad(v):
        # v is a unit vector in ORIGINAL product coordinates.
        Z0=np.zeros((48,42),float)
        for side,sgn in [('L',-1),('R',1)]:
            for m in (-1,0,1):
                Z0+=2*sgn*np.outer(v@Pf[side,'E',m],v@Pf[side,'O',m])
        return Z0
    if args.multiplet_generate:
        ue,vo=get_coords(us[:,0],vhs[0]);price_spec=dict(kind='old_dual_SVD',index=0,even=ue,odd=vo)
    else:price_spec=saved['direction'];price_spec={k:price_spec[k] for k in ('kind','index','even','odd')}
    d0=director(price_spec)
    exactlower=abs(F(d0[0]['response']))
    assert exactlower<=upper/2
    assert exactlower**2>bestunit[0] # prove improved on every true-norm-normalized single basis unit
    price_record=dict(sigma_upper=str(upper),exact_lower=str(exactlower),
        ratio_to_price_upper=float(exactlower/(upper/2)), exact_congruence_margin_integer=str(margin),
        best_unit_squared=str(bestunit[0]),best_unit_indices=list(bestunit[1:]),
        exact_response_to_best_unit_ratio_lower=float(exactlower)/math.sqrt(float(bestunit[0])),direction=d0[0],CG_rank=cg_record)
    if args.multiplet_generate:
        fprice.write_text(json.dumps(price_record,indent=2)+'\n')
    else:assert price_record==saved
    print('physical rank-one oracle',price_record['ratio_to_price_upper'], 'times best basis unit',price_record['exact_response_to_best_unit_ratio_lower'],flush=True)
    sys.path.insert(0,str(rdir))
    from sharp_price import sharp_price
    sharp_price(A,common,ge,go,ire,iro,us,vhs,upper,bestunit,rdir,args.multiplet_generate)
    base={}
    for k in lowkeys:
        n=np.sum(T[k]*T[k],axis=0,dtype=np.int64).astype(float)
        base[k]=np.asarray(M0[k],float)/float(den0)/np.sqrt(n[:,None]*n[None,:])
    def physical(k,v):
        return T[k].astype(float)@(v/np.sqrt(np.sum(T[k]*T[k],axis=0,dtype=np.int64).astype(float)))
    def propose_from_grad(H,kind,ix0):
        u,s,vt=np.linalg.svd(H,full_matrices=False)
        ue,vo=get_coords(u[:,0],vt[0])
        return dict(kind=kind,index=ix0,even=ue,odd=vo)
    # Rayleigh-cut LP proposals, not positivity certificates.
    SCALE=1e7
    def solve(dirs,itmax,box,tag):
        ds={k:np.stack([z[2][k] for z in dirs]) for k in lowkeys}
        n=len(dirs);cur=np.zeros(n);hist=[];pool=[];ac=[];bc=[];best=None;weights=None
        for it in range(itmax):
            es=[]
            for k in lowkeys:
                Q=base[k]+np.einsum('i,ijk->jk',cur,ds[k])
                ev,U=eigh(Q,subset_by_index=[0,0]);vv=U[:,0];v=float(ev[0])
                es.append((v,k))
                ac.append(np.r_[-SCALE*np.einsum('i,kij,j->k',vv,ds[k],vv),1.])
                bc.append(SCALE*float(vv@base[k]@vv))
                pool.append(physical(k,vv))
            val,key=min(es);rr=dict(it=it,x=cur.tolist(),minimum=val,key=list(key))
            hist.append(rr)
            if best is None or val>best['minimum']:best=rr
            lp=linprog(np.r_[np.zeros(n),-1.],A_ub=ac,b_ub=bc,bounds=[(-box,box)]*n+[(None,None)],method='highs')
            if not lp.success:break
            weights=-np.array(lp.ineqlin.marginals)
            assert abs(weights.sum()-1)<1e-6 and min(weights)>-1e-7
            new=np.rint(lp.x[:-1]*1e12)/1e12
            if np.max(np.abs(new-cur))<1e-12:break
            cur=new
        grad=sum((w*price_grad(v) for w,v in zip(weights,pool) if w>1e-12),np.zeros((48,42))) if weights is not None else np.zeros((48,42))
        print('search',tag,'dirs',n,'best',best['minimum'],'iters',len(hist),flush=True)
        return dict(best=best,history=hist),grad
    fcan=rdir/'candidate.json'
    fmatch=rdir/'four_mode_interpolation.json'
    # Four baseline complete active sector Rayleigh modes. Exact membership
    # and low Rayleigh values after rounding, plus modular rank of both
    # multiplicity response factor arrays.
    if args.multiplet_generate:
        chosen=[]
        for k in lowkeys:
            ev,U=eigh(base[k],subset_by_index=[0,0]);v=U[:,0]
            if ev[0]>=1e-7:continue
            n=np.sum(T[k]*T[k],axis=0,dtype=np.int64)
            vv=np.rint(v/np.sqrt(n.astype(float))*10**10).astype(np.int64)
            chosen.append(dict(key=list(k),v=vv.tolist()))
        assert len(chosen)==4
    else:chosen=json.loads(fmatch.read_text())['modes']
    es=[];os=[];modeinfo=[];AA=[];BB=[]
    for hit in chosen:
        k=tuple(hit['key']);sl=low_slices[k];m,gamma=cg[k[0]]
        v=np.array(hit['v'],object);n=np.sum(T[k]*T[k],axis=0,dtype=np.int64)
        norm=int(v@(n.astype(object)*v));assert norm>0
        ray=F(int(v@M0[k]@v),den0*norm);assert 0<ray<F(1,10**7)
        ee=v@Pexact['L','E',m][sl];oo=v@Pexact['L','O',m][sl]
        assert ee.any() and oo.any()
        es.append(ee);os.append(oo)
        AA.append(np.asarray(ee,float)@ire/np.sqrt(float(norm))*np.sqrt(gamma))
        BB.append(np.asarray(oo,float)@iro/np.sqrt(float(norm))*np.sqrt(gamma))
        modeinfo.append(dict(**hit,ray=str(ray),norm=str(norm),gamma=gamma))
    er=rank_mod(np.stack(es));orr=rank_mod(np.stack(os))
    modes_record=dict(modes=chosen,exact_modes=modeinfo,even_factor_rank_lower=er,odd_factor_rank_lower=orr)
    # If either side has full rank, a single rank-one correction can
    # interpolate all four *exact chosen Rayleigh* directional derivatives.
    # Demonstrate rational solution for equal positive unnormalized shifts.
    if er==4 or orr==4:
        import sympy as SY
        side='E' if er==4 else 'O';A0=SY.Matrix(np.stack(es if side=='E' else os).tolist());B0=SY.Matrix(np.stack(os if side=='E' else es).tolist())
        for tval in range(1,200):
            zz=SY.Matrix([tval**i for i in range(B0.cols)])
            vals0=B0*zz
            if all(v!=0 for v in vals0):break
        else:raise AssertionError('failed generic rational partner')
        rhs=SY.Matrix([-SY.Rational(int(m['norm']),4*m['gamma']*v0) for m,v0 in zip(modeinfo,vals0)])
        xx0=A0.T*((A0*A0.T).inv()*rhs)
        assert list(A0*xx0)==list(rhs)
        modes_record.update(interpolation_side=side,partner_t=tval,exact_equal_unit_Rayleigh_derivatives=True)
    if args.multiplet_generate:fmatch.write_text(json.dumps(modes_record,indent=2)+'\n')
    else:assert modes_record==json.loads(fmatch.read_text())
    print('four low-mode response factor ranks',er,orr,flush=True)
    if args.multiplet_generate:
        results={}
        # A direct balanced rank-one direction: signed interpolation of the
        # selected four low Rayleigh response factors, test all 8 sign patterns
        # only at the gradient level; choose the largest worst gradient.
        EA=np.stack(AA);OA=np.stack(BB)
        balanced=None
        from itertools import product as iproduct
        for signs in iproduct([-1.,1.],repeat=3):
            aa=np.array([1.,*signs])
            U=np.linalg.lstsq(EA,aa,rcond=None)[0];W=np.linalg.lstsq(OA,-aa,rcond=None)[0]
            U/=np.linalg.norm(U);W/=np.linalg.norm(W)
            lowgrad=-2*(EA@U)*(OA@W)
            if balanced is None or min(lowgrad)>balanced[0]:balanced=(min(lowgrad),U,W,aa.tolist())
        ue,vo=get_coords(balanced[1],balanced[2])
        bdir=director(dict(kind='balanced_four_mode',index=balanced[3],even=ue,odd=vo))
        r,_=solve([bdir],16,.01,'one balanced four-mode')
        results['balanced']=dict(directions=[bdir[0]],stages=[dict(stage=1,**r)])
        # Adaptive column generation, fixed old coefficients. Independent
        # norm-bound of each generator identical across matched controls.
        adaptive=[d0];stages=[]
        for k in range(1,9):
            r,gradient=solve(adaptive,16,.01,'adaptive')
            stages.append(dict(stage=k,**r))
            if r['best']['minimum']>=2e-8 or k==8:break
            if not np.any(gradient):break
            adaptive.append(director(propose_from_grad(gradient,'adaptive_cut_dual',k)))
        results['adaptive']=dict(directions=[d[0] for d in adaptive],stages=stages)
        budget=sum(len(s['history']) for s in stages)
        nd=len(adaptive)
        # Matched control: top uncombined matrix units under true physical
        # normalization (not row-norm). Fixed old dual, no new singular vectors.
        unitorder=sorted(((F(int(A[i,j])**2,4*common**2*int(ge[i,i])*int(go[j,j])),i,j)
                          for i in range(48) for j in range(42)),reverse=True)
        control=[]
        for _,i,j in unitorder[:nd]:
            ee=[0]*48;oo=[0]*42;ee[i]=1;oo[j]=1
            control.append(director(dict(kind='old_dual_best_basis_unit',index=[i,j],even=ee,odd=oo)))
        r,_=solve(control,budget,.01,'matched basis-unit control')
        results['matched_control']=dict(directions=[d[0] for d in control],stages=[dict(stage=nd,**r)])
        # Additional matched static physical SVD directions. Same count,
        # budget and coefficient boxes; no adaptive reweight.
        static=[]
        for i in range(nd):
            ue,vo=get_coords(us[:,i],vhs[i])
            static.append(director(dict(kind='static_old_dual_SVD',index=i,even=ue,odd=vo)))
        r,_=solve(static,budget,.01,'matched static SVD')
        results['static_svd']=dict(directions=[d[0] for d in static],stages=[dict(stage=nd,**r)])
        # Declare selection by best actual min observed, with a tie breaker
        # favouring fewer directions if comparable. A certificate still needed.
        viable=[]
        for method,res in results.items():
            for stage in res['stages']:
                b=stage['best'];viable.append((b['minimum'], -stage['stage'], method, b))
        val,neg,method,bb=max(viable,key=lambda x:(x[0],x[1],x[2]))
        n=-neg;chosen=results[method]['directions'][:n]
        xx=[str(F(int(round(float(a)*1e12)),10**12)) for a in bb['x']]
        candidate=dict(base='2026-12-27-schur29/pass29',delta=str(delta),box=.01,budget=budget,results=results,selected=method,selected_directions=chosen,coefficients=xx,minimum=val)
        fcan.write_text(json.dumps(candidate,indent=2)+'\n')
    else:candidate=json.loads(fcan.read_text())
    if getattr(args,'multiplet_inertia',False):
        sys.path.insert(0,str(rdir))
        from inertia_update import validate_inertia
        validate_inertia(rdir,M0,den0,T,lowkeys,low_slices,cg,Pexact,candidate,director,args.multiplet_inertia_generate)
        return
    if getattr(args,'multiplet_cone_intervals',False):
        from cone_intervals import verify_cone_intervals
        verify_cone_intervals(rdir,M0,den0,T,lowkeys,low_slices,cg,Pexact,director,candidate,args.multiplet_cone_intervals_generate)
        return
    if getattr(args,'multiplet_necessary_rank_three',False):
        from all_spin_pure_dual import scan_pure_dual
        scan_pure_dual(rdir,M0,den0,T,hs,G,C7,local7,g7,rev7local,lefts,rights,delta,args.multiplet_necessary_rank_three_generate,rankthree=True,necessary=True)
        return
    if getattr(args,'multiplet_rank_three_core',False):
        from all_spin_pure_dual import scan_pure_dual
        scan_pure_dual(rdir,M0,den0,T,hs,G,C7,local7,g7,rev7local,lefts,rights,delta,args.multiplet_rank_three_core_generate,rankthree=True)
        return
    if getattr(args,'multiplet_krylov_responses',False):
        from all_spin_pure_dual import scan_pure_dual
        scan_pure_dual(rdir,M0,den0,T,hs,G,C7,local7,g7,rev7local,lefts,rights,delta,args.multiplet_krylov_responses_generate,krylovresponses=True)
        return
    if getattr(args,'multiplet_krylov_profile',False):
        from all_spin_pure_dual import scan_pure_dual
        scan_pure_dual(rdir,M0,den0,T,hs,G,C7,local7,g7,rev7local,lefts,rights,delta,args.multiplet_krylov_profile_generate,krylovprofile=True)
        return
    if getattr(args,'multiplet_four_complete',False):
        from all_spin_pure_dual import scan_pure_dual
        scan_pure_dual(rdir,M0,den0,T,hs,G,C7,local7,g7,rev7local,lefts,rights,delta,args.multiplet_four_complete_generate,groupprimal=True,completefour=True)
        return
    if getattr(args,'multiplet_core_complete',False):
        from all_spin_pure_dual import scan_pure_dual
        scan_pure_dual(rdir,M0,den0,T,hs,G,C7,local7,g7,rev7local,lefts,rights,delta,args.multiplet_core_complete_generate,groupprimal=True,completecore=True)
        return
    if getattr(args,'multiplet_exclusive_certify',False):
        from all_spin_pure_dual import scan_pure_dual
        scan_pure_dual(rdir,M0,den0,T,hs,G,C7,local7,g7,rev7local,lefts,rights,delta,args.multiplet_exclusive_certify_generate,groupprimal=True,certifycore=True)
        return
    if getattr(args,'multiplet_leaf_scan',None):
        from all_spin_pure_dual import scan_pure_dual
        scan_pure_dual(rdir,M0,den0,T,hs,G,C7,local7,g7,rev7local,lefts,rights,delta,args.multiplet_leaf_scan_generate,groupprimal=True,leafscan=args.multiplet_leaf_scan)
        return
    if getattr(args,'multiplet_four_J3minus_mass_generate',False):
        from all_spin_pure_dual import scan_pure_dual
        scan_pure_dual(rdir,M0,den0,T,hs,G,C7,local7,g7,rev7local,lefts,rights,delta,True,groupprimal=True,j3minus=True,masswarm=True)
        return
    if getattr(args,'multiplet_four_J3minus',False):
        from all_spin_pure_dual import scan_pure_dual
        scan_pure_dual(rdir,M0,den0,T,hs,G,C7,local7,g7,rev7local,lefts,rights,delta,args.multiplet_four_J3minus_generate,groupprimal=True,j3minus=True)
        return
    if getattr(args,'multiplet_four_core',False):
        from all_spin_pure_dual import scan_pure_dual
        scan_pure_dual(rdir,M0,den0,T,hs,G,C7,local7,g7,rev7local,lefts,rights,delta,args.multiplet_four_core_generate,groupprimal=True,fourcore=True)
        return
    if getattr(args,'multiplet_exclusive_core',False):
        from all_spin_pure_dual import scan_pure_dual
        scan_pure_dual(rdir,M0,den0,T,hs,G,C7,local7,g7,rev7local,lefts,rights,delta,args.multiplet_exclusive_core_generate,groupprimal=True,eliminatecore=True)
        return
    if getattr(args,'multiplet_cancellation_bound',False):
        from all_spin_pure_dual import scan_pure_dual
        scan_pure_dual(rdir,M0,den0,T,hs,G,C7,local7,g7,rev7local,lefts,rights,delta,args.multiplet_cancellation_bound_generate,cancelbound=True)
        return
    if getattr(args,'multiplet_range_exclusion',False):
        from all_spin_pure_dual import scan_pure_dual
        scan_pure_dual(rdir,M0,den0,T,hs,G,C7,local7,g7,rev7local,lefts,rights,delta,args.multiplet_range_exclusion_generate,rangeexclusion=True)
        return
    if getattr(args,'multiplet_core_newton',False):
        from all_spin_pure_dual import scan_pure_dual
        scan_pure_dual(rdir,M0,den0,T,hs,G,C7,local7,g7,rev7local,lefts,rights,delta,args.multiplet_core_newton_generate,groupprimal=True,newtoncore=True)
        return
    if getattr(args,'multiplet_core_refine',False):
        from all_spin_pure_dual import scan_pure_dual
        scan_pure_dual(rdir,M0,den0,T,hs,G,C7,local7,g7,rev7local,lefts,rights,delta,args.multiplet_core_refine_generate,groupprimal=True,supportrefine=True,corerefine=True)
        return
    if getattr(args,'multiplet_support_refine',False):
        from all_spin_pure_dual import scan_pure_dual
        scan_pure_dual(rdir,M0,den0,T,hs,G,C7,local7,g7,rev7local,lefts,rights,delta,args.multiplet_support_refine_generate,groupprimal=True,supportrefine=True)
        return
    if getattr(args,'multiplet_energy_bound',False):
        from all_spin_pure_dual import scan_pure_dual
        scan_pure_dual(rdir,M0,den0,T,hs,G,C7,local7,g7,rev7local,lefts,rights,delta,args.multiplet_energy_bound_generate,groupprimal=True,energymode=True)
        return
    if getattr(args,'multiplet_mass_bound',False):
        from all_spin_pure_dual import scan_pure_dual
        scan_pure_dual(rdir,M0,den0,T,hs,G,C7,local7,g7,rev7local,lefts,rights,delta,args.multiplet_mass_bound_generate,groupprimal=True,massmode=True)
        return
    if getattr(args,'multiplet_triple_cover',False):
        from all_spin_pure_dual import scan_pure_dual
        scan_pure_dual(rdir,M0,den0,T,hs,G,C7,local7,g7,rev7local,lefts,rights,delta,args.multiplet_triple_cover_generate,groupprimal=True,triplecover=True)
        return
    if getattr(args,'multiplet_pair_cover',False):
        from all_spin_pure_dual import scan_pure_dual
        scan_pure_dual(rdir,M0,den0,T,hs,G,C7,local7,g7,rev7local,lefts,rights,delta,args.multiplet_pair_cover_generate,groupprimal=True,paircover=True)
        return
    if getattr(args,'multiplet_ring_response',False):
        from all_spin_pure_dual import scan_pure_dual
        scan_pure_dual(rdir,M0,den0,T,hs,G,C7,local7,g7,rev7local,lefts,rights,delta,args.multiplet_ring_response_generate,ringresponse=True)
        return
    if getattr(args,'multiplet_group_primal',False):
        from all_spin_pure_dual import scan_pure_dual
        scan_pure_dual(rdir,M0,den0,T,hs,G,C7,local7,g7,rev7local,lefts,rights,delta,args.multiplet_group_primal_generate,groupprimal=True)
        return
    if getattr(args,'multiplet_sector_primal',False):
        from all_spin_pure_dual import scan_pure_dual
        scan_pure_dual(rdir,M0,den0,T,hs,G,C7,local7,g7,rev7local,lefts,rights,delta,args.multiplet_sector_primal_generate,sectorprimal=True)
        return
    if getattr(args,'multiplet_cross_rank_two',False):
        from all_spin_pure_dual import scan_pure_dual
        scan_pure_dual(rdir,M0,den0,T,hs,G,C7,local7,g7,rev7local,lefts,rights,delta,args.multiplet_cross_rank_two_generate,crossranktwo=True)
        return
    if getattr(args,'multiplet_rank_two_nonaligned',False):
        from all_spin_pure_dual import scan_pure_dual
        scan_pure_dual(rdir,M0,den0,T,hs,G,C7,local7,g7,rev7local,lefts,rights,delta,args.multiplet_rank_two_nonaligned_generate,ranktwo=True,nonaligned=True)
        return
    if getattr(args,'multiplet_rank_two_dual',False):
        from all_spin_pure_dual import scan_pure_dual
        scan_pure_dual(rdir,M0,den0,T,hs,G,C7,local7,g7,rev7local,lefts,rights,delta,args.multiplet_rank_two_dual_generate,ranktwo=True)
        return
    if getattr(args,'multiplet_pure_separation',False):
        from all_spin_pure_dual import scan_pure_dual
        scan_pure_dual(rdir,M0,den0,T,hs,G,C7,local7,g7,rev7local,lefts,rights,delta,args.multiplet_pure_separation_generate,separation=True)
        return
    if getattr(args,'multiplet_full_pure_dual',False):
        from all_spin_pure_dual import scan_pure_dual
        scan_pure_dual(rdir,M0,den0,T,hs,G,C7,local7,g7,rev7local,lefts,rights,delta,args.multiplet_full_pure_dual_generate)
        return
    if getattr(args,'multiplet_escape_search',False):
        from escape_search import escape_search
        escape_search(rdir,M0,den0,T,C7,local7,g7,rev7local,lefts,rights,rev,G,Pexact,lowkeys,low_slices,cg,ire,iro,director,candidate)
        return
    if getattr(args,'multiplet_escape_preflight',False):
        from escape_preflight import escape_preflight
        escape_preflight(rdir,M0,den0,T,C7,local7,g7,rev7local,lefts,rights,rev,G,True)
        return
    if getattr(args,'multiplet_channel_price',False):
        from channel_pricing import price_channels
        price_channels(rdir,T,C7,local7,g7,rev7local,lefts,rights,rev,args.multiplet_channel_price_generate)
        return
    if getattr(args,'multiplet_annihilator',False):
        from pure_annihilator import pure_annihilator
        pure_annihilator(rdir,M0,den0,T,lowkeys,low_slices,cg,Pexact,ire,iro,args.multiplet_annihilator_generate)
        return
    if getattr(args,'multiplet_fusion',False):
        from fusion_multiplicity import run_fusion_multiplicity
        run_fusion_multiplicity(rdir,E,O,local7,args.multiplet_fusion_generate)
        return
    if getattr(args,'multiplet_rank_ceiling',False):
        from rank_ceiling import verify_rank_ceilings
        verify_rank_ceilings(rdir,M0,den0,T,lowkeys,args.multiplet_rank_ceiling_generate)
        return
    if getattr(args,'multiplet_sweep_boundary',False):
        from cone_boundary import boundary_audit
        boundary_audit(root,rdir,E,O,local7,args.multiplet_sweep_boundary_generate,sweep=True)
        return
    if getattr(args,'multiplet_boundary',False):
        from cone_boundary import boundary_audit
        boundary_audit(root,rdir,E,O,local7,args.multiplet_boundary_generate)
        return
    compress=getattr(args,'multiplet_compress',False)
    certgenerate=args.multiplet_generate
    prefix='strict_'
    if compress:
        from compression import run_compression
        certgenerate=args.multiplet_compress_generate
        candidate=run_compression(candidate,rdir,re,ro,ire,iro,director,base,lowkeys,certgenerate)
        if candidate is None:return
        prefix='compression_strict_'
    if getattr(args,'multiplet_cone',False):
        from inverse_cones import cone_candidate
        certgenerate=args.multiplet_cone_generate
        candidate=cone_candidate(candidate,rdir,T,Pexact,lowkeys,low_slices,cg,base,ire,iro,director,certgenerate)
        if candidate is None:return
        prefix='cone_strict_'
    if getattr(args,'multiplet_target_sweep',False):
        from target_sweep import sweep
        certgenerate=args.multiplet_target_sweep_generate
        candidate=sweep(candidate,rdir,T,Pexact,lowkeys,low_slices,cg,base,ire,iro,director,certgenerate)
        prefix='sweep_strict_'
    # Exact replay selected directions. Keep rational identities and physical
    # high-sector guard independent of optimizer. Certificate generation only
    # if the predeclared 2e-8 numerical gate passed.
    assert candidate['base']=='2026-12-27-schur29/pass29' and F(candidate['delta'])==delta
    choses=[]
    for stored in candidate['selected_directions']:
        spec={k:stored[k] for k in ['kind','index','even','odd']}
        d=director(spec);assert d[0]==stored;choses.append(d)
    xx=list(map(F,candidate['coefficients']))
    print('selected',candidate['selected'],len(xx),'numeric',candidate['minimum'],flush=True)
    if candidate['minimum']<2e-8:
        print('No candidate at predetermined margin gate; exact price result and bounded failure only.',flush=True);return
    target0=F(candidate.get('certificate_target','1/100000000'));ts=F(1,10**11);sf=2**47
    df=math.lcm(den0,*[(x/F(int(d[0]['denominator']))).denominator for x,d in zip(xx,choses)])
    fout=rdir/(prefix+'factors.npz');rout=rdir/(prefix+'result.json')
    facs={};loaded={} if certgenerate else dict(np.load(fout,allow_pickle=False))
    rec=[]
    for key in T:
        tt=T[key];n=np.sum(tt*tt,axis=0,dtype=np.int64);dim=len(n)
        sh=np.array([(int(a).bit_length()-1)//2 for a in n]);km=int(max(sh));mult=np.array([2**(km-int(s)) for s in sh],object)
        Q=M0[key]*(df//den0)
        if key in lowkeys:
            for x,d in zip(xx,choses):
                sc=x/F(int(d[0]['denominator']))*df;assert sc.denominator==1
                Q+=int(sc)*d[1][key]
        else:assert np.array_equal(Q*den0,M0[key]*df)
        Qs=Q*mult[:,None]*mult[None,:];qd=df*2**(2*km)
        Gnum=n.astype(object)*mult*mult;gd=2**(2*km);cd=math.lcm(qd,gd*target0.denominator,ts.denominator)
        assert (target0*F(cd,gd)).denominator==1
        P=Qs*(cd//qd)-np.diag(Gnum)*int(target0*F(cd,gd))-np.eye(dim,dtype=object)*int(ts*cd)
        label=f'J{key[0]}R{key[1]}'
        if certgenerate:
            L=np.linalg.cholesky(np.asarray(P,float)/float(cd));fa=np.rint(L*sf).astype(np.int64);facs[label]=fa
        else:fa=loaded[label]
        assert fa.shape==(dim,dim) and fa.dtype==np.int64
        res=P*sf**2-mm(fa,fa.T)*cd
        err=F(max(map(int,np.abs(res).sum(axis=1))),cd*sf**2);assert err<ts
        rec.append(dict(key=list(key),error=str(err),margin=str(ts-err),high_unchanged=key not in lowkeys))
        print('PASS exact ranked multiplet margin',key,float(ts-err),flush=True)
    report=dict(selected=candidate['selected'],target=str(target0),nonzero=sum(v!=0 for v in xx),old_terms=29,results=rec)
    if certgenerate:
        np.savez_compressed(fout,**facs);rout.write_text(json.dumps(report,indent=2)+'\n')
    else:assert report==json.loads(rout.read_text()) and set(loaded)=={f'J{k[0]}R{k[1]}' for k in T}
    print('PASS full 17-block physical margin with rank-one multiplicity dictionary',report['nonzero'], 'time',time.perf_counter()-tstart,flush=True)
run_rank_one_pricing()
