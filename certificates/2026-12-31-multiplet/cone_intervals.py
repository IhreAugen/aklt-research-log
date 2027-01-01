"""Exact inverse-cone scaling intervals / all-scale rejection of fixed directions.

Each active shifted baseline block has inertia (negative=1, zero=0).
A physical rank-one correction produces a rank-two update W K W^T,
K=[[0,c0*x],[c0*x,0]]. Positivity is equivalent to the 2x2 Schur
matrix being positive definite in an active block (or indefinite in a
positive base block). Entrywise outward bounds on Q=W^T A^-1 W yield
rational necessary/sufficient reciprocal-scale intervals.
"""
import numpy as np, math,json
from fractions import Fraction as F
from inertia_update import inertia_cert,rounded_solve,inverse_center

def ceil_sqrt(x,B=10**8):
    assert x>=0
    n=(x.numerator*B**2+x.denominator-1)//x.denominator
    k=math.isqrt(n);k+=k*k<n
    return F(k,B)
def floor_sqrt(x,B=10**8):
    assert x>=0
    return F(math.isqrt(x.numerator*B**2//x.denominator),B)
def interval_product(l,h,c):
    return sorted((l*c,h*c))
def intersection(A,B):
    if A is None:return B
    return max(A[0],B[0]),min(A[1],B[1])
def cuts(A,B):
    out=[]
    for lo,hi in A:
        l,h=B
        if h<=lo or l>=hi:out.append((lo,hi));continue
        if lo<l:out.append((lo,l))
        if h<hi:out.append((h,hi))
    return out
def enc(lh):return [str(x) for x in lh] if lh is not None else None

def verify_cone_intervals(rdir,M0,den0,T,lowkeys,low_slices,cg,Pexact,make_dir,candidate,generate):
    tau=F(1,10**8)
    basemeta=json.loads((rdir/'inertia_base.json').read_text());basestore=dict(np.load(rdir/'inertia_base.npz',allow_pickle=False));bases={}
    for k in lowkeys:
        tt=T[k];n=np.sum(tt*tt,axis=0,dtype=np.int64);sh=np.array([(int(a).bit_length()-1)//2 for a in n]);km=int(max(sh));mult=np.array([2**(km-int(s)) for s in sh],object)
        Qs=M0[k]*mult[:,None]*mult[None,:];qd=den0*2**(2*km)
        Gnum=n.astype(object)*mult*mult;gd=2**(2*km);cd=math.lcm(qd,gd*tau.denominator)
        A_num=Qs*(cd//qd)-np.diag(Gnum)*int(tau*F(cd,gd))
        label=f'J{k[0]}R{k[1]}'
        U,re=inertia_cert(A_num,cd,False,basestore[label]);Ai=F(re['metric'])/F(re['gap'])
        saved=next(x for x in basemeta['records'] if x['key']==list(k))
        assert re['negative']==saved['negative'] and Ai==F(saved['inverse_bound'])
        bases[k]=(A_num,cd,mult,2**km,Ai,re['negative'])
    assert sum(x[-1] for x in bases.values())==4 and all(x[-1] in (0,1) for x in bases.values())
    cone=json.loads((rdir/'inverse_cone_candidate.json').read_text())
    assert cone['minimum']>=2e-8
    frozen=[('adaptive_'+str(i),d) for i,d in enumerate(candidate['selected_directions'])]
    frozen.append(('balanced',candidate['results']['balanced']['directions'][0]))
    sp=json.loads((rdir/'sharp_price.json').read_text())
    frozen.append(('sharp_old_dual',make_dir(dict(kind='sharp_old_dual',index=0,even=sp['even'],odd=sp['odd']))[0]))
    frozen.append(('inverse_cone',cone['direction']))
    out=rdir/'cone_intervals.json';af=rdir/'cone_interval_solves.npz'
    old={} if generate else json.loads(out.read_text())
    zs={} if generate else dict(np.load(af,allow_pickle=False))
    allreport=[]
    for name,d in frozen:
        verified=make_dir({k:d[k] for k in ('kind','index','even','odd')})[0];assert verified==d
        ue=np.array(d['even'],object);vo=np.array(d['odd'],object)
        ne=int(d['norm_even2']);no=int(d['norm_odd2']);norme=math.isqrt(ne);norme+=norme**2<ne;normo=math.isqrt(no);normo+=normo**2<no
        outer=None;inner=None;forbidden=[];direct_reject=False;records=[]
        for key,(A_num,cd,mult,scale,Ai,nneg) in bases.items():
            sl=low_slices[key];m,gamma=cg[key[0]]
            e=Pexact['L','E',m][sl]@ue;o=Pexact['L','O',m][sl]@vo
            assert e.any() and o.any() # all seven frozen directions in this fixture
            colnum=[e*mult,o*mult];coldens=[scale*norme,scale*normo];wd=math.lcm(*coldens)
            W=np.stack([x*(wd//dd) for x,dd in zip(colnum,coldens)],axis=1)
            c0=F(-2*gamma*norme*normo,int(d['denominator']))
            label=name+f'_J{key[0]}R{key[1]}'
            if generate:
                Z,zd=rounded_solve(A_num,cd,W,wd);zs[label]=Z
            else:
                rr=next(v for rr in old['directions'] if rr['name']==name for v in rr['records'] if v['key']==list(key));zd=rr['solve_denominator'];Z=zs[label]
            Qm,qd,err,r2=inverse_center(A_num,cd,W,wd,Z,zd,Ai)
            q=[F(int(Qm[i,j]),qd) for i,j in [(0,0),(1,1),(0,1)]]
            a,b,c=[(v-err,v+err) for v in q]
            rec=dict(key=list(key),base_negative=nneg,q_center=list(map(str,q)),error=str(err),solve_denominator=zd,residual_frobenius2=str(r2),c0=str(c0))
            if nneg:
                # SPD Schur diagonal requires q11<0 and q22<0.
                if a[0]>=0 or b[0]>=0:
                    direct_reject=True;rec['all_scale_diagonal_reject']=True
                else:
                    # Necessary outer interval: both actual diagonals negative,
                    # and actual |offdiag| <= sqrt(q11*q22) <= sqrt(a_lo*b_lo).
                    smax=ceil_sqrt(a[0]*b[0])
                    bound=interval_product(-c[1]-smax,-c[0]+smax,c0)
                    rec['necessary_reciprocal']=enc(bound)
                    outer=intersection(outer,bound)
                    if a[1]<0 and b[1]<0:
                        smin=floor_sqrt(a[1]*b[1])
                        safe=interval_product(-c[0]-smin,-c[1]+smin,c0)
                        # The unscaled interval may itself be empty. Preserve
                        # its emptiness rather than sorting a reversed interval.
                        if -c[0]-smin>=-c[1]+smin:safe=(F(1),F(0))
                        rec['sufficient_reciprocal']=enc(safe)
                        inner=intersection(inner,safe)
                    else:inner=(F(1),F(0))
            else:
                # Positive base implies Q PSD; outside the outward possible
                # determinant-nonnegative band, the small Schur has inertia 1/1.
                smax=ceil_sqrt(max(F(0),a[1])*max(F(0),b[1]))
                ban=interval_product(-c[1]-smax,-c[0]+smax,c0)
                rec['positive_base_forbidden_outer']=enc(ban);forbidden.append(ban)
            records.append(rec)
        nofit=bool(direct_reject or outer is not None and outer[0]>=outer[1])
        safe=[] if inner is None or inner[0]>=inner[1] or direct_reject else [inner]
        for ban in forbidden:safe=cuts(safe,ban)
        # Exclude zero reciprocal (corresponds to no finite coefficient).
        safe=cuts(safe,(F(0),F(0)))
        row=dict(name=name,records=records,necessary_outer=enc(outer),all_scale_rejected=nofit,sufficient_intervals=[enc(x) for x in safe])
        if name=='inverse_cone':
            z=1/F(cone['coefficient']);assert any(lo<z<hi for lo,hi in safe) and not nofit
            lo,hi=next((lo,hi) for lo,hi in safe if lo<z<hi)
            # Two rational interior reciprocal endpoints yield a proved
            # continuous scale interval, not just the winning point.
            z1=(lo+z)/2;z2=(hi+z)/2
            assert z1*z2>0
            row['selected_reciprocal']=str(z);row['certified_scale_interval']=enc(sorted((1/z1,1/z2)))
        else:assert nofit,('expected frozen all-scale rejection',name,outer)
        allreport.append(row)
        print('exact reciprocal cone',name,'all-scale rejected',nofit,'necessary outer',list(map(float,outer)) if outer else None,
              'safe intervals',[list(map(float,r)) for r in safe],flush=True)
    direct=dict(target=str(tau),directions=allreport,old_direction_count=len(frozen)-1)
    if generate:
        np.savez_compressed(af,**zs);out.write_text(json.dumps(direct,indent=2)+'\n')
    else:assert old==direct
    print('PASS exact all-real-scale rejection of',len(frozen)-1,'fixed rank-one controls and sufficient interval for new rank-one direction',flush=True)
