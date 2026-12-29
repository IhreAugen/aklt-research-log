"""Interior affine segment boundary test, no new high-block factorization.
Replays exact common high guard from --hull-repair before doing any line test.
All line points are computed as exact convex combinations of the same vertices.
"""
t_scan=time.perf_counter()
lines=[('pass29','fail5'),('pass29','fail6'),('pass31','fail6')]
def mix_array(X,xd,Y,yd,t):
    d=math.lcm(xd,yd)*t.denominator
    f=(1-t)*F(d,xd);g=t*F(d,yd)
    assert f.denominator==g.denominator==1
    return X*int(f)+Y*int(g),d
def classify(key,start,end,t):
    lb,ub,dat=scan_data[key]
    A0,ad0,z0,zd0,a0=dat[start]; A1,ad1,z1,zd1,a1=dat[end]
    A,ad=mix_array(A0,ad0,A1,ad1,t);z,zd=mix_array(z0,zd0,z1,zd1,t);a=(1-t)*a0+t*a1
    # Affine guard was proved for all four vertices and thus for this point.
    rden=math.lcm(zd,ad*xden)
    zc=z*(rden//zd);mul=rden//(ad*xden)
    X=np.zeros(len(z),dtype=object);first_scalar=None;first_sec=None
    record=None
    for it in range(33):
        r=zc-(A@X)*mul
        rr=F(int(r@r),rden*rden)
        U=a-2*F(int(z@X),zd*xden)+F(int(X@A@X),ad*xden*xden)
        lo=U-rr/lb
        ar=F(int(r@A@r),ad*rden*rden)
        sec=U-(1/lb+1/ub)*rr+ar/(lb*ub)
        assert lo<=sec<=U
        state=lambda l:'positive' if l>0 else ('negative' if U<0 else 'unresolved')
        astate,bstate=state(lo),state(sec)
        if astate!='unresolved' and first_scalar is None:first_scalar=it
        if bstate!='unresolved' and first_sec is None:first_sec=it
        record=dict(key=list(key),status=bstate,first_scalar=first_scalar,first_secant=first_sec,iteration=it,lower_scalar=str(lo),lower_secant=str(sec),upper=str(U))
        if first_scalar is not None:break
        if it<32:
            if rr==0:break
            # Exact steepest-descent step in preconditioned coordinates, then
            # round to a dyadic lattice and recompute the residual from scratch.
            omega=rr/ar
            X=X+np.array([round_rat(int(v)*omega.numerator*xden,rden*omega.denominator) for v in r],dtype=object)
    return record
def test_point(start,end,t):
    assert 0<=t<=1
    rows=[classify(k,start,end,t) for k in sorted(scan_data)]
    ss=[r['status'] for r in rows]
    status='negative' if 'negative' in ss else ('positive' if all(v=='positive' for v in ss) else 'unresolved')
    return dict(t=str(t),status=status,blocks=rows)
results=[]
for start,end in lines:
    lo,hi=F(0),F(1)
    tests=[test_point(start,end,lo),test_point(start,end,hi)]
    assert tests[0]['status']=='positive' and tests[1]['status']=='negative'
    # Fixed budget; if a midpoint is unresolved, stop rather than guess.
    for _ in range(20):
        mid=(lo+hi)/2;r=test_point(start,end,mid);tests.append(r)
        if r['status']=='positive':lo=mid
        elif r['status']=='negative':hi=mid
        else:break
    result=dict(start=start,end=end,positive_to=str(lo),negative_from=str(hi),width=str(hi-lo),tests=tests)
    results.append(result)
    print('HULL segment',start,end,'bracket',float(lo),float(hi),'width',float(hi-lo),'tested',len(tests),flush=True)
n_secant=sum(b['first_secant'] is not None and (b['first_scalar'] is None or b['first_secant']<b['first_scalar']) for r in results for t in r['tests'] for b in t['blocks'])
n_checks=sum(len(t['blocks']) for r in results for t in r['tests'])
out=dict(results=results,secant_earlier=n_secant,block_checks=n_checks)
f=p/'hull_scan_result.json'
if args.scan_generate:f.write_text(json.dumps(out,indent=2)+'\n')
else:assert out==json.loads(f.read_text())
print('PASS exact frozen segment scans',n_secant,'secant earlier /',n_checks,'block tests, seconds',time.perf_counter()-t_scan,flush=True)
