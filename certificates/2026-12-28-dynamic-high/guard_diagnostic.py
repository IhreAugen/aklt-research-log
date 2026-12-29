"""Post-hoc diagnostic: actual guard-satisfying lower bound, not counted in matched repair."""
from guarded_repair import *
old=json.loads((OLD/'comparison.json').read_text()); rows=[]
for r in old['results']:
    if r['best_eigenvalue']>THRESH:continue
    pair=r['pair'];keep=[i for i in range(len(p.words)) if i not in pair];c=np.array([float(F(x)) for x in r['coefficients']])
    bs=anchor_blocks(c,keep);A,B,_,_=model_cuts(bs,np.zeros(len(keep)),0,initial=True)
    lim=[(max(-1,(-1-c[i])/STEP),min(1,(1-c[i])/STEP)) for i in keep]+[(None,.01*SCALE)]
    hist=[];best=-1e99;actualbest=None
    for rd in range(25):
        res=linprog(np.r_[np.zeros(len(keep)),-1.],A_ub=A,b_ub=B,bounds=lim,method='highs')
        if not res.success:break
        trial=c.copy();trial[keep]+=STEP*res.x[:-1];trial=np.round(trial,10);x=(trial[keep]-c[keep])/STEP
        A2,B2,hmin,lmin=model_cuts(bs,x,res.x[-1]);A.extend(A2);B.extend(B2)
        v=float(full(trial)[0][0])
        if hmin>=1-THETA-1e-8 and lmin>best:best=lmin;actualbest=v
        hist.append(dict(round=rd+1,high_min=hmin,lower_min=lmin,actual=v,lp=float(res.x[-1]/SCALE)))
        if best>THRESH:break
    row=dict(pair=pair,history=hist,best_guarded_lower=best,actual_at_best=actualbest,guarded_positive=bool(best>THRESH))
    print(pair,row['best_guarded_lower'],actualbest,row['guarded_positive'],len(hist),flush=True)
    rows.append(row)
(HERE/'guard_diagnostic.json').write_text(json.dumps(rows,indent=2)+'\n')
