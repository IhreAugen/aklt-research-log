"""Dynamic multi-mode Schur cuts vs matched local full-spectrum LP.
All candidate search here is numerical; independently verify positive candidates.
"""
from pathlib import Path
import json,time,sys
from fractions import Fraction as F
import numpy as np
from scipy.linalg import eigh
from scipy.optimize import linprog
HERE=Path(__file__).resolve().parent
OLD=HERE.parent/'2026-12-27-schur29/heldout'
sys.path.insert(0,str(OLD));import pilot as p
STEP=.02;THETA=.5;LOW=.003;SCALE=1e4;ROUND=12;REBASE=3;THRESH=1e-7

def full(c):
    return p.spec(c,k=3)

def anchor_blocks(c,keep):
    result=[]
    for b in p.blocks:
        M=b['A']+np.tensordot(c,b['Ds'],axes=1)
        ev,V=eigh(M);k=int(np.sum(ev<=LOW));lo=V[:,:k];hi=V[:,k:]
        D=b['Ds'][keep]*STEP
        # Use direct projections, not assumed exact zeros, except whitening high center
        dl=np.array([lo.T@A@lo for A in D])
        if len(ev[k:]):
            wh=hi/np.sqrt(ev[k:])[None,:]
            dh=np.array([wh.T@A@wh for A in D])
            R0=wh.T@M@lo;dr=np.array([wh.T@A@lo for A in D])
        else:
            dh=np.empty((len(keep),0,0));R0=np.empty((0,k));dr=np.empty((len(keep),0,k))
        result.append(dict(label=b['label'],k=k,h=len(ev)-k,lo=np.diag(ev[:k]),dl=dl,dh=dh,R0=R0,dr=dr))
    return result

def lowcut(b,x,u):
    L=b['lo']+np.tensordot(x,b['dl'],axes=1);R=b['R0']+np.tensordot(x,b['dr'],axes=1)
    v=R@u;val=float(u@L@u-v@v/(1-THETA))
    g=np.array([u@d@u for d in b['dl']])-2*np.array([v@(d@u) for d in b['dr']])/(1-THETA)
    return val,g

def model_cuts(bs,x,z,initial=False):
    A=[];B=[];hmin=1e99;lmin=1e99
    for b in bs:
        if b['h']:
            H=np.eye(b['h'])+np.tensordot(x,b['dh'],axes=1)
            e,U=eigh(H);hmin=min(hmin,float(e[0]))
            for l,u in zip(e,U.T):
                if l < 1-THETA-1e-8:
                    a=np.array([u@q@u for q in b['dh']])
                    A.append(np.r_[-a,0.]);B.append(THETA)
        if b['k']:
            L=b['lo']+np.tensordot(x,b['dl'],axes=1);R=b['R0']+np.tensordot(x,b['dr'],axes=1)
            E,U=eigh(L-(R.T@R)/(1-THETA));lmin=min(lmin,float(E[0]))
            for e,u in zip(E,U.T):
                if initial or e*SCALE < z-1e-7:
                    val,g=lowcut(b,x,u);A.append(np.r_[-SCALE*g,1.]);B.append(SCALE*(val-g@x))
    return A,B,hmin,lmin

def direct_cuts(c0,keep,S):
    B,C=p.cuts(S);v=B+C@c0;return np.column_stack((-SCALE*STEP*C[:,keep],np.ones(len(v)))),SCALE*v

def run(c,keep,arm):
    hist=[];c=c.copy();S=full(c);actual=S[0][0];calls=1;best=c.copy();start=actual
    for reb in range(REBASE):
        c0=c.copy();start_reb=actual
        lim=[(max(-1,(-1-c0[i])/STEP),min(1,(1-c0[i])/STEP)) for i in keep]+[(None,.01*SCALE)]
        if arm=='direct':
            A,B=direct_cuts(c0,keep,S);A=list(A);B=list(B)
            bs=None;klist=[]
        else:
            bs=anchor_blocks(c0,keep);klist=[dict(label=b['label'],k=b['k'],high=b['h']) for b in bs if b['k']]
            if not klist:break
            A,B,_,_=model_cuts(bs,np.zeros(len(keep)),0,initial=True)
        bestS=S;bestc=c0.copy()
        for rd in range(ROUND):
            res=linprog(np.r_[np.zeros(len(keep)),-1.],A_ub=A,b_ub=B,bounds=lim,method='highs')
            if not res.success:
                hist.append(dict(rebase=reb+1,round=rd+1,lp_status=int(res.status),status=str(res.message),low=klist));break
            x=res.x[:-1];trial=c0.copy();trial[keep]+=STEP*x;trial=np.round(trial,10)
            x=(trial[keep]-c0[keep])/STEP
            SS=full(trial);calls+=1;v=float(SS[0][0])
            record=dict(rebase=reb+1,round=rd+1,pred=float(res.x[-1]/SCALE),actual=v,cuts=len(B),low=klist)
            if arm=='guarded':
                A2,B2,hmin,lmin=model_cuts(bs,x,res.x[-1])
                record.update(high_whitened_min=hmin,schur_lower_min=lmin,guard_pass=bool(hmin>=1-THETA-1e-7),model_pass=bool(lmin>=res.x[-1]/SCALE-1e-9))
                A.extend(A2);B.extend(B2)
            else:
                A2,B2=direct_cuts(c0,keep,SS);A.extend(A2);B.extend(B2)
            hist.append(record)
            if v>actual:actual=v;bestS=SS;bestc=trial.copy()
            if v>THRESH:
                return dict(initial=start,actual=v,status='numeric positive',full_calls=calls,history=hist,coef=[str(F(round(float(t)*10**10),10**10)) for t in trial])
        c=bestc;S=bestS;best=c.copy()
        if actual<=start_reb+1e-10:break
    return dict(initial=start,actual=actual,status='bounded nonpositive',full_calls=calls,history=hist,coef=[str(F(round(float(t)*10**10),10**10)) for t in best])

if __name__=='__main__':
    old=json.loads((OLD/'comparison.json').read_text())
    results=[]
    for r in old['results']:
        if r['best_eigenvalue']>THRESH:continue
        pair=r['pair'];keep=[i for i in range(len(p.words)) if i not in pair];c=np.array(list(map(lambda x:float(F(x)),r['coefficients'])))
        row=dict(pair=pair,old=r['repair'])
        for arm in ('direct','guarded'):
            ans=run(c,keep,arm);row[arm]=ans
            print(pair,arm,ans['initial'],ans['actual'],ans['full_calls'],ans['status'],flush=True)
            if ans['status']=='numeric positive':
                path=HERE/('candidate_'+arm+'_'+'_'.join(map(str,pair))+'.json')
                path.write_text(json.dumps(dict(words=p.words,coefficients=ans['coef'],delta=str(p.delta)),indent=2)+'\n')
        results.append(row)
        (HERE/'comparison.json').write_text(json.dumps(results,indent=2)+'\n')
