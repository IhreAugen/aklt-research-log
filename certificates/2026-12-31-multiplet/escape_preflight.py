"""Numeric preflight: can adjacent-spin pricing make a rank-one j=1 repair plausible?

No certificate is accepted here. The exact generator checks only symmetry,
support and the priced-direction construction. Subsequent optimization must
verify the entire matrix at a fixed target.
"""
import numpy as np,json
from fractions import Fraction as F
from scipy.linalg import eigh
from channel_pricing import price_channels

def escape_preflight(rdir,M0,den0,T,C7,local7,g7,rev7local,lefts,rights,rev,G,generate):
    channels=price_channels(rdir,T,C7,local7,g7,rev7local,lefts,rights,rev,False)
    base={}
    corr={}
    for k,B in T.items():
        n=np.sum(B*B,axis=0,dtype=np.int64);base[k]=np.asarray(M0[k],float)/float(den0)/np.sqrt(n[:,None]*n[None,:])
    for j,(E,O,d) in channels.items():
        ue=np.array(d['even'],object);vo=np.array(d['odd'],object)
        den=int(d['normalization']);sc=3 if j==2 else 1
        comps={}
        for m in E:
            comps[m]={}
            for side,idx in [('L',lefts),('R',rights)]:
                u=E[m][idx,:].astype(object)@ue;v=O[m][idx,:].astype(object)@vo
                assert not (u@G.astype(object)).any() and not(v@G.astype(object)).any()
                comps[m][side]=(u,v)
            assert np.array_equal(comps[m]['L'][0][rev],comps[m]['R'][0]) and np.array_equal(comps[m]['L'][1][rev],-comps[m]['R'][1])
        blocks={}
        for k,B in T.items():
            n=np.sum(B*B,axis=0,dtype=np.int64);raw=np.zeros((len(n),len(n)),object)
            for m in E:
                w=sc if m==0 else 1
                for side,sg in [('L',-1),('R',1)]:
                    u,v=comps[m][side];e=B.astype(object).T@u;o=B.astype(object).T@v
                    raw+=sg*w*(np.outer(e,o)+np.outer(o,e))
            if not abs(j-1)<=k[0]<=j+1:assert not raw.any()
            blocks[k]=np.asarray(raw,float)/float(den*sc)/np.sqrt(n[:,None]*n[None,:])
        corr[j]=blocks
    target=2e-6
    obstruction=F(json.loads((rdir/'pure_annihilator.json').read_text())['exact_rayleigh'])
    tests=[]
    for j,(_,_,row) in channels.items():
        xmin=(target-float(obstruction))/float(F(row['exact_price']))
        for factor in [1.1,2.,4.,8.,16.,32.]:
            x=xmin*factor
            if x>.01:continue
            vals=[]
            for k in T:
                Q=base[k]+x*corr[j][k]
                count=min(2,len(Q))
                ev=eigh(Q,subset_by_index=[0,count-1],eigvals_only=True)
                vals.append(dict(key=list(k),minimum=float(ev[0]),negatives_lower_at_target=int(sum(ev<target))))
            admissible=all(v['negatives_lower_at_target']<=1 if v['key'][0]<=2 else v['negatives_lower_at_target']==0 for v in vals)
            rec=dict(j=j,factor=factor,coefficient=x,admissible_for_single_j1_rank_one_necessary_index=admissible,minimum=min(v['minimum'] for v in vals),negative_sector_count=sum(v['negatives_lower_at_target']>0 for v in vals),sectors=vals)
            tests.append(rec)
            print('adjacent escape preflight',j,factor,'x',x,'index eligible',admissible,'negative sectors',rec['negative_sector_count'],'min',rec['minimum'],flush=True)
    data=dict(target=target,kind='numerical proposals only; index screening is not sufficient',results=tests)
    (rdir/'escape_preflight.json').write_text(json.dumps(data,indent=2)+'\n')
    return channels,base,corr,tests
