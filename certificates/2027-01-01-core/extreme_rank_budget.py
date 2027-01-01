"""Pataki rank-count benchmark with the exact sector-wise range caps.
The standard bound is on extreme points, not each arbitrary optimum.
Finite DP exactly maximizes rank budgets over admissible integer allocations;
it does not claim the maximizers are feasible AKLT states.
"""
from pathlib import Path
import json,argparse
import numpy as np

def run():
    root=Path(__file__).parent
    caps=json.loads((root/'range_exclusion.json').read_text())['sectors']
    cover=json.loads((root/'support_cover.json').read_text())
    # 7 local spin/parity crossing channels, potentially some redundant.
    M=sum(a*b for a,b in [(15,20),(48,42),(51,54),(45,39),(24,25),(12,9),(3,3)])+1
    assert M==7543
    essential={tuple(x)for x in cover['essential_sectors']}
    extras=[{tuple(x)for x in cl}for cl in cover.get("additional_sector_clauses",[cover["must_include_one_additional_sector_from"]])]
    nflags=1<<len(extras);finalflag=nflags-1
    def maximize(physical):
        # DP flag for having at least one of the additional sectors.
        dp=np.full((nflags,M+1),-10**8,np.int32);dp[0,0]=0
        history=[]
        for row in caps:
            k=tuple(row['key']);cap=row['extremal_rank_upper'];atleast=int(k in essential)
            w=2*k[0]+1 if physical else 1
            nxt=np.full_like(dp,-10**8);choice=np.full((nflags,M+1),-1,np.int16);prevflag=np.full((nflags,M+1),-1,np.int8)
            for r in range(atleast,cap+1):
                cost=r*(r+1)//2
                if cost>M:break
                for flag in range(nflags):
                    nf=flag | (sum((1<<j)for j,ex in enumerate(extras)if k in ex)if r>0 else 0)
                    candidate=dp[flag,:M+1-cost]+w*r
                    dst=nxt[nf,cost:];good=(candidate>dst)&(candidate>-10**7)
                    dst[good]=candidate[good];choice[nf,cost:][good]=r;prevflag[nf,cost:][good]=flag
            dp=nxt;history.append((choice,prevflag))
        i=int(np.argmax(dp[finalflag]));value=int(dp[finalflag,i]);flag=finalflag;cost=i;ranks=[]
        for ch,fl in reversed(history):
            r=int(ch[flag,cost]);assert r>=0
            ranks.append(r);flag=int(fl[flag,cost]);cost-=r*(r+1)//2
        ranks=ranks[::-1];assert flag==0 and cost==0
        actual=sum((2*x['key'][0]+1 if physical else 1)*r for x,r in zip(caps,ranks))
        assert actual==value and sum(r*(r+1)//2 for r in ranks)==i
        return dict(objective='physical_twirl_rank'if physical else'multiplicity_rank',upper=value,constraint_budget_used=i,
                    extremal_integer_allocation=[dict(key=x['key'],rank=r)for x,r in zip(caps,ranks)])
    r=dict(scope='Pataki bound for every extreme optimal real symmetry-averaged dual (at least one exists on compact optimal face). Exact finite DP of necessary rank inequalities only. Allocations are not physical witnesses.',
           equality_count_upper=M,results=[maximize(False),maximize(True)])
    return r
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--generate',action='store_true');a=p.parse_args()
    f=Path(__file__).with_suffix('.json');r=run()
    if a.generate:f.write_text(json.dumps(r,indent=2)+'\n')
    else:assert r==json.loads(f.read_text())
    print('PASS extreme rank budget',[(x['objective'],x['upper'])for x in r['results']])
