"""Exact finite support-pattern coverage from checked positive groups.
Groups at higher delta remain positive at target because P>=0. Components
with disjoint local-response channels have independent constraints and may
be checked separately. This combinatorial replay does not re-solve SDPs.
"""
import json,argparse
from pathlib import Path
from fractions import Fraction as F
from itertools import combinations

def run():
    root=Path(__file__).parent;old=root.parent/'2026-12-31-multiplet'
    t=F(350124,10**6)
    independent=json.loads((old/'sector_independent_primal.json').read_text())
    assert independent['success_count']==17 and F(independent['target_delta'])>=t
    keys=[tuple(r['key'])for r in independent['sectors']]
    channels={tuple(r['key']):{x['j']for x in r['channels']}for r in independent['sectors']}
    known=[{k}for k in keys];sources=[]
    for nm in ('group_primal','pair_cover','triple_cover','support_refine'):
        obj=json.loads((old/(nm+'.json')).read_text());assert F(obj['target_delta'])>=t
        a=[set(map(tuple,r['group']))for r in obj['trials']if r['status']=='exact_positive']
        known+=a;sources.append(dict(source=nm,positive_groups=len(a)))
    core=json.loads((root/'exclusive_core_certificate.json').read_text());assert F(core['target_delta'])==t
    assert all(F(x['exact_scaled_margin'])>0 for x in core['full_block_checks']+core['kernel_checks'])
    known.append(set(map(tuple,core['core'])));sources.append(dict(source='exclusive_core_certificate',positive_groups=1))
    comp=json.loads((root/'core_completion.json').read_text());assert F(comp['target_delta'])==t
    assert all(F(x['exact_scaled_margin'])>0 for x in comp['checks'])
    known.append(set(map(tuple,comp['positive_group'])));sources.append(dict(source='core_completion',positive_groups=1))
    fcomp=root/'four_completion.json'
    completion_group=set(map(tuple,comp['positive_group']))
    if fcomp.exists():
        fc=json.loads(fcomp.read_text());assert F(fc['target_delta'])==t
        assert all(F(x['exact_scaled_margin'])>0 for x in fc['checks'])
        completion_group=set(map(tuple,fc['positive_group']))
        known.append(completion_group);sources.append(dict(source='four_completion',positive_groups=1))
    f=root/'four_core_J0plus.json'
    if f.exists():
        q=json.loads(f.read_text())
        if q['trials'][0]['status']=='exact_positive':
            # pseudo J2+ E/O restrictions both proved; reconstruct key.
            group={tuple(x[:2])for x in q['trials'][0]['group']}
            known.append(group);sources.append(dict(source='four_core_J0plus',positive_groups=1))
    clauses=[set(keys)-completion_group]
    for fn in sorted(root.glob("leaf_scan_*.json")):
        if fn.stem.endswith("_trace"):continue
        q=json.loads(fn.read_text());assert F(q["target_delta"])==t
        row=q["trials"][0]
        if row["status"]!="exact_positive":continue
        g={tuple(x["key"]) for x in row["blocks"]}
        assert all(F(x["exact_scaled_margin"])>0 for x in row["blocks"])
        known.append(g);clauses.append(set(keys)-g)
        sources.append(dict(source=fn.stem,positive_groups=1))
    def comps(s):
        todo=set(s);ret=[]
        while todo:
            fr={todo.pop()};grp=set(fr)
            while fr:
                nxt={k for k in todo if any(channels[k]&channels[h] for h in fr)}
                todo-=nxt;grp|=nxt;fr=nxt
            ret.append(grp)
        return ret
    def covered(s):
        s=set(s)
        if any(s<=g for g in known):return True
        cs=comps(s)
        return len(cs)>1 and all(any(c<=g for g in known)for c in cs)
    rows=[]
    for n in (1,2,3,4,5):
        ss=list(combinations(keys,n));bad=[s for s in ss if not covered(s)]
        row=dict(size=n,total=len(ss),covered=len(ss)-len(bad),uncovered=len(bad),
                 uncovered_groups=[list(map(list,s))for s in bad] if n<=4 else None)
        rows.append(row);print('size',n,'covered',row['covered'],'of',row['total'],flush=True)
    assert rows[2]['uncovered']==0 and rows[3]['covered']>=2374
    essential=[list(k)for k in keys if covered(set(keys)-{k})]
    remaining=[k for k in keys if k not in completion_group]
    assert not any(tuple(k)in remaining for k in essential) and remaining
    mandatory=set(map(tuple,essential));other=[k for k in keys if k not in mandatory]
    extras=[s for n in range(1,len(other)+1)for s in combinations(other,n)if all(set(s)&cl for cl in clauses)]
    physical_lower=sum(2*k[0]+1 for k in mandatory)+min(sum(2*k[0]+1 for k in s)for s in extras)
    minimum_sectors=len(mandatory)+min(map(len,extras))
    return dict(target_delta=str(t),sources=sources,essential_sectors=essential,coverage=rows,minimum_distinct_sectors=minimum_sectors,must_include_one_additional_sector_from=[list(k)for k in remaining],additional_sector_clauses=[[list(k)for k in keys if k in cl]for cl in clauses],physical_twirled_rank_lower=physical_lower,
                scope='All support patterns of real ground-projected symmetry-averaged duals at quotient <=.350124 covered by exact common-group positive certificates or disjoint channel components. Uncovered means not yet excluded, not feasible. For extreme optima, disconnected support cannot yield improvement over its independent components.')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--generate',action='store_true');a=p.parse_args()
    f=Path(__file__).with_suffix('.json');r=run()
    if a.generate:f.write_text(json.dumps(r,indent=2)+'\n')
    else:assert r==json.loads(f.read_text())
    print('PASS exact combinatorial support coverage')
