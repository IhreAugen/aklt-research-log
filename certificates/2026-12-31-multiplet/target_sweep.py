"""Held fixed baseline/rank bound; finite target grid, not a global rank-one optimizer."""
import json
from fractions import Fraction as F
from inverse_cones import cone_candidate

def sweep(candidate,rdir,T,Pexact,lowkeys,low_slices,cg,base,ire,iro,director,generate):
    fp=rdir/'target_sweep.json'
    # Explicit deterministic grid; the last point is certified excluded by
    # rank_ceiling, not inferred from failure of a numerical search.
    grid=list(map(F,['2e-8','5e-8','1e-7','2e-7','4e-7','8e-7','1e-6','1.5e-6','2e-6','2.5e-6','2.8e-6','2.9e-6']))
    ceiling=next(x for x in json.loads((rdir/'rank_ceiling.json').read_text())['results'] if x['rank']==1)
    upper=F(ceiling['threshold'])
    records=[];passed=[]
    for i,t in enumerate(grid):
        file=f'target_sweep_{i:02d}.json'
        if t>=upper:
            records.append(dict(target=str(t),status='universal_rank_one_excluded',rank_ceiling=str(upper)))
            continue
        out=cone_candidate(candidate,rdir,T,Pexact,lowkeys,low_slices,cg,base,ire,iro,director,generate,tau=float(t),filename=file)
        data=json.loads((rdir/file).read_text())
        rec=dict(target=str(t),status='candidate_gate_pass' if out else 'bounded_search_no_gate_pass',minimum=data.get('minimum',0.),
                 even_sign_count=sum(v['accepted'] for v in data['even_sign_patterns']),odd_sign_count=sum(v['accepted'] for v in data['odd_sign_patterns']),overlapping_pairs=data['overlapping_pairs'],file=file)
        records.append(rec)
        if out:passed.append((t,out))
        print('target sweep',rec,flush=True)
    assert passed
    t,out=max(passed,key=lambda x:x[0])
    result=dict(records=records,selected_target=str(t),selection='largest predefined grid level whose best numeric margin exceeds 1.05 times that level (and 2e-8 absolute floor)',universal_rank_ceiling=str(upper))
    if generate:fp.write_text(json.dumps(result,indent=2)+'\n')
    else:assert result==json.loads(fp.read_text())
    return dict(out,selected='inverse_cone_grid_rank_one',certificate_target=str(t))
