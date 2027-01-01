"""Bounded adjacent-channel then inverse-cone search, no exact positive claim."""
from fractions import Fraction as F
import json
from escape_preflight import escape_preflight
from inverse_cones import cone_candidate

def escape_search(rdir,M0,den0,T,C7,local7,g7,rev7local,lefts,rights,rev,G,Pexact,lowkeys,low_slices,cg,ire,iro,director,candidate):
    channels,base,corr,tests=escape_preflight(rdir,M0,den0,T,C7,local7,g7,rev7local,lefts,rights,rev,G,True)
    target=2e-6;results=[]
    for i,test in enumerate(tests):
        if not test['admissible_for_single_j1_rank_one_necessary_index']:continue
        j=test['j'];x=F(int(round(test['coefficient']*10**12)),10**12)
        b={k:base[k]+float(x)*corr[j][k] for k in lowkeys}
        f=f'escape_case_{i:02d}.json'
        out=cone_candidate(candidate,rdir,T,Pexact,lowkeys,low_slices,cg,b,ire,iro,director,True,tau=target,filename=f)
        data=json.loads((rdir/f).read_text())
        rec=dict(j=j,adjacent_coefficient=str(x),target=target,file=f,status='numeric_candidate_only' if out else 'bounded_search_failure',
                 minimum=data.get('minimum',0.),even_count=sum(v['accepted'] for v in data['even_sign_patterns']),odd_count=sum(v['accepted'] for v in data['odd_sign_patterns']),overlapping_pairs=data['overlapping_pairs'])
        if out:rec.update(j1_direction=out['selected_directions'][0],j1_coefficient=out['coefficients'][0])
        results.append(rec)
        print('adjacent plus j1 cone',rec['j'],float(x),rec['status'],rec['minimum'],rec['overlapping_pairs'],flush=True)
    result=dict(target=target,scope='numeric only, same frozen old baseline, one fixed priced j=0 or j=2 channel plus one j=1 inverse-cone direction',cases=results)
    (rdir/'escape_search.json').write_text(json.dumps(result,indent=2)+'\n')
