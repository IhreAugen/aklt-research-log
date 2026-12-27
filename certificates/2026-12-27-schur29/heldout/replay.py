"""Replay only exact proofs and frozen candidate bindings, not numerical optimization."""
import json,subprocess,sys,os
from pathlib import Path
from fractions import Fraction as F
root=Path(__file__).resolve().parent
assert not sys.flags.optimize
env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
def run(path,*args):return json.loads(subprocess.check_output([sys.executable,'-B',str(root/path),*map(str,args)],env=env,text=True))
a=run('adjacent_control.py');assert a==json.loads((root/'adjacent_control.json').read_text())
print('PASS adjacent projector baseline 1/25, min-eigenvector witness,',a['principal_minors'],'minors')
b=run('exact_certificate.py',root/'baseline_exact')
assert b==json.loads((root/'baseline_exact.log').read_text()) and b['active']==12
print('PASS exact 12-direction baseline δ=3/50, margin',b['lifted_margin_decimal'])
comp=json.loads((root/'comparison.json').read_text())
d={tuple(r['pair']):r for r in comp['results']}
pos={}
for pair,r in d.items():
    if r['best_eigenvalue']>1e-7: coeff=r['coefficients']
    elif r['repair']['status']=='numeric positive':coeff=r['repair']['coefficients']
    else:continue
    name='candidate_'+'_'.join(map(str,pair))
    p=root/'exact_candidates'/name
    cert=json.loads((p/'certificate.json').read_text())
    assert cert['coefficients']==coeff and cert['words']==json.loads((root/'baseline.json').read_text())['words']
    assert [i for i,x in enumerate(coeff) if F(x)==0]==list(pair)
    v=run('exact_certificate.py',p)
    assert v==json.loads(p.with_suffix('.log').read_text()) and v['active']==10 and v['dimension']==243
    pos[pair]=v
    print('PASS exact candidate',list(pair),'margin',v['lifted_margin_decimal'])
assert len(pos)==7
counts={k:sum(tuple(x) in pos for x in g) for k,g in comp['rank'].items()}
assert counts==dict(magnitude=5,diagonal=3,coupling=3)
print('PASS held-out comparison exact positives',counts,'(7 unique 10-word certificates)')
