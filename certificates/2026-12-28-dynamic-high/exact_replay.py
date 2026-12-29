"""Build optional dyadic factors and independently replay each unique numerical success."""
from pathlib import Path
import json,sys,hashlib,subprocess
from fractions import Fraction as F
HERE=Path(__file__).resolve().parent
ORIGINAL=HERE.parent/'2026-12-27-schur29/heldout/exact_certificate.py'
data=json.loads((HERE/'comparison.json').read_text());groups={}
for r in data:
    for arm in ('direct','guarded'):
        if r[arm]['status']!='numeric positive':continue
        pair='_'.join(map(str,r['pair']));path=HERE/('candidate_'+arm+'_'+pair+'.json')
        obj=json.loads(path.read_text())
        key=hashlib.sha256(json.dumps(obj['coefficients']).encode()).hexdigest()
        groups.setdefault(key,dict(file=path.name,aliases=[]))['aliases'].append([arm,r['pair']])
out=[]
for i,(k,g) in enumerate(groups.items()):
    dst=HERE/'factors'/('factor_'+str(i))
    args=[sys.executable,str(ORIGINAL)]
    if '--build' in sys.argv:args+=['--build',str(HERE/g['file']),str(dst)]
    else:args += [str(dst)]
    raw=subprocess.check_output(args,text=True)
    result=json.loads(raw)
    assert result['status']=='PASS exact held-out PVBS primal'
    assert result['active']==10 and result['word_slots']==12
    cert=json.loads((dst/'certificate.json').read_text())
    for arm,pair in g['aliases']:
        obj=json.loads((HERE/('candidate_'+arm+'_'+'_'.join(map(str,pair))+'.json')).read_text())
        assert cert['words']==obj['words'] and list(map(F,cert['coefficients']))==list(map(F,obj['coefficients']))
    (dst/'verify.log').write_text(raw)
    out.append(dict(path=str(dst.relative_to(HERE)),aliases=g['aliases'],file=g['file'],result=result))
    print(i,g['aliases'],result['lifted_margin_decimal'],flush=True)
(HERE/'exact_replay.json').write_text(json.dumps(out,indent=2)+'\n')
print('PASS all unique exact heldout factors',len(out))
