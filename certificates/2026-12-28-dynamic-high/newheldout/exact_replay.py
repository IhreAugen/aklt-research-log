"""Replay all distinct positive candidates, not just the best; no search at replay."""
from pathlib import Path
from fractions import Fraction as F
import json,sys,hashlib,subprocess
HERE=Path(__file__).resolve().parent
groups={}
for path in sorted(HERE.glob('candidate_*.json')):
    obj=json.loads(path.read_text())
    key=hashlib.sha256(json.dumps(obj['coefficients']).encode()).hexdigest()
    groups.setdefault(key,[]).append(path.name)
out=[]
for i,aliases in enumerate(groups.values()):
    dest=HERE/'factors'/f'factor_{i}'
    args=[sys.executable,str(HERE/'exact_certificate.py')]
    if '--build' in sys.argv:args+=['--build',str(HERE/aliases[0]),str(dest)]
    else:args+=[str(dest)]
    raw=subprocess.check_output(args,text=True);result=json.loads(raw)
    assert result['active']==10 and result['word_slots']==12
    cert=json.loads((dest/'certificate.json').read_text())
    for a in aliases:
        assert list(map(F,cert['coefficients']))==list(map(F,json.loads((HERE/a).read_text())['coefficients']))
    (dest/'verify.log').write_text(raw)
    out.append(dict(path=str(dest.relative_to(HERE)),aliases=aliases,result=result))
    print(i,aliases,result['lifted_margin_decimal'],flush=True)
(HERE/'exact_replay.json').write_text(json.dumps(out,indent=2)+'\n')
print('PASS exact unique candidates',len(out))
