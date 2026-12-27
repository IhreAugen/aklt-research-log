"""Exact verification entrypoint. Does not import ranking/optimization code or rerun searches."""
import json,sys,os,subprocess,hashlib
from fractions import Fraction as F
from pathlib import Path
here=Path(__file__).resolve().parent
root=here.parents[1]
prior=here.parent/'2026-12-26-sparse31'
def check_manifest(folder):
    for line in (folder/'SHA256SUMS').read_text().splitlines():
        digest,name=line.split('  ',1)
        assert hashlib.sha256((folder/name).read_bytes()).hexdigest()==digest,(folder,name)
check_manifest(here)
check_manifest(prior/'root_verify')
check_manifest(prior/'high_audit')
env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
assert not sys.flags.optimize
def run(path,*args):
    return subprocess.check_output([sys.executable,'-B',str(path),*map(str,args)],env=env,text=True)
# Rebuild high complement and previously archived failure/positive controls.
s=run(prior/'high_audit/replay.py');print(s,end='')
assert 'CONCLUSION: low and high strictly positive' in s
cert=json.loads((here/'pass29/certificate.json').read_text())
assert F(cert['delta'])==F(3500357,10000000)
coeff=[F(x) for x in cert['coefficients'][1:]]+[1+F(cert['coefficients'][0])]
assert [i for i,x in enumerate(coeff) if not x]==[13,16,17,25,28,31] and len(coeff)==35
r=json.loads(run(root/'scripts/verify_primal_exact_binary64.py',here/'pass29'))
assert r['status']=='PASS exact primal' and F(r['lifted_margin'])>0
assert r['row_error']==json.loads((here/'pass29/verify_exact.log').read_text())['row_error']
print('PASS exact 29 active directions; strict margin',r['lifted_margin_decimal'])
# Bind the one shortlisted repair to this exact certificate; do not equate floating ranking with proof.
rep=json.loads((here/'matched_repair.json').read_text())
positive=[v for v in rep['results'] if v['status']=='numeric candidate']
assert len(positive)==1 and positive[0]['pair']==[25,31]
assert list(map(F,positive[0]['coefficients_absolute']))==coeff
# Exact residual reconstruction from frozen rounded high corrections.
s=run(here/'schur_residual.py','--replay');print(s,end='')
assert 'PASS: exact residual enclosure on all three frozen matrices' in s
# Independent solved-chain test.
pv=json.loads(run(here/'pvbs_fixture.py'))
assert pv==json.loads((here/'pvbs_fixture.json').read_text())
assert pv['status']=='PASS all exact fixture checks'
assert sum(c['adjacent_principal_minors'] for c in pv['cases'])==1275
print('PASS PVBS: 1275 minors, 5 endpoint/dual checks, 20 ring and 20 open exact fixtures')
s=run(here/'heldout/replay.py');print(s,end='')
assert 'PASS held-out comparison exact positives' in s
print('PASS all exact AKLT certificate and PVBS acceptance checks')
