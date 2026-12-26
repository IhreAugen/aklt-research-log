"""Replay against exact archived Dec26 sparse31 base (extract sibling root_verify/)."""
from pathlib import Path
from fractions import Fraction as F
import json, subprocess, sys
if not __debug__:
    raise RuntimeError('Run with assertions enabled')
base=Path(__file__).resolve().parent
src=base.parent/'root_verify'
doc=json.loads((src/'exact_low_holdout.json').read_text())
ref=json.loads((src/'omit13_16_17_28/certificate.json').read_text())
cases=[('fail5',doc['cases'][0]['coefficients_absolute']),('fail6',doc['cases'][1]['coefficients_absolute']),('pass31',ref['coefficients'][1:]+[str(1+F(ref['coefficients'][0]))])]
# Exact low compression/full Rayleigh and positive control from base replay.
subprocess.run([sys.executable,'-B',str(src/'replay_sparse.py')],check=True)
for name,coeff in cases:
    p=base/name;cert=json.loads((p/'certificate.json').read_text())
    c=list(map(F,cert['coefficients'][1:]))+[1+F(cert['coefficients'][0])]
    assert c==list(map(F,coeff))
    assert F(cert['delta']) == F(ref['delta']) == F(3500357, 10000000)
    assert cert['basis_words'] == ref['basis_words']
    for original in doc['cases']:
        assert cert['low_vectors'] == [entry['v'] for entry in original['low_vectors']]
    out=json.loads(subprocess.check_output([sys.executable,'-B',str(base/'verify.py'),str(p)],text=True))
    assert out['status']=='PASS exact high complement'
    assert F(out['lifted_margin'])>F(9,10000000)
    assert out==json.loads((p/'replay.log').read_text())
    print(name,'PASS exact complement gamma=9e-7',out['lifted_margin_decimal'],flush=True)
print('CONCLUSION: low and high strictly positive for both failed proposals; full quadratic form negative, so off-diagonal coupling is decisive for this exact split.')
