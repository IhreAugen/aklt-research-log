"""Generate candidate Cholesky factors; independent exact verifier certifies."""
from pathlib import Path
import sys,json
from fractions import Fraction as F
import numpy as np
from scipy.linalg import cholesky,eigh
base=Path(__file__).resolve().parent
src=base.parent/'root_verify';sys.path.insert(0,str(src/'replay'))
import anchor_compare as a
doc=json.loads((src/'exact_low_holdout.json').read_text())
lv=doc['cases'][0]['low_vectors'];assert all(c['low_vectors']==lv for c in doc['cases'])
P=np.array([e['v'] for e in lv],dtype=np.float64).T
P=P/np.linalg.norm(P,axis=0)
penalty=F(1,10000)
gamma=F(1,1000000)
D=np.array(a.Ds+[a.Z])
cases=[('fail5',doc['cases'][0]['coefficients_absolute']),('fail6',doc['cases'][1]['coefficients_absolute'])]
ref=json.loads((src/'omit13_16_17_28/certificate.json').read_text())
cases.append(('pass31',ref['coefficients'][1:]+[str(1+F(ref['coefficients'][0]))]))
for name,coeff in cases:
    c=list(map(F,coeff));cf=np.array(list(map(float,c)))
    Q=a.A+np.tensordot(cf,D,axes=(0,0))+a.P_G*.01+float(penalty)*P@P.T
    Q=(Q+Q.T)/2
    mineig=eigh(Q,subset_by_index=[0,0],eigvals_only=True)[0];print(name,'numerical augmented min',mineig,flush=True)
    assert mineig>float(gamma)
    sd=2**45;L=np.rint(cholesky(Q-float(gamma)*np.eye(len(Q)),lower=True)*sd).astype(np.int64)
    d=base/name;d.mkdir(exist_ok=True);np.savez_compressed(d/'factor.npz',L=L)
    cert=dict(a.cert);cert.update(coefficients=[str(c[34]-1)]+list(map(str,c[:34])),shift=str(gamma),factor_denominator=sd,penalty=str(penalty),low_vectors=[e['v'] for e in lv],low_norms=[e['normsq'] for e in lv])
    (d/'certificate.json').write_text(json.dumps(cert))
