"""Candidate generator; the original independently archived verifier performs exact proof."""
import sys,json,subprocess
from fractions import Fraction as F
from pathlib import Path
import numpy as np
from scipy.linalg import cholesky
base=Path(__file__).resolve().parent; rep=base/'replay';sys.path.insert(0,str(rep))
import anchor_compare as a
# Candidate format: absolute coefficients in word order, then absolute anchor coefficient.
name=sys.argv[1];d=base/name;d.mkdir(exist_ok=True)
if len(sys.argv)>2:c=list(map(F,json.loads(Path(sys.argv[2]).read_text())['coefficients_absolute']))
else:
    c=list(map(F,a.cert['coefficients'][1:]))+[1+F(a.cert['coefficients'][0])]; c[16]=F(0)
assert len(c)==35
cf=np.array(list(map(float,c)));D=np.array(a.Ds+[a.Z]);
Q=a.A+np.tensordot(cf,D,axes=(0,0))+a.P_G*.01
Q=(Q+Q.T)/2
vals=a.spec(cf[:34],cf[34],1);min_eig=vals[0][0];print('min_eig',min_eig,'zeros',[i for i,x in enumerate(c) if not x],flush=True)
assert min_eig>1e-10
# Positive shift below minimum; rational residual verifier is the authority.
tau=F(str(float(min_eig)/2)).limit_denominator(10**14)
sd=2**45
f=cholesky(Q-float(tau)*np.eye(len(Q)),lower=True)
L=np.rint(f*sd).astype(np.int64);assert np.max(abs(L))<2**48
np.savez_compressed(d/'factor.npz',L=L)
cert=dict(a.cert);cert.update(coefficients=[str(c[34]-1)]+list(map(str,c[:34])),shift=str(tau),factor_denominator=sd,row_error='0')
(d/'certificate.json').write_text(json.dumps(cert,indent=2)+'\n')
# Compute candidate residual with original verifier (except recorded-error match, not the positivity condition).
# Set root explicitly to archive reference, rather than alter the original script.
ver=rep/'prior/reference/scripts/verify_primal_exact_binary64.py'
code=ver.read_text().replace('assert err==F(cand[\'row_error\'])','').replace('root=Path(__file__).resolve().parents[1]',f'root=Path({str(rep/"prior/reference")!r})')
proc=subprocess.run([sys.executable,'-B','-c',code,str(d)],text=True,capture_output=True,check=True)
print('first residual',proc.stdout,flush=True); log=json.loads(proc.stdout)
cert['row_error']=log['row_error']; (d/'certificate.json').write_text(json.dumps(cert,indent=2)+'\n')
# Unmodified original verifier, independent matrix assembly & exact dyadic residual check.
proc=subprocess.run([sys.executable,'-B',str(ver),str(d)],text=True,capture_output=True,check=True)
(d/'verify_exact.log').write_text(proc.stdout);print(proc.stdout,flush=True)
assert json.loads(proc.stdout)['status']=='PASS exact primal'
