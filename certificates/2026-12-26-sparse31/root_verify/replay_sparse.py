"""Independent replay of today's factors and exact held-out counterexamples.
Does not import numerical search, eigenvectors, or anchor_compare.
"""
from pathlib import Path
from fractions import Fraction as F
import json,sys,subprocess,hashlib
import sympy as sy
base=Path(__file__).resolve().parent;rep=base/'replay';sys.path.insert(0,str(rep))
import replay_exact as independent
ver=rep/'prior/reference/scripts/verify_primal_exact_binary64.py'
ref=rep/'prior/reference/certificates/2026-12-08-03500357'; delta=F('3500357/10000000')
reference=independent.cs[1:]+[1+independent.cs[0]]
# Use exact validator that rebuilds the full M=0 matrix.
for f,zeros in [(ref,[]),(base/'omit16',[16]),(base/'omit13_16_17',[13,16,17]),(base/'omit13_16_17_28',[13,16,17,28])]:
 d=json.loads((f/'certificate.json').read_text());assert F(d['delta'])==delta; c=list(map(F,d['coefficients'][1:]))+[1+F(d['coefficients'][0])];assert [i for i,x in enumerate(c) if not x]==zeros
 assert d['basis_words']==independent.words and len(c)==35
 x=json.loads(subprocess.check_output([sys.executable,'-B',str(ver),str(f)],text=True));assert x['status']=='PASS exact primal' and F(x['lifted_margin'])>0
 print('PASS exact primal',len(c)-len(zeros),'nonzero directions',str(delta),'lifted_margin',x['lifted_margin_decimal'],flush=True)

def value(e,c):
 r=independent.replay(e);return (r['b0']+sum((cc-rr)*dd for cc,rr,dd in zip(c,reference,r['ds'])))*e['normsq']
doc=json.loads((base/'exact_low_holdout.json').read_text())
for case in doc['cases']:
 c=list(map(F,case['coefficients_absolute']));assert [i for i,x in enumerate(c) if not x]==case['omit'];l=case['low_vectors'];assert len(l)==4
 diag=[value(e,c) for e in l];M=[[F(0) for j in range(4)] for i in range(4)];
 for i in range(4):M[i][i]=diag[i]
 for rec in case['sum_vectors']:
  i,j=rec['indices'];e=rec['entry'];assert e['v']==[x+y for x,y in zip(l[i]['v'],l[j]['v'])];M[i][j]=M[j][i]=(value(e,c)-diag[i]-diag[j])/2
 minors=[F(str(sy.Matrix([[sy.Rational(x) for x in r[:k]] for r in M[:k]]).det())) for k in range(1,5)];assert min(minors)>0 and list(map(str,minors))==case['leading_minors']
 v=case['heldout'];negative=value(v,c);assert negative<0 and str(negative)==case['heldout_expectation_unnormalized'];ray=negative/v['normsq'];assert str(ray)==case['heldout_rayleigh']
 print('PASS positive exact 4x4 compression, negative full Rayleigh',case['omit'],float(ray),flush=True)
