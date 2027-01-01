"""Independent high-resolution rounding of the frozen physical pricing oracle.

The adaptive search deliberately retains its original coarse integer directions.
This separate check only tightens the two-sided bound on the frozen dual price;
it is not a claim about the full nonlinear feasibility optimization.
"""
import numpy as np, math, json
from fractions import Fraction as F
def sharp_price(A,common,ge,go,ire,iro,us,vhs,upper,bestunit,rdir,generate):
    output=rdir/'sharp_price.json'
    if generate:
        e=ire@us[:,0];o=iro@vhs[0]
        e=np.rint(e/np.max(np.abs(e))*10**9).astype(np.int64).tolist()
        o=np.rint(o/np.max(np.abs(o))*10**9).astype(np.int64).tolist()
    else:
        saved=json.loads(output.read_text())
        e,o=saved['even'],saved['odd']
    ee=np.array(e,object);oo=np.array(o,object)
    ne=int(ee@ge@ee);no=int(oo@go@oo)
    assert ne>0 and no>0
    norm2=ne*no;rootnorm=math.isqrt(norm2);rootnorm+=rootnorm**2<norm2
    den=2*rootnorm
    resp=abs(F(int(ee@A@oo),common*den))
    ratio=resp/(upper/2)
    assert F(99999,100000)<ratio<=1
    assert resp**2>bestunit[0]
    result=dict(even=e,odd=o,denominator=str(den),norm_even2=str(ne),norm_odd2=str(no),
                exact_lower=str(resp),exact_upper=str(upper/2),exact_fraction_of_upper=str(ratio),
                fraction=float(ratio),unit_improvement=float(resp)/math.sqrt(float(bestunit[0])))
    if generate:output.write_text(json.dumps(result,indent=2)+'\n')
    else:assert saved==result
    print('PASS sharp frozen physical price',float(ratio),'times upper,',result['unit_improvement'],'times best normalized matrix unit',flush=True)
