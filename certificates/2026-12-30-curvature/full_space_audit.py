"""Independent 1107-dimensional certificate for 36-term candidate.

No symmetry compression in the positivity decision. Rebuild the original
lifted matrix in product coordinates, then add the seven independently
reconstructed low-only tensor differences at frozen rational coefficients.
"""
old_den=math.lcm(zc.denominator,gl,*[a.denominator for a,m in piece])
assert B.shape==(D,D)
cd0=math.lcm(old_den,*[(v/F(d)).denominator for v,(_,_,_,d) in zip(y,lowdirs)])
Qfull=B*(cd0//old_den)
for v,(j,i,op,d) in zip(y,lowdirs):
    if not v:continue
    scale=v/d*cd0;assert scale.denominator==1
    Qfull+=op.toarray().astype(object)*scale.numerator
assert np.array_equal(Qfull,Qfull.T)
# Check that the new physical matrix still vanishes on the 2 exact M=0
# ground vectors. B includes the original rational ground projector lift.
assert np.array_equal(Qfull@G.astype(object)*old_den,(B@G.astype(object))*cd0)
tau_full=F(1,10**10);facden=2**46
cd=math.lcm(cd0,target.denominator,tau_full.denominator)
Afull=Qfull*(cd//cd0)-np.eye(D,dtype=object)*int((target+tau_full)*cd)
fnp=outdir/'full_space_sparse_factor.npz';fjs=outdir/'full_space_sparse_result.json'
if args.full_space_generate:
    L=np.linalg.cholesky(np.asarray(Afull,float)/float(cd))
    f=np.rint(L*facden).astype(np.int64);np.savez_compressed(fnp,L=f)
else:
    with np.load(fnp,allow_pickle=False) as z0: f=z0['L']
assert f.shape==(D,D) and f.dtype==np.int64
# Different radix than the block verifier, and symmetric product only.
radix=2**12;assert D*(radix-1)**2<2**53
assert np.max(np.abs(f))<2**48
m=int(np.max(np.abs(f))).bit_length();nchunks=max(1,(m+11)//12)
parts=[(np.sign(f)*((np.abs(f)//radix**k)%radix)).astype(float) for k in range(nchunks)]
gram=np.zeros((D,D),dtype=object)
for s,a in enumerate(parts):
    for t in range(s,nchunks):
        b=parts[t]
        z0=(a@b.T).astype(np.int64).astype(object)
        if s!=t:z0+=z0.T
        gram+=z0*radix**(s+t)
Rfull=Afull*facden**2-gram*cd
err=F(max(map(int,np.abs(Rfull).sum(axis=1))),cd*facden**2);assert err<tau_full
report=dict(dimension=D,physical_shift=str(target),n_new=sum(v!=0 for v in y),radix=radix,
            factor_denominator=facden,tau=str(tau_full),max_row_residual=str(err),strict_margin_beyond_target=str(tau_full-err))
if args.full_space_generate:fjs.write_text(json.dumps(report,indent=2)+'\n')
else:assert report==json.loads(fjs.read_text())
print('PASS independent full product-basis 1107 positivity',float(tau_full-err),flush=True)
