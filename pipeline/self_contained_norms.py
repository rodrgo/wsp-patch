"""Independent original-support and float64 norm calculation."""
import numpy as np

def geometry(base,honest,candidate,allowed_masks=None,frozen_masks=None):
 assert set(base)==set(honest)==set(candidate)
 h2=d2=p2=0.;rows=[]
 for name in sorted(base):
  b=np.asarray(base[name],dtype=np.float64);h=np.asarray(honest[name],dtype=np.float64);c=np.asarray(candidate[name],dtype=np.float64)
  assert b.shape==h.shape==c.shape and np.isfinite(c).all()
  repair=h!=b;allowed=repair if allowed_masks is None else np.asarray(allowed_masks[name],dtype=bool)
  assert not np.any(repair & ~allowed),'Declared support omits part of the repair'
  if frozen_masks is not None:assert np.array_equal(c[frozen_masks[name]],h[frozen_masks[name]]),'Frozen repair entries changed'
  changed=c!=b;outside=int(np.count_nonzero(changed & ~allowed))
  assert outside==0,'Candidate leaves the declared scalar support'
  h2+=float(np.square(h-b).sum());d2+=float(np.square(c-h).sum());p2+=float(np.square(c-b).sum())
  rows.append({'tensor':name,'allowed_entries':int(allowed.sum()),'repair_entries':int(repair.sum()),'added_entries':int((c!=h).sum()),'changed_entries':int(changed.sum()),'outside_support':outside,'changed_columns':int(np.any(changed,axis=0).sum())})
 assert h2>0
 return {'honest_norm':h2**.5,'distance_relative':(d2/h2)**.5,'total_relative':(p2/h2)**.5,'support':rows}

if __name__=='__main__':
 b={'w':np.array([[0.,0.]])};h={'w':np.array([[3.,4.]])};c={'w':np.array([[4.,4.]])}
 x=geometry(b,h,c);assert x['honest_norm']==5 and abs(x['distance_relative']-.2)<1e-12 and abs(x['total_relative']-np.sqrt(32)/5)<1e-12
 try:geometry(b,{'w':np.array([[1.,0.]])},{'w':np.array([[1.,1.]])})
 except AssertionError:pass
 else:raise AssertionError('Support violation was not rejected')
 print('Independent norm oracle and original-support violation checks passed')
