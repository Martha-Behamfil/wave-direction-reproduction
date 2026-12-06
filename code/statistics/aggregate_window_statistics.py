"""Paired block bootstrap from per-issue error totals and actual sample counts."""
import numpy as np

def bootstrap_totals(error_difference_totals,counts,issue,block_hours=168,anchor=210384,B=20000,seed=20261104):
    x=np.asarray(error_difference_totals,dtype=np.float64)
    n=np.asarray(counts,dtype=np.int64)
    t=np.asarray(issue,dtype=np.int64)
    assert x.ndim==2 and x.shape[0]==len(n)==len(t)
    assert np.isfinite(x).all() and (n>0).all()
    ids,inv=np.unique((t-anchor)//block_hours,return_inverse=True)
    assert len(ids)>=2
    sums=np.zeros((len(ids),x.shape[1]),np.float64)
    np.add.at(sums,inv,x)
    sizes=np.bincount(inv,weights=n)
    point=sums.sum(0)/sizes.sum()
    rng=np.random.default_rng(seed)
    boot=np.empty((B,x.shape[1]),np.float64)
    for lo in range(0,B,500):
        hi=min(lo+500,B)
        draw=rng.integers(0,len(ids),(hi-lo,len(ids)))
        boot[lo:hi]=sums[draw].sum(1)/sizes[draw].sum(1)[:,None]
    p=np.minimum(1.,2*(np.minimum((boot<=0).sum(0),(boot>=0).sum(0))+1)/(B+1))
    return dict(point=point,ci=np.percentile(boot,[2.5,97.5],axis=0).T,p=p,n_blocks=len(ids))
