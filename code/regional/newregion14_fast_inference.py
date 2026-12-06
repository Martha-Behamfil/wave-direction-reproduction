"""Cache overlapping h9 histories; preserve each169h window's float32 rolling sums."""
import numpy as np
from e23_replay import load_feature_pipeline
from newregion14_shared import ExtendedRegionalPredictor,R,P,O,write


class FastExtendedRegionalPredictor(ExtendedRegionalPredictor):
    def __init__(self):
        super().__init__()
        self.h9=load_feature_pipeline(R/'handoff_e23_20261104/01_original_scripts/e23_ours_full.py',P/'regional_grid_meta.npz',P,
                                     self.pipe.DATA,variant='h9',substep=1)
        self.enabled=True;self.cache=None

    def features(self,row):
        if not self.enabled:return super().features(row)
        if self.cache is None or not self.cache[0]<=row<self.cache[1]:
            lo=row;hi=min(lo+96,len(self.feat));start=lo-168
            a=np.asarray(self.feat[start:hi],dtype=np.float32)
            assert np.isfinite(a).all(),'Fast path requires the previously verified finite raw fields'
            rec=dict(doy=self.doy[start:hi],hour=self.hour[start:hi],u=a[:,:,2],v=a[:,:,3],true={})
            for v,j in zip(('mwd','mdww','mdts'),(0,4,6)):
                rec['true'][v]=(np.rad2deg(np.arctan2(a[:,:,j],a[:,:,j+1]))%360).astype(np.float32)
            F=self.h9.build_feats(rec,0)[168:].copy()
            s,c=self.h9.sc_of(rec,0)
            # A long float32 cumsum has different rounding. Rebuild ONLY the4
            # rolling columns with each exact169h origin, including x[0] prefix.
            for value,offset in ((s,0),(c,1)):
                windows=np.lib.stride_tricks.sliding_window_view(value,169,axis=0).transpose(0,2,1)
                cc=np.cumsum(np.concatenate((windows[:,:1,:],windows),axis=1),axis=1)
                for w,column in ((24,69),(72,71)):
                    F[:,:,column+offset]=(cc[:,-1,:]-cc[:,-1-w,:])/w
            um=np.nanmean(a[:,:,2].astype(float),axis=1);vm=np.nanmean(a[:,:,3].astype(float),axis=1)
            means=[]
            for w in (24,72,168):
                for value in (um,vm):
                    windows=np.lib.stride_tricks.sliding_window_view(value,169)
                    means.append(windows[:,-w:].mean(axis=1))
            t=np.arange(lo,hi)
            slow=np.stack(means+[means[0]-means[4],means[1]-means[5],np.sin(2*np.pi*self.doy[t]/365.25),np.cos(2*np.pi*self.doy[t]/365.25),np.ones(len(t))],axis=1)
            self.cache=(lo,hi,F,slow)
        lo,hi,F,slow=self.cache;f=F[row-lo]
        return f,slow[row-lo],np.isfinite(f).all(1),None

    def independent_gate(self):
        self.enabled=False
        inherited=super().independent_gate()
        self.enabled=True
        original=ExtendedRegionalPredictor();maxF=0.;maxP=0.;maxSlow=0.;checks=0
        for lo in (43824,48000,52608,65580):
            for delta in (0,17,95):
                row=lo+delta
                if row>=len(self.feat):continue
                f,s,_,_=self.features(row);fo,so,_,_=original.features(row)
                df=float(np.max(np.abs(f-fo[:,:271])));ds=float(np.max(np.abs(s-so)))
                assert df==0.,(row,df)
                p,b,season,v=self.predict_missing(row);po,bo,seas0,vo=original.predict_missing(row)
                dp=float(np.abs((p-po+180)%360-180).max())
                assert dp<1e-8 and np.array_equal(v,vo)
                maxF=max(maxF,df);maxP=max(maxP,dp);maxSlow=max(maxSlow,ds);checks+=p.size
        result=dict(status='batched_feature_backend_independent_equivalence_passed',h9_features_bitwise_equal=True,
                    max_feature_delta=maxF,max_prediction_delta_deg=maxP,max_slow_feature_delta=maxSlow,
                    checked_predictions=checks,earlier_independent_gate=inherited,
                    rule='96issue cache;169h window-specific float32 rolling sums exactly restored; no model/sample/protocol change')
        write(O/'fast_backend_gate.json',result)
        return result


if __name__=='__main__':
    import json
    print(json.dumps(FastExtendedRegionalPredictor().independent_gate()),flush=True)
