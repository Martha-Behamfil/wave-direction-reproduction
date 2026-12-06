"""Frozen missing-lead inference, reusing accepted regional preprocessing."""
from pathlib import Path
import hashlib,json
import numpy as np
from newregion_full_reanalysis_test import FrozenRegionalPredictor,calendar
from newregion_fit_preprocessing import interpolate
from e23_replay import load_feature_pipeline

R=Path(__file__).resolve().parents[1]
P=R/'newregion_formal_v1';O=R/'newregion_formal_v2_14lead'
MISSING=[1,3,360,540,720,4320]
ALL_LEADS=[1,3,6,12,24,48,72,120,168,240,360,540,720,4320]
OLD_LEADS=[6,12,24,48,72,120,168,240]
LONG_LEADS=[120,168,240,360,540,720,4320]


def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,d):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.part')
    tmp.write_text(json.dumps(d,ensure_ascii=False,indent=2),encoding='utf-8');tmp.replace(p)
def err(a,b):return np.abs((np.asarray(a,dtype=float)-b+180)%360-180)


class ExtendedRegionalPredictor(FrozenRegionalPredictor):
    def __init__(self):
        super().__init__()
        self.newmodels={};self.model_files={};self.season={}
        self.selection=read(P/'short_selected_1_3/selection_complete.json')
        assert not self.selection['test_observations_read'] and self.selection['no_refit_on_validation']
        for x in self.selection['selected']:
            path=P/'short_selected_1_3'/x['file'];assert sha(path)==x['sha256']
            w=np.load(path,allow_pickle=False)['W'].copy();assert w.shape==(self.n,271,2)
            self.newmodels[x['lead']]=(x['design'],w);self.model_files[str(path)]=sha(path)
        long=read(P/'slow_selected_extended/training_selection_complete.json')
        assert not long['test_observations_read']
        for folder in ('slow_selected','slow_selected_extended'):
            for x in read(P/folder/'training_selection_complete.json')['models']:
                path=P/folder/x['file'];assert sha(path)==x['sha256']
                self.model_files[str(path)]=sha(path)
                w=np.load(path,allow_pickle=False)['W'].copy()
                if x['features']=='season3':self.season[x['lead']]=w
                elif x['lead'] in MISSING:self.newmodels[x['lead']]=('slow11',w)
        assert sorted(self.newmodels)==MISSING and sorted(self.season)==LONG_LEADS

    def base(self,rows):
        times=np.datetime64('2019-01-01T00','h')+np.atleast_1d(rows).astype('timedelta64[h]')
        d,h=calendar(times);db,hb=self.meta['doy_bins'],self.meta['hour_bins']
        s=interpolate(d,h,self.table['m0_s_mwd'],db,hb)
        c=interpolate(d,h,self.table['m0_c_mwd'],db,hb)
        return np.rad2deg(np.arctan2(s,c))%360

    def features(self,row):
        a=np.asarray(self.feat[row-168:row+1],dtype=np.float32)
        assert a.shape==(169,self.n,8)
        rec=dict(doy=self.doy[row-168:row+1],hour=self.hour[row-168:row+1],u=a[:,:,2],v=a[:,:,3],true={})
        for v,j in zip(('mwd','mdww','mdts'),(0,4,6)):
            rec['true'][v]=(np.rad2deg(np.arctan2(a[:,:,j],a[:,:,j+1]))%360).astype(np.float32)
        F=self.pipe.build_feats(rec,0)[-1]
        ready=np.isfinite(a).all((0,2))&np.isfinite(F).all(1)
        um=np.nanmean(a[:,:,2].astype(float),axis=1);vm=np.nanmean(a[:,:,3].astype(float),axis=1)
        means=[x[-w:].mean() for w in (24,72,168) for x in (um,vm)]
        slow=np.array(means+[means[0]-means[4],means[1]-means[5],np.sin(2*np.pi*self.doy[row]/365.25),np.cos(2*np.pi*self.doy[row]/365.25),1.])
        return F,slow,ready,rec

    @staticmethod
    def rotate(sc,base):
        b=np.deg2rad(base)
        return np.rad2deg(np.arctan2(np.sin(b)*sc[:,1]+np.cos(b)*sc[:,0],np.cos(b)*sc[:,1]-np.sin(b)*sc[:,0]))%360

    def predict_missing(self,row):
        F,slow,ready,_=self.features(row)
        prediction=np.empty((self.n,len(MISSING)));bases=np.empty_like(prediction)
        for j,L in enumerate(MISSING):
            b=self.base(row+L)[0];bases[:,j]=b;design,W=self.newmodels[L]
            if design=='slow11':sc=np.einsum('f,pfq->pq',slow,W)
            else:sc=np.einsum('pf,pfq->pq',F[:,:271].astype(float),W.astype(float))
            prediction[:,j]=self.rotate(sc,b) if design in ('slow11','B') else np.rad2deg(np.arctan2(sc[:,0],sc[:,1]))%360
        seasonal=np.empty((self.n,len(LONG_LEADS)))
        for j,L in enumerate(LONG_LEADS):
            sc=np.einsum('f,pfq->pq',slow[[8,9,10]],self.season[L]);seasonal[:,j]=self.rotate(sc,self.base(row+L)[0])
        return prediction,bases,seasonal,ready

    def independent_gate(self):
        h9=load_feature_pipeline(R/'handoff_e23_20261104/01_original_scripts/e23_ours_full.py',P/'regional_grid_meta.npz',P,
                                 Path(self.pipe.DATA),variant='h9',substep=1)
        max_prefix=0.;max_prediction=0.;checks=0
        # Fixed validation keys; no test performance is used for this gate.
        for row in (43824,48000,52500):
            F,slow,ready,rec=self.features(row);f9=h9.build_feats(rec,0)[-1]
            max_prefix=max(max_prefix,float(np.abs(f9-F[:,:271]).max()))
            assert np.array_equal(f9,F[:,:271])
            got,b,_,_=self.predict_missing(row)
            for j,L in enumerate(MISSING):
                for point in (0,84,168,252,422):
                    design,W=self.newmodels[L]
                    sc=np.dot(f9[point].astype(float),W[point].astype(float)) if L<=3 else np.dot(slow,W[point])
                    if design=='A':q=np.rad2deg(np.arctan2(sc[0],sc[1]))%360
                    else:
                        rad=np.deg2rad(b[point,j]);q=np.rad2deg(np.arctan2(np.sin(rad)*sc[1]+np.cos(rad)*sc[0],np.cos(rad)*sc[1]-np.sin(rad)*sc[0]))%360
                    max_prediction=max(max_prediction,float(err(q,got[point,j])));checks+=1
        assert max_prediction<1e-8
        result=dict(status='missing_six_prefix_and_independent_point_formula_passed',validation_issues=3,
                    point_lead_predictions=checks,h9_vs_h10_prefix_max_delta=max_prefix,max_prediction_delta_deg=max_prediction)
        write(O/'inference_gate.json',result)
        return result
