"""Autoformer task adapter: official AutoCorrelation kernel, existing task-specific head."""
from pathlib import Path
import sys, os, time, json, hashlib
import numpy as np
import torch
import official_autocorrelation
from _tx_common import load_axis,make_trainer,build_model
GROUP='long'
LEADS=[120, 168, 240, 360, 540, 720]
SEED=int(sys.argv[1]) if len(sys.argv)>1 else 42
WD=Path(os.environ['OE_RUN_DIR'])
SMOKE=os.environ.get('SMOKE')=='1'
TAG='long_tx'+'_autoformer_s'+str(SEED)
STEPS=3 if SMOKE else 8000
T0=time.time()
def log(s): print(f'[{time.time()-T0:7.1f}s] {s}',flush=True)
def atomic_save(obj,path):
    tmp=path.with_suffix('.wtmp');torch.save(obj,tmp);os.replace(tmp,path)
def atomic_json(obj,path):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8');os.replace(tmp,path)
resume=os.environ.get('RESUME') or None
if resume and not Path(resume).is_file(): raise FileNotFoundError('Explicit resume file missing')
ax=load_axis()
log('AutoCorrelation official kernel repair v1: '+GROUP+' seed='+str(SEED))
res=make_trainer(ax,LEADS,'autoformer',SEED,log,STEPS,2 if SMOKE else 250,val_group=GROUP,run_tag=TAG,resume=resume)
names={k:TAG+'_'+k+'.pt' for k in ('best','last')}
if SMOKE:
    probe=WD/'e2_data'/('_smoke_'+TAG+'_best.pt')
    atomic_save(res['best_state'],probe)
    v=np.load('local_inputs/P079/_control_training'+f'/validation_inputs_{GROUP}.npz')
    model=build_model('autoformer',4*len(LEADS),2*len(LEADS)).cuda()
    model.load_state_dict(torch.load(probe,map_location='cpu',weights_only=True),strict=True);model.eval()
    with torch.no_grad():
        y=model(torch.as_tensor(v['H'],device='cuda'),torch.as_tensor(v['A'],device='cuda'),torch.as_tensor(v['grid_id'],device='cuda',dtype=torch.long),torch.as_tensor(v['TF'],device='cuda'))
        loss=float((y-torch.as_tensor(v['Y'],device='cuda')).square().mean())
    assert abs(loss-res['best_loss'])<2e-6,(loss,res['best_loss'])
    atomic_json(dict(status='smoke_passed',group=GROUP,seed=SEED,val_digest=res['val_digest'],best_loss=res['best_loss'],reload_loss=loss,delta=abs(loss-res['best_loss'])),WD/'e1_results'/('smoke_acceptance_'+GROUP+'.json'))
    log('SMOKE PASSED: formal save and independent instance reload verified')
    sys.exit(0)
for which in ('best','last'):atomic_save(res[which+'_state'],WD/'e2_data'/names[which])
meta=dict(variant='formal_'+GROUP+'_autoformer',config_version='autocorrfix_v1',arch='autoformer',group=GROUP,seed=SEED,
    backbone='Official AutoCorrelation training/inference shift aggregation inside the existing task-adapted decomposition/head; not full official encoder-decoder',
    leads=LEADS,steps=STEPS,train_target_last_row=int(ax['tr_hi']-1),train_issue_range=[168,int(ax['tr_hi']-max(LEADS)-1)],
    selection_rule='best_on_fixed_val_list',val_list_digest=res['val_digest'],n_val=res['n_val'],
    val_best_loss=res['best_loss'],best_step=res['best_step'],val_last_loss=res['last_loss'],checkpoints=names,
    resumed_from=res['resumed_from'],train_seconds=time.time()-T0,
    official_kernel_sha256=hashlib.sha256(Path(official_autocorrelation.__file__).read_bytes()).hexdigest(),
    original_artifacts_retained=True)
atomic_json(meta,WD/'e1_results'/('e2_dl_fair_long_tx_autoformer_s{SEED}.json'.format(SEED=SEED)))
log('FORMAL BEST/LAST SAVED '+str(names))
