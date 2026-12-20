"""Verify checkpoint integrity, selected leads and full-output diagnostics separately."""
from pathlib import Path
import argparse,subprocess,sys,json,csv,os
here=Path(__file__).resolve().parent
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
p.add_argument('--out',type=Path,default=here.parent/'output'/'checkpoint_replay')
p.add_argument('--strict-all',action='store_true',help='Require every auxiliary output and legacy comparison too.')
a=p.parse_args()
dest=a.out.resolve()
dest.mkdir(exist_ok=True,parents=True)
results={}
def invoke(cmd,log):
    with log.open('w',encoding='utf8') as f:
        return subprocess.run([sys.executable,'-I','-B','-X','utf8',*map(str,cmd)],stdout=f,stderr=subprocess.STDOUT).returncode
for group in ['R1','R2','R3','R4']:
    folder=here/group
    script,=(folder/'public_delta').glob('replay*.py')
    device='cpu' if group=='R1' else a.device
    target=dest/f'{group}_{device}.json'
    cmd=[script,'--root',folder,'--device',device,'--out',target]
    if group=='R3':
        cmd+=['--external-weights',here/'R2'/'weights']
    stamp=target.stat().st_mtime_ns if target.exists() else None
    status=invoke(cmd,target.with_suffix('.log'))
    if not target.exists() or target.stat().st_mtime_ns==stamp:
        raise RuntimeError('No updated result. Check '+str(target.with_suffix('.log')))
    report=json.loads(target.read_text(encoding='utf8'))
    rr=report['rows']
    count=dict(R1=12,R2=9,R3=21,R4=32)[group]
    assert len(rr)==count and len({row['run_id'] for row in rr})==count
    if group!='R4':
        assert all(t['params_match'] and t['strict_load'] and t['sha256_match'] for t in rr)
    else:
        assert report['all_required_models_covered'] and report['all_weights_integrity_pass']
    if group=='R1':
        rc=invoke([here/'r1_detail.py','cpu',dest],dest/'r1_detail.log')
        if rc: raise RuntimeError('See r1_detail.log')
        with (dest/'r1_cpu_detail.csv').open() as f: details=list(csv.DictReader(f))
        three=sum(all(t[f'abs_diff_{h}h_deg']<=1e-4 and t[f'n_pairs_{h}h']==563 for h in (1,3,6)) and
                  all(float(d['maxdiff'])<=1e-4 for d in details if d['key']==t['run_id'] and int(d['L']) in (1,3,6)) for t in rr)
    elif group=='R2':
        three=None # Repeated using device-specific references in R3.
    else:
        three=report['n_pass_three_lead']
    full=report['n_pass_seven_output'] if group in ('R3','R4') else sum(t['pass'] for t in rr)
    if group=='R1' and a.device=='cuda':
        cross=dest/'r1_transfer.json'
        rc=invoke([here/'r1_transfer.py','--out',cross],dest/'r1_transfer.log')
        if rc:
            raise RuntimeError('R1 CUDA three-lead transfer check failed. See r1_transfer.log.')
        roll=json.loads(cross.read_text(encoding='utf8'))['summary']
        print('R1 CUDA against CPU:',roll['three_lead_mae_passes'],'of 36 MAEs, three-lead point check:',
              roll['three_lead_points_pass'],'all seven outputs:',roll['all_points_pass'],flush=True)
    results[group]=dict(device=device,strict_exit_code=status,rows=count,three_lead_pass=three,all_output_pass=full)
    if group=='R1' and a.device=='cuda':
        results[group]['cuda_transfer']=roll
    print(group,device,'three leads:',str(three)+'/'+str(count) if three is not None else 'covered in R3',
          'full diagnostics:',str(full)+'/'+str(count),'raw exit:',status,flush=True)
(dest/f'summary_{a.device}.json').write_text(json.dumps(results,indent=2)+'\n',encoding='utf8')
if any(x['three_lead_pass'] not in (None,x['rows']) for x in results.values()): sys.exit(1)
if any(x['strict_exit_code'] for x in results.values()) or not results['R1'].get('cuda_transfer',{}).get('all_points_pass',True):
    print('Additional output diagnostics exceed tolerance. See JSON files for details.')
    if a.strict_all: sys.exit(3)

