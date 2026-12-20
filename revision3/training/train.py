"""Fresh training of a persistence-residual baseline. Test evidence is never used for selection."""
from pathlib import Path
import argparse,os,sys,json,random,hashlib,inspect
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path[:0]=[str(HERE),str(HERE.parent),str(ROOT/'code/dl_short_residual')]
import numpy as np
import torch
import torch.nn as nn
import overlay as MO
from early_stop import update
from feature_cache import H10Cache
spec=json.loads((HERE/'jobs.json').read_text())
VAL_FILE_SHA=spec['gru__s42']['val_file_sha256']
VAL_BATCH=128
def digest(path):
    with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def valid_direction_np(sc):
    sc = np.asarray(sc)
    return np.isfinite(sc).all(axis=-1) & (sc != 0).any(axis=-1)

def anchor_sc(feat, t, pt):
    return np.asarray(feat[np.asarray(t), np.asarray(pt), 0:2], dtype=np.float32)

def anchor_deg_np(feat, t, pt):
    sc = anchor_sc(feat, t, pt).astype(np.float64)
    return np.degrees(np.arctan2(sc[..., 0], sc[..., 1]))

def make_targets_rp(ax, leads):
    feat = ax['feat']

    def targets(t, pt):
        t = np.asarray(t)
        pt = np.asarray(pt)
        asc = anchor_sc(feat, t, pt).astype(np.float64)
        a = np.arctan2(asc[..., 0], asc[..., 1])
        y = np.zeros((len(t), len(leads), 2), np.float32)
        for li, L in enumerate(leads):
            sc = np.asarray(feat[t + L, pt, 0:2], dtype=np.float64)
            d = np.arctan2(sc[..., 0], sc[..., 1]) - a
            y[:, li, 0] = np.sin(d)
            y[:, li, 1] = np.cos(d)
        return np.nan_to_num(y).reshape(len(t), -1)
    return targets

def hyper(arch):
    if arch in ('itrans', 'patchtst', 'autoformer', 'timesnet'):
        return (0.0005, 96, 1.0 if arch == 'itrans' else None)
    return (0.001, 128, None)
_PACKS = {}

def build_val_pack(ax, group, aux_chunked, cache, backend='chunked', log=print):
    if group in _PACKS:
        return _PACKS[group]
    vp = str(HERE / 'validation_short.npz')
    vsha = digest(vp)
    assert vsha == VAL_FILE_SHA, 'Check training inputs and sampling protocol'
    v = dict(np.load(vp, allow_pickle=False))
    v['file_sha256'] = vsha
    leads = [int(x) for x in v['leads']]
    t = v['issue_idx'].astype(np.int64)
    p = v['grid_id'].astype(np.int64)
    assert np.array_equal(v['target_idx'], t[:, None] + np.array(leads)[None, :]), 'Check training inputs and sampling protocol'
    ok = v['valid'].copy()
    feat = ax['feat']
    asc = anchor_sc(feat, t, p)
    ok &= valid_direction_np(asc)
    for L in leads:
        s = feat[t + L, p, 0]
        c = feat[t + L, p, 1]
        ok &= np.isfinite(s) & np.isfinite(c) & ~((s == 0) & (c == 0))
    if SMOKE:
        idx = np.argsort(t)[:16]
        t, p, ok, asc = (t[idx], p[idx], ok[idx], asc[idx])
    n_list = len(t)
    A = np.concatenate([MO.overlay(cache.gather(t, p), t), ax['SLOW11'][t]], axis=1) if backend == 'cache' else MO.overlay(aux_chunked(t, p).astype(np.float32), t)
    TF = tx.make_tgtfeat(ax, leads)(t, p)
    ok &= np.isfinite(A).all(axis=1) & np.isfinite(TF).all(axis=1)
    t, p, A, TF, asc = (t[ok], p[ok], A[ok], TF[ok], asc[ok])
    mean, std = tx.channel_stats(ax)
    H = tx.make_build_hist(ax, mean, std)(t, p)
    sc = np.asarray(feat[t[:, None] + np.array(leads)[None, :], p[:, None], 0:2], dtype=np.float32)
    pack = dict(leads=leads, issue_idx=t, grid_id=p, H=torch.tensor(H), A=torch.tensor(A), TF=torch.tensor(TF), pt=torch.tensor(p, dtype=torch.long), anchor_deg=torch.tensor(anchor_deg_np(feat, t, p)), Ysc=torch.tensor(np.nan_to_num(sc).reshape(len(t), -1)), true_deg=torch.tensor(np.degrees(np.arctan2(sc[..., 0].astype(np.float64), sc[..., 1].astype(np.float64))) % 360.0), n_list=int(n_list), n_valid=int(ok.sum()), val_file_sha256=vsha, backend=backend, validation_key_sha256=hashlib.sha256(t.astype(np.int64).tobytes() + p.astype(np.int64).tobytes()).hexdigest(), val_target_first=int((t[:, None] + np.array(leads)[None, :]).min()), val_target_last=int((t[:, None] + np.array(leads)[None, :]).max()))
    _PACKS[group] = pack
    log(f"Validation {group}, {pack['n_valid']}/{n_list} valid keys, {len(leads)} leads, {backend}")
    return pack

def make_sample_fns(ax, cache, tlo, thi, leads):
    """Check training inputs and sampling protocol"""
    SLOW11 = ax['SLOW11']
    feat = ax['feat']

    def aux_fn(t, p):
        return np.concatenate([MO.overlay(cache.gather(t, p), t), SLOW11[t]], axis=1)
    tgtfeat = tx.make_tgtfeat(ax, leads)

    def label_ok(t, p):
        m = valid_direction_np(anchor_sc(feat, t, p))
        for L in leads:
            s = feat[t + L, p, 0]
            c = feat[t + L, p, 1]
            m &= np.isfinite(s) & np.isfinite(c) & ~((s == 0) & (c == 0))
        return m

    def sample(gen, Bsz):
        for _ in range(30):
            anchor = gen.integers(tlo + 72, thi - 72)
            t = anchor + gen.integers(-72, 73, size=Bsz * 2)
            t = np.clip(t, tlo, thi)
            p = gen.integers(0, ax['n'], size=Bsz * 2)
            A = aux_fn(t, p)
            TF = tgtfeat(t, p)
            ok = np.isfinite(A).all(axis=1) & np.isfinite(TF).all(axis=1) & label_ok(t, p)
            if ok.sum() >= Bsz:
                return (t[ok][:Bsz], p[ok][:Bsz], A[ok][:Bsz].astype(np.float32), TF[ok][:Bsz])
        raise RuntimeError('Check training inputs and sampling protocol')
    return sample
SAMPLE_FN_SHA = hashlib.sha256(inspect.getsource(make_sample_fns).encode('utf-8')).hexdigest()

def main():
    global tx, SMOKE
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--arch', choices=sorted(set((x['arch'] for x in spec.values()))), required=True)
    ap.add_argument('--seed', type=int, choices=[42, 43, 44], required=True)
    ap.add_argument('--axis', type=Path, default=ROOT / 'output/axes/scs')
    ap.add_argument('--cache', type=Path, help='Optional h10 block directory')
    ap.add_argument('--protocol', choices=['five-year', 'matched', 'early'], default='early')
    ap.add_argument('--smoke', action='store_true', help='Two training batches and a small validation subset')
    ap.add_argument('--out', type=Path, required=True, help='New directory for this run')
    ap.add_argument('--device', choices=('auto','cpu','cuda'),default='auto',
                    help='Auto uses CPU for smoke tests and CUDA if available for full training.')
    ap.add_argument('--native-rnn',action='store_true',
                    help='Use native PyTorch recurrent operations instead of cuDNN on CUDA.')
    args = ap.parse_args()
    SMOKE = args.smoke
    arch = args.arch
    seed = args.seed
    job = spec[f'{arch}__s{seed}']
    DEV = args.device
    if DEV == 'auto':
        DEV = 'cpu' if args.smoke or not torch.cuda.is_available() else 'cuda'
    if DEV == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable. Use --device cpu.')
    native = DEV == 'cuda' and arch in ('lstm','bilstm','gru') and (args.native_rnn or sys.platform == 'win32')
    if native:
        torch.backends.cudnn.enabled = False
    print('Device',DEV,'native recurrent path',native,flush=True)
    os.environ['PAPER_SCS_AXIS'] = str(args.axis.resolve())
    import _tx_common as tx
    args.out.mkdir(exist_ok=False, parents=True)
    checks = json.loads((HERE.parent / 'axes_sha.json').read_text())
    assert digest(args.axis / 'feat.npy') == checks['scs']
    ax = tx.load_axis()
    if args.protocol != 'five-year':
        offset = 0
        for m in MO.target_degrees(ax['p'], ax['doy'], ax['hour']):
            ax['M0S'][offset:offset + len(m)] = np.sin(np.deg2rad(m)).astype('f4')
            ax['M0C'][offset:offset + len(m)] = np.cos(np.deg2rad(m)).astype('f4')
            offset += len(m)
        assert offset == ax['T']
    else:
        MO.overlay = lambda A, t: A
    _, aux_chunked = tx.make_build_aux(ax)
    if args.cache:
        cfg = json.loads((args.cache / 'config.json').read_text())
        cache = H10Cache(args.cache, cfg['total_rows'], cfg['points'], cfg['features'], cfg['block_rows'], cfg['signature'])
        assert (cache.total_rows, cache.points, cache.features) == (ax['T'], ax['n'], 347)
    else:

        class OnDemand:

            def gather(self, t, p):
                return aux_chunked(t, p)[:, :347]
        cache = OnDemand()
    pack = build_val_pack(ax, 'short', aux_chunked, cache)
    leads = pack['leads']
    nL = len(leads)
    sel_idx = [leads.index(i) for i in (1, 3, 6)]
    assert 201600 <= int(pack['issue_idx'].min()) and pack['val_target_last'] < 210384
    if not args.smoke:
        assert pack['validation_key_sha256'] == job['validation_key_sha256'] and pack['n_valid'] == 4096
    lo, hi = job['train_issue_window']
    assert hi + max(leads) < ax['tr_hi']
    sample = make_sample_fns(ax, cache, lo, hi, leads)
    targets = make_targets_rp(ax, leads)
    build_hist = tx.make_build_hist(ax, *tx.channel_stats(ax))
    lr, B, clip = hyper(arch)
    assert (lr,B,clip)==(job['lr'],job['batch'],job['grad_clip'])
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    random.seed(seed)
    mdl = tx.build_model(arch, 4 * nL, 2 * nL).to(DEV)
    assert hashlib.sha256(b''.join((x.detach().cpu().numpy().tobytes() for x in mdl.parameters()))).hexdigest() == job['init_params_sha256']
    opt = torch.optim.Adam(mdl.parameters(), lr=lr)
    dev_inputs = {k: pack[k].to(DEV) for k in ('H', 'A', 'pt', 'TF')}
    loss_cols = torch.tensor([c for i in sel_idx for c in (2 * i, 2 * i + 1)], device=DEV)
    lossf = nn.MSELoss()

    def evaluate(mdl):
        mdl.eval()
        N = pack['n_valid']
        bs = VAL_BATCH
        err_sum = torch.zeros(nL, dtype=torch.float64)
        cnt = 0
        with torch.no_grad():
            for i in range(0, N, bs):
                sl = slice(i, min(i + bs, N))
                out = mdl(dev_inputs['H'][sl], dev_inputs['A'][sl], dev_inputs['pt'][sl], dev_inputs['TF'][sl])
                o3 = out.reshape(out.shape[0], nL, 2).double().cpu()
                a = pack['anchor_deg'][sl]
                deg = (a[:, None] + torch.rad2deg(torch.atan2(o3[..., 0], o3[..., 1]))) % 360.0
                err = torch.abs((deg - pack['true_deg'][sl] + 180.0) % 360.0 - 180.0)
                err_sum += err.sum(0)
                cnt += err.shape[0]
        mdl.train()
        mae = (err_sum / cnt).numpy()
        score = float(np.mean([mae[i] for i in sel_idx]))
        return ([float(x) for x in mae], score)

    def train_step(mdl, opt, t, p, A, TF, h_all, h_ext=None, step=None):
        H = build_hist(t, p).astype(np.float32)
        h_all.update(t.astype(np.int64).tobytes())
        h_all.update(p.astype(np.int64).tobytes())
        if h_ext is not None:
            h_ext.update(t.astype(np.int64).tobytes())
            h_ext.update(p.astype(np.int64).tobytes())
        Y = targets(t, p)
        yT = torch.tensor(Y, device=DEV).index_select(1, loss_cols)
        opt.zero_grad()
        out = mdl(torch.tensor(H, device=DEV), torch.tensor(A, device=DEV), torch.tensor(p, dtype=torch.long, device=DEV), torch.tensor(TF, device=DEV))
        loss = lossf(out.index_select(1, loss_cols), yT)
        loss.backward()
        if not torch.isfinite(loss):
            raise FloatingPointError('loss nonfinite @ step %s' % step)
        if clip is not None:
            torch.nn.utils.clip_grad_norm_(mdl.parameters(), clip)
        opt.step()
        if DEV == 'cuda':
            torch.cuda.synchronize()
        return float(loss.item())
    digest_keys = hashlib.sha256()
    steps = 2 if args.smoke else 32000 if args.protocol == 'early' else 16000
    best = float('inf')
    state = None
    history = []
    for step in range(1, steps + 1):
        loss = train_step(mdl, opt, *sample(rng, B), digest_keys, step=step)
        if step % 250 and step != steps:
            continue
        mae, score = evaluate(mdl)
        if score < best:
            best, chosen = (score, step)
            torch.save(mdl.state_dict(), args.out / 'best.pt')
        if args.protocol == 'early' and step >= 16000:
            state = update(state, step, best if step == 16000 else score)
        history.append(dict(step=step, mae=mae, score=score, best_step=chosen, stopping=state, batch_hash=digest_keys.hexdigest()))
        (args.out / 'validation.json').write_text(json.dumps(dict(arch=arch, seed=seed, protocol=args.protocol, device=DEV, native_rnn=native, cudnn_enabled=torch.backends.cudnn.enabled, smoke=args.smoke, history=history), indent=2))
        if state and state['stop']:
            break
    mdl.load_state_dict(torch.load(args.out / 'best.pt', map_location=DEV, weights_only=True))
    assert abs(evaluate(mdl)[1] - best) < 1e-06
    print('Reload passed', arch, seed, chosen, best)
if __name__ == '__main__':
    main()
