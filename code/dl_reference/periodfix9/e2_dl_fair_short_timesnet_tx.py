# -*- coding: utf-8 -*-
'E2 dl fair short timesnet tx.'




import sys, os, time, json
import torch
sys.stdout.reconfigure(encoding="utf-8")
from _tx_common import load_axis, make_trainer, TxRNN

MODEL = "timesnet"
SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 42
WD = os.environ.get("OE_RUN_DIR", 'local_inputs/P086/project_data')
LEADS = [1, 3, 6, 12, 24, 48, 72]
SMOKE = os.environ.get("SMOKE", "") == "1"
STEPS = 3 if SMOKE else 8000
VE = 2 if SMOKE else 250
T0 = time.time()
def log(m): print(f"[{time.time()-T0:6.0f}s] {m}", flush=True)

log(f"=== Formal long-lead run on the original time axis {MODEL.upper()} seed={SEED} ===")
RESUME = os.environ.get("RESUME", "") or None
ax = load_axis()
log('Time axis ready')
res = make_trainer(ax, LEADS, MODEL, SEED, log, STEPS, VE, val_group="short",
                   run_tag=f"short_tx_{MODEL}_s{SEED}", resume=RESUME)

if SMOKE:
    import numpy as np, torch
    ck = os.path.join(WD, "e2_data", f"_smoke_short_tx_{MODEL}_s{SEED}_best.pt")
    torch.save(res["best_state"], ck)
    from _tx_common import build_model, channel_stats, make_build_hist, make_build_aux, make_tgtfeat
    mdl2 = build_model(MODEL, len(LEADS)*4, len(LEADS)*2)
    mdl2.load_state_dict(torch.load(ck, map_location="cpu")); mdl2.eval()
    mean, std = channel_stats(ax)
    bh = make_build_hist(ax, mean, std)
    ba, _ = make_build_aux(ax)
    tf_ = make_tgtfeat(ax, LEADS)
    va = np.array([ax["tr_hi"] + 200, ax["te_lo"] - 800]); vp = np.array([10, 500])
    with torch.no_grad():
        o = mdl2(torch.tensor(bh(va, vp)), torch.tensor(ba(va, vp).astype(np.float32)),
                 torch.tensor(vp, dtype=torch.long), torch.tensor(tf_(va, vp)))
    log(f"Evaluation after reload passed. Output:{tuple(o.shape)}(expected({len(va)},{len(LEADS)*2}))")
    log(f"Best and final checkpoints recorded. best_step={res['best_step']} best={res['best_loss']:.4f} "
        f"last={res['last_loss']:.4f} validation list digest={res['val_digest']}")
    os.remove(ck)
    log('Smoke test passed. No checkpoint was retained.')
    sys.exit(0)

torch.save(res["best_state"], os.path.join(WD, "e2_data", f"short_tx_{MODEL}_s{SEED}_best.pt"))
torch.save(res["last_state"], os.path.join(WD, "e2_data", f"short_tx_{MODEL}_s{SEED}_last.pt"))
json.dump({"variant": f"formal_short_tx_{MODEL}", "backbone": 'Recurrent sequence of 168 hours and 12 channels',
           "aux": 'Separate 128-dimensional branch for 347 h10 features, 11 frozen float64 slow11 features and a 16-dimensional embedding', "cond": '24 target-time M0 and calendar features',
           "output": '12 mwd sine and cosine values for six leads', "leads": LEADS, "steps": STEPS,
           "train_window": f"[168, {ax['tr_hi']-max(LEADS)-1}](targets through the end of 2023)",
           "selection_rule": 'Select the best model solely on the fixed validation list. Also save the final checkpoint.',
           "val_list_digest": res["val_digest"], "n_val": res["n_val"],
           "val_best_loss": res["best_loss"], "best_step": res["best_step"],
           "val_last_loss": res["last_loss"],
           "checkpoints": {"best": f"short_tx_{MODEL}_s{SEED}_best.pt",
                           "last": f"short_tx_{MODEL}_s{SEED}_last.pt"},
           "seed": SEED, "train_seconds": round(time.time()-T0, 1)},
          open(os.path.join(WD, "e1_results", f"e2_dl_fair_short_tx_{MODEL}_s{SEED}.json"), "w",
               encoding="utf-8"), ensure_ascii=False, indent=1)
log(f"Complete: best={res['best_loss']:.4f}@{res['best_step']} last={res['last_loss']:.4f}")
