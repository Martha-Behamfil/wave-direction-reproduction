# -*- coding: utf-8 -*-
'R summary.'








import os, sys, io, json, csv, glob
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import r2b_common as C
import numpy as np
OUTD = os.path.join(C.OUT, "summary"); os.makedirs(OUTD, exist_ok=True)
def load(p):
    try: return json.load(io.open(p, encoding="utf-8"))
    except Exception: return None
rows = []; curve = []
for root in (os.path.join(C.RUNS, "formal"), os.path.join(C.RUNS, "c1_short"), os.path.join(C.RUNS, "orig_path_check")):
    for d in sorted(os.listdir(root)) if os.path.isdir(root) else []:
        if "_resumed_" in d: continue
        rec = load(os.path.join(root, d, "record.json"))
        if not rec: continue
        ck = rec.get("checks", [])
        rows.append({"root": os.path.basename(root), "run_dir": d, "task_key": rec.get("task_key"), "group": rec.get("group"), "arch": rec.get("arch"), "seed": rec.get("seed"),
                     "target": rec.get("target_mode"), "variant": rec.get("variant"), "aux_backend": rec.get("aux_backend"), "status": rec.get("status"),
                     "steps_done": rec.get("steps_done"), "steps_planned": rec.get("steps_planned"), "best_step": rec.get("best_step"), "best_score_val2024": rec.get("best_score"),
                     "best_mae_per_lead": json.dumps(rec.get("best_reload_mae_per_lead")), "leads": json.dumps(rec.get("leads")), "resumed": rec.get("resumed"),
                     "reload_check_pass": rec.get("reload_check_pass"), "train_seconds": rec.get("train_seconds"), "sec_per_step": (round(rec["train_seconds"] / rec["steps_done"], 4) if rec.get("train_seconds") and rec.get("steps_done") else None),
                     "sec_aux_per_step": (ck[-1].get("sec_aux_per_step") if ck else None), "sec_gpu_per_step": (ck[-1].get("sec_gpu_per_step") if ck else None),
                     "peak_gpu_MiB": rec.get("peak_gpu_MiB"), "n_params": rec.get("n_params"), "extended": rec.get("steps_planned", 0) > 8000 if rec.get("steps_planned") else None,
                     "best_sha256": (rec.get("checkpoints") or {}).get("best_sha256"), "code_sha256_r2_train_v2": (rec.get("code_sha256") or {}).get("r2_train_v2.py")})
        for c in ck:
            curve.append({"task_key": rec.get("task_key"), "run_dir": d, "step": c["step"], "mae_per_lead": json.dumps(c["mae_per_lead"]), "equal_mean_mae": c["score_equal_mean_mae"],
                          "joint_mse_abs": c["joint_mse_abs"], "train_loss": c["train_loss_mean_since_last"], "batch_keys_sha256": c.get("batch_keys_sha256"), "elapsed_s": c.get("elapsed_s")})
def write_csv(name, data):
    if not data: return
    keys = []
    for r in data:
        for k in r:
            if k not in keys: keys.append(k)
    with open(os.path.join(OUTD, name), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader()
        for r in data: w.writerow({k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()})
write_csv("runs_index.csv", rows); write_csv("validation_checks_long.csv", curve)
ev = []
for p in sorted(glob.glob(os.path.join(C.RUNS, "eval", "*__test*.json"))):
    j = load(p)
    if j: ev.append({"run_dir": j.get("run_dir"), "task_key": j.get("task_key"), "checkpoint": j.get("checkpoint"), "group": j.get("group"), "arch": j.get("arch"), "seed": j.get("seed"),
                     "target": j.get("target_mode"), "variant": j.get("variant"), "n_issues": j.get("n_issues"), "n_valid_per_lead": json.dumps(j.get("n_valid_per_lead")),
                     "test_mae_per_lead": json.dumps(j.get("mae_per_lead")), "test_equal_mean": j.get("mae_equal_mean"), "val2024_mae_per_lead": json.dumps(j.get("val_2024_mae_per_lead_of_this_ckpt")),
                     "best_step": j.get("best_step"), "resumed": j.get("resumed"), "sec_per_issue": j.get("sec_per_issue"), "amp": j.get("amp")})
write_csv("test_eval.csv", ev)

GROUP_MAXL = {"long": 720, "180d": 4320, "short": 72}; TN = 223376
if os.path.exists(bp) if (bp := os.path.join(C.RUNS, "eval", "baselines__test.npz")) else False:
    z = np.load(bp, allow_pickle=False)
    for e in ev:
        g = e.get("group")
        if g not in GROUP_MAXL: continue
        leads = [int(x) for x in (json.loads(next(r["leads"] for r in rows if r["task_key"] == e["task_key"])))] if any(r["task_key"] == e["task_key"] for r in rows) else []
        m0 = []; per = []
        for L in leads:
            k = f"{g}_L{L}_"; iss = z[k + "issue_idx"]; n = z[k + "n"]; m = iss <= TN - 1 - GROUP_MAXL[g]
            m0.append(float(z[k + "m0_sum"][m].sum() / n[m].sum())); per.append(float(z[k + "persistence_sum"][m].sum() / n[m].sum()))
        e["m0_samekey_per_lead"] = json.dumps([round(x, 4) for x in m0]); e["persistence_samekey_per_lead"] = json.dumps([round(x, 4) for x in per])
        tm = json.loads(e["test_mae_per_lead"]) if e["test_mae_per_lead"] else []
        e["test_minus_m0_per_lead"] = json.dumps([round(a - b, 4) for a, b in zip(tm, m0)]); e["test_minus_m0_equal_mean"] = round(float(np.mean([a - b for a, b in zip(tm, m0)])), 4)
        e["m0_samekey_equal_mean"] = round(float(np.mean(m0)), 4)
    write_csv("test_eval.csv", ev)
qs = load(os.path.join(C.GPUQ, "queue_status.json")) or {}
gt = []
for name, g in (qs.get("gate") or {}).items():
    c = g.get("checks", {}); ds = c.get("decode_sanity", {}) if isinstance(c.get("decode_sanity"), dict) else {}
    gt.append({"pair": name, "pass": g.get("pass"), "at": g.get("at"), "batch_keys_equal_every_check": c.get("batch_keys_equal_at_every_check"), "batch_keys_all_equal": c.get("batch_keys_all_equal"),
               "first_steps_equal": json.dumps(c.get("first_steps_equal")), "config_identical_all": (all(c["config_identical"].values()) if c.get("config_identical") else None),
               "reload_check_pass": json.dumps(c.get("reload_check_pass")), "decode_pass": ds.get("pass"), "m0_mae_equal_mean": ds.get("m0_mae_equal_mean") if isinstance(ds, dict) else None})
write_csv("gate_checks.csv", gt)
for src, dst in ((os.path.join(C.OUT, "C1_short_diag", "expanded_list_baselines.csv"), "baselines_expanded.csv"),):
    if os.path.exists(src):
        import shutil; shutil.copy2(src, os.path.join(OUTD, dst))

bp = os.path.join(C.RUNS, "eval", "baselines__test.npz")
bt = []
if os.path.exists(bp):
    z = np.load(bp, allow_pickle=False)
    for g, Ls in (("short", [1, 3, 6, 12, 24, 48, 72]), ("long", [120, 168, 240, 360, 540, 720]), ("180d", [4320])):
        for L in Ls:
            k = f"{g}_L{L}_"
            if k + "n" not in z.files: continue
            iss = z[k + "issue_idx"]; n = z[k + "n"]
            bt.append({"group": g, "lead": L, "n_issues": int(iss.size), "issue_first": int(iss[0]), "issue_last": int(iss[-1]), "n_valid": int(n.sum()),
                       "persistence_mae": float(z[k + "persistence_sum"].sum() / n.sum()), "m0_mae": float(z[k + "m0_sum"].sum() / n.sum())})
write_csv("baselines_test.csv", bt)
# summary.md
done = [r for r in rows if r["status"] == "done"]
md = [f"# summary(generate {C.now()})", "", f"- run {len(rows)},Complete {len(done)};resume run:{[r['task_key'] for r in rows if r.get('resumed')] or 'None'}",
      f"- queuestatus:{qs.get('status')},stage:{qs.get('phase')};alreadycompleted stage:{qs.get('phases')}", "",
      '## validation period(2024 key list,4096 key)per lead MAE / equal weights', "", '| group | architecture | seed | target | status | best step | equal weights | per lead |', "|---|---|---|---|---|---|---|---|"]
for r in sorted(rows, key=lambda x: (x["group"] or "", x["arch"] or "", x["seed"] or 0, x["target"] or "", x["variant"] or "")):
    v = json.loads(r["best_mae_per_lead"]) if r["best_mae_per_lead"] else []
    md.append(f"| {r['group']} | {r['arch']} | {r['seed']} | {r['target']}{'/' + r['variant'] if r['variant'] else ''} | {r['status']} | {r['best_step']} | "
              f"{r['best_score_val2024'] if r['best_score_val2024'] is None else round(r['best_score_val2024'], 4)} | {['%.2f' % x for x in v] if v else ''} |")
md += ["", '## test period(2025+ full window, key;issue replicates ≤ axisend−maximumleads)', "", '| run | checkpoint | equal weights | per lead | validation periodper lead | M0 key equal weights / per lead | Test−M0 |', "|---|---|---|---|---|---|---|"]
for e in ev:
    md.append(f"| {e['task_key']} | {e['checkpoint']} | {e['test_equal_mean']} | {[round(x, 2) for x in json.loads(e['test_mae_per_lead'])]} | "
              f"{[round(x, 2) for x in json.loads(e['val2024_mae_per_lead'])] if e['val2024_mae_per_lead'] else ''} | {e.get('m0_samekey_equal_mean')} / {e.get('m0_samekey_per_lead')} | {e.get('test_minus_m0_equal_mean')} |")
md += ["", '## test period keybaseline', "", '| group | leads | issue replicates | valid | Persistence | M0 |', "|---|---|---|---|---|---|"]
for b in bt: md.append(f"| {b['group']} | {b['lead']} | {b['n_issues']} | {b['n_valid']} | {round(b['persistence_mae'], 4)} | {round(b['m0_mae'], 4)} |")
io.open(os.path.join(OUTD, "summary.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
print(f"runs {len(rows)} done {len(done)}; eval {len(ev)}; gate {len(gt)}; baselines_test {len(bt)} → {OUTD}")
