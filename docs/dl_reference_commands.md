# Commands from the historical deep-learning runs

In the examples, `PY` denotes `python -X utf8` and `R2B` is the round-two working directory. The original launchers ran on Windows from `R2B`. Set `OMP_NUM_THREADS`, `MKL_NUM_THREADS`, and `OPENBLAS_NUM_THREADS` to 4. Copy `configs/dl_reference_paths.example.json` to `scripts/r2b_paths.json` and fill in the local input paths.

## Shared protocol and feature cache

```text
PY scripts/s01_protocol_check.py
PY scripts/launch_detached.py g1 scripts/g1_cache_check.py
PY scripts/launch_detached.py g1b scripts/g1b_followup.py
PY scripts/g1c_cols_amp.py
```

The protocol checker verifies five files against `inbox/shared_training_protocol/SHA256.json`. The cache checks compare the three feature paths, input signatures, first-step gradients, column errors and short-run losses.

## Training examples

```text
PY scripts/launch_detached.py gpuq scripts/gpu_queue.py
PY scripts/r2_train_v2.py --group long --arch dlinear --seed 42 --target residual_m0 --run-root runs/formal --steps 8000 --val-every 250 --aux-backend cache --val-backend chunked --resume auto
PY scripts/r2_train_v2.py --group long --arch dlinear --seed 42 --target direct --run-root runs/formal --steps 8000 --val-every 250 --aux-backend cache --val-backend chunked --resume auto
PY scripts/r2_train_v2.py --group short --arch itrans --seed 42 --target direct --run-root runs/c1_short --extend-to 16000
PY scripts/r2_train_v2.py --group short --arch itrans --seed 42 --target direct --run-root runs/c1_short --loss-leads 1,3 --variant loss1_3
```

The queue advanced through P1, P2, C1, OV, G5, P3 and RR. It wrote progress to `gpu_queue/queue_status.json`. `gpu_queue/skip_<phase>.txt` skips a phase. `gpu_queue/STOP` stops scheduling after the current run, and `gpu_queue/phases.txt` overrides the phase list.

## Evaluation and summary

```text
PY scripts/launch_detached.py zeval scripts/z_eval_fullwindow.py --follow
PY scripts/z_eval_fullwindow.py --window test --only dlinear
PY scripts/g5_run_all.py
PY scripts/c1_baselines_expanded.py
PY scripts/r_summary.py
PY scripts/c5_make_repro.py
```

These record the full-window evaluation, restart diagnostics, matched persistence, AR(24) and M0 comparisons, summary tables and the original reproduction snapshot. Some historical launchers and logs are specific to the original working directory. For standalone paper-result replay, run `python -X utf8 reproduce.py` from this repository root.
