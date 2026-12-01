# Experiment B: accuracy vs optical-flow frequency

ExpA is frozen. ExpB **imports** its validated dataset configuration, C++ command
builder, manifest helpers, and GT/MPJPE/PCK implementation without changing them.
No `*_offline.cpp` files are modified.

| Setting | Values |
| --- | --- |
| Dataset | eH36M, DHP19, Move-IIT-HPE |
| Methods | MoveEnet-only, MoveEnetOFK |
| Network rate | 2, 5, 10, 20 Hz |
| OFK flow rate | 50, 100, 200 Hz |
| Nominal output rate | 200 Hz |
| KF, ROI, checkpoint | Identical to frozen ExpA for each dataset |

MoveEnet-only is run **once per network rate**: its result does not depend on
optical-flow frequency. Each recording therefore has 12 OFK + 4 MoveEnet-only
trials, not 24. Results go to `.../experiment_cleanup/ExpB/<run-id>/`;
legacy predictions and ExpA files are never overwritten.

## Run

```bash
cd /workspace/moveEnetFlow
python3 experiments/ExpB/run_experiment.py --dataset moveiit --limit 1 --dry-run
python3 experiments/ExpB/run_experiment.py --dataset moveiit --limit 1 --run-id smoke_expb_moveiit
python3 experiments/ExpB/validate_results.py --run-dir /data/MoveEnet_OFK_results/experiment_cleanup/ExpB/smoke_expb_moveiit
python3 experiments/ExpB/accuracy_metrics.py --run-dir /data/MoveEnet_OFK_results/experiment_cleanup/ExpB/smoke_expb_moveiit
```

Once tested, run each complete dataset with a distinct ID:

```bash
python3 experiments/ExpB/run_experiment.py --dataset dhp19 --run-id expb_dhp19_v1 --keep-going
python3 experiments/ExpB/run_experiment.py --dataset eh36m --run-id expb_eh36m_v1 --keep-going
python3 experiments/ExpB/run_experiment.py --dataset moveiit --run-id expb_moveiit_v1 --keep-going
```

To resume: repeat the **same arguments** and add `--resume`. Per-trial timeout
(default 3600 s) is configurable with `--trial-timeout-s`. Do not run these
commands concurrently against shared YARP services.

## Reuse outputs from ExpA

Add `--reuse-expa-run-dir /path/to/ExpA/<run-id>` (repeatable) to reuse any
matching completed **MoveEnet-only**, and **MoveEnetOFK at OF=200 Hz**,
recordings. No raw CSV is copied or modified; the ExpB manifest records the
original source directory. Reuse requires identical source and GT paths, KF,
ROI, network rate, checkpoint hash, and **compiled C++ binary hash**. If a
supplied ExpA run fails these checks, execution stops rather than silently
mixing incompatible results. Other flow rates (50/100 Hz) require new inference.

Historical results with different manifests or uncertain provenance are **not**
automatically imported. The directory tree alone is not evidence that older
results satisfy the current protocol. Do not mix smoke-test data with paper
figures or assume a full ExpA acquisition exists.

## Validate and plot

```bash
RUN=/data/MoveEnet_OFK_results/experiment_cleanup/ExpB/expb_dhp19_v1
python3 experiments/ExpB/validate_results.py --run-dir "$RUN"
python3 experiments/ExpB/accuracy_metrics.py --run-dir "$RUN"
python3 experiments/ExpB/plot_accuracy.py --run-dir "$RUN"
```

Metrics use each algorithm's original prediction timestamps. GT is interpolated
within valid intervals only (50 ms maximum gap); MPJPE pools valid joint
observations and PCK@0.2 uses GT joint indices 1 and 5 for torso normalization.
Output cadence is measured; deviations are warnings, not automatic failures.
Move-IIT-HPE uses the existing compensated Vicon/event timestamps, with zero
additional shift. The retained GT protocol label still reflects the frozen
ExpA provenance and is not automatically rewritten here.

Run deterministic tests:

```bash
python3 -m unittest discover -s experiments/ExpB/tests -p 'test_*.py' -v
```
