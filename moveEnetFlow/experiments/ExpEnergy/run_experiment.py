#!/usr/bin/env python3
"""Unified HOST-side CPU-package/GPU energy and complete-recording RTF runner.

Nothing is measured on --dry-run or --preflight-only. Existing historical
sessions, C++ executables, ExpA and ExpB are never modified. Python >=3.10.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
from decimal import Decimal
import json
import math
import os
from pathlib import Path
import re
import shlex
import socket
import signal
import subprocess
import sys
import time

from energy_common import (DURATION_SOURCE, EXPECTED_REPEATS, EXPECTED_SAMPLES,
                           FLOW_HZ, HERE, METER, NETWORK_HZ, OUTPUT_HZ,
                           append_csv, build_inference_command, capture, docker,
                           finished_log, git_head, load_samples, packet_span, read_config,
                           require, schedule, sha256, sha256_bytes, successful_attempts,
                           write_csv)

RESULTS_ROOT = Path.home() / "data/MoveEnet_OFK_results/experiment_cleanup/ExpEnergy"
MANIFEST_FIELDS = ("dataset", "sample_id", "source_sample_id", "subject", "method",
                   "network_hz", "flow_hz", "output_hz", "repetition", "order_id",
                   "order_position", "attempt", "input_span_s", "command_sha256",
                   "status", "log_path", "error")
SAMPLE_FIELDS = ("dataset", "sample_id", "source_sample_id", "subject", "event_file",
                 "rgb_file", "gt_file", "input_start_s", "input_end_s", "input_span_s",
                 "duration_source", "first_packet_id", "last_packet_id")


def cli(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", required=True, choices=sorted(NETWORK_HZ))
    p.add_argument("--moveiit-reference-dir", type=Path,
                   help="Historical 12-sample Move-IIT energy session; never choose a new cohort")
    p.add_argument("--run-id", help="Unique output directory name")
    p.add_argument("--results-root", type=Path, default=RESULTS_ROOT)
    p.add_argument("--container", default="moveEnetOFK")
    p.add_argument("--binary-dir", default="/workspace/moveEnetFlow/build")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--gpu-index", type=int, default=0)
    p.add_argument("--repeats", type=int, default=EXPECTED_REPEATS)
    p.add_argument("--limit", type=int, default=0, help="Development only: first N samples")
    p.add_argument("--cooldown-s", type=float, default=20.0)
    p.add_argument("--timeout-s", type=float, default=3600.0)
    p.add_argument("--dry-run", action="store_true", help="Print full plan; no Docker or meter")
    p.add_argument("--preflight-only", action="store_true", help="Inspect hardware, paths and input spans only")
    p.add_argument("--run", action="store_true", help="Explicitly authorize measured inference")
    p.add_argument("--resume", action="store_true", help="Resume same run ID and immutable config")
    p.add_argument("--keep-going", action="store_true")
    args = p.parse_args(argv)
    p.error("Choose exactly one of --dry-run, --preflight-only or --run") if sum(
        (args.dry_run, args.preflight_only, args.run)) != 1 else None
    if args.repeats <= 0 or args.limit < 0 or args.gpu_index < 0:
        p.error("Invalid repetitions, limit or GPU index")
    if not all(math.isfinite(x) and x >= 0 for x in (args.cooldown_s, args.timeout_s)) or args.timeout_s == 0:
        p.error("Cooldown and timeout must be finite; timeout must be positive")
    if args.resume and (not args.run or not args.run_id):
        p.error("--resume requires --run and --run-id")
    if args.run and not args.run_id:
        p.error("--run requires an explicit --run-id")
    if args.run_id and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", args.run_id):
        p.error("Unsafe run ID")
    return args


def check_gpu_idle():
    """GPU power is device-wide. Never benchmark with other GPU compute jobs."""
    processes = capture(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
                         "--format=csv,noheader"])
    require(not processes.strip(), "Other GPU processes may contaminate energy:\n" + processes)


def check_sidecars(container):
    result = docker(container, "bash", "-lc",
                    "pgrep -af '[m]ovenet_online.py|[e]ventPointPose_yarp_server.py|[Y]oloPose_yarp_server.py|[m]oveEnetOFK_offline|[e]ventPointPose_offline|[O]penPose_offline|[Y]oloPose_offline' || true")
    require(not result, "Existing inference process or sidecar detected in Docker:\n" + result)


def preflight(args, samples, methods):
    """Verify measuring environment and exact input spans before writing outputs."""
    require(sys.version_info >= (3, 10), "Host Python >=3.10 required by energy meter")
    require(METER.is_file(), "Missing original measure_energy.py")
    capture([sys.executable, "-c", "import pynvml; pynvml.nvmlInit(); "
             "pynvml.nvmlDeviceGetTotalEnergyConsumption(pynvml.nvmlDeviceGetHandleByIndex({})); "
             "pynvml.nvmlShutdown()".format(args.gpu_index)])
    for name in ("energy_uj", "max_energy_range_uj"):
        value = int((Path("/sys/class/powercap/intel-rapl:0") / name).read_text().strip())
        require(value >= 0, "Invalid host RAPL " + name)
    require(capture(["docker", "inspect", "-f", "{{.State.Running}}", args.container]) == "true",
            "Docker container is not running")
    docker(args.container, "bash", "-lc", "yarp where >/dev/null 2>&1")
    docker(args.container, "test", "-x", "/opt/venv/bin/python")
    cfg = read_config(args.dataset)
    for method in methods:
        name = {"movenet": "moveEnetOFK_offline", "moveenetofk": "moveEnetOFK_offline",
                "openpose": "OpenPose_offline", "yolo": "YoloPose_offline",
                "eventpointpose": "eventPointPose_offline"}[method]
        docker(args.container, "test", "-x", str(Path(args.binary_dir) / name))
        if method == "openpose":
            docker(args.container, "test", "-s", str(Path(cfg["openpose_model_path"]) /
                                                 "pose/body_25/pose_iter_584000.caffemodel"))
        if method == "yolo":
            docker(args.container, "test", "-s", cfg["yolo_model_path"])
            docker(args.container, "test", "-s", cfg["yolo_script"])
        if method == "eventpointpose":
            docker(args.container, "test", "-s", cfg["epp_checkpoint"])
            docker(args.container, "test", "-s", cfg["epp_script"])
    docker(args.container, "test", "-s", cfg["movenet_checkpoint"])
    check_sidecars(args.container)
    check_gpu_idle()
    complete = []
    for sample in samples:
        docker(args.container, "test", "-s", sample["event_file"])
        if sample["rgb_file"]:
            docker(args.container, "test", "-s", sample["rgb_file"])
        if sample["gt_file"]:
            docker(args.container, "test", "-s", sample["gt_file"])
        span = packet_span(args.container, sample["event_file"])
        if "reference_duration_s" in sample:
            require(abs(Decimal(span["input_span_s"]) - Decimal(sample["reference_duration_s"])) < Decimal("0.000002"),
                    "Move-IIT duration has changed since reference: " + sample["sample_id"])
        complete.append({**sample, **span})
    return complete


def docker_hash(container, path):
    return docker(container, "sha256sum", path).split()[0]


def runtime_identity(args, samples, methods):
    """Lock the exact implementation and model artifacts for safe resume."""
    cfg = read_config(args.dataset)
    model_paths = {"movenet_checkpoint": cfg["movenet_checkpoint"]}
    binary_names = {"movenet": "moveEnetOFK_offline", "moveenetofk": "moveEnetOFK_offline",
                    "openpose": "OpenPose_offline", "yolo": "YoloPose_offline",
                    "eventpointpose": "eventPointPose_offline"}
    if "openpose" in methods:
        model_paths["openpose_body25_weights"] = str(Path(cfg["openpose_model_path"]) /
                                                    "pose/body_25/pose_iter_584000.caffemodel")
    if "yolo" in methods:
        model_paths.update(yolo_model=cfg["yolo_model_path"], yolo_server=cfg["yolo_script"])
    if "eventpointpose" in methods:
        model_paths.update(epp_checkpoint=cfg["epp_checkpoint"], epp_server=cfg["epp_script"])
    return {"protocol": "ExpEnergy_RTF_v1", "dataset": args.dataset,
            "git_head": git_head(),
            "methods": {m: NETWORK_HZ[args.dataset][m] for m in methods},
            "flow_hz": FLOW_HZ, "output_hz": OUTPUT_HZ,
            "repeats": args.repeats, "limit": args.limit, "cooldown_s": args.cooldown_s,
            "timeout_s": args.timeout_s, "gpu_index": args.gpu_index,
            "container": args.container, "host": socket.gethostname(),
            "device": args.device, "binary_dir": args.binary_dir,
            "sample_ids": [s["sample_id"] for s in samples],
            "sample_set_sha256": sha256_bytes(json.dumps(samples, sort_keys=True).encode()),
            "expa_config": cfg,
            "binary_sha256": {name: docker_hash(args.container, str(Path(args.binary_dir) / name))
                              for name in sorted({binary_names[m] for m in methods})},
            "model_sha256": {name: docker_hash(args.container, path) for name, path in model_paths.items()},
            "openpose_models_dir": cfg.get("openpose_model_path", ""),
            "meter_sha256": sha256(METER), "runner_sha256": sha256(Path(__file__)),
            "common_sha256": sha256(HERE / "energy_common.py"),
            "expa_runner_sha256": sha256(HERE.parent / "ExpA/scripts/run_experiment.py"),
            "expa_common_sha256": sha256(HERE.parent / "ExpA/scripts/expa_common.py"),
            "duration_source": DURATION_SOURCE}


def execute_meter(command, timeout):
    """Kill the wrapper/process group on a timeout or interrupt.

    Docker-side jobs can outlive a disconnected Docker client; preflight and
    sidecar checks are required before any retry.
    """
    process = subprocess.Popen(command, start_new_session=True)
    try:
        return process.wait(timeout=timeout)
    except (subprocess.TimeoutExpired, KeyboardInterrupt):
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
        raise


def main(argv=None):
    args = cli(argv)
    samples = load_samples(args.dataset, args.moveiit_reference_dir)
    if args.limit:
        samples = samples[:args.limit]
    methods = list(NETWORK_HZ[args.dataset])
    jobs = schedule(samples, args.dataset, args.repeats)
    print("Energy + RTF:", args.dataset, "| samples:", len(samples),
          "| methods:", len(methods), "| repeats:", args.repeats, "| trials:", len(jobs))
    if args.dry_run:
        for job in jobs[:min(len(jobs), 10)]:
            command = build_inference_command(args.dataset, job["method"], job,
                                              args.device, args.container, args.binary_dir)
            print("PLAN", job["sample_id"], job["method"], "R" + str(job["repetition"]),
                  shlex.join(command))
        print("DRY-RUN: no Docker, measurement, or new files")
        return 0

    samples = preflight(args, samples, methods)
    if args.preflight_only:
        for sample in samples:
            print("PREFLIGHT", sample["sample_id"], sample["input_span_s"], "input seconds")
        return 0

    # --run is required to reach this point. Refuse to overwrite old experiments.
    root = args.results_root.expanduser().resolve() / args.run_id
    config = runtime_identity(args, samples, methods)
    if args.resume:
        require(root.is_dir(), "Cannot resume a missing experiment: " + str(root))
        require(json.loads((root / "config.json").read_text()) == config,
                "Cannot resume after source/config/model/sample/hardware settings changed")
        require(read_csv(root / "samples.csv") == [
            {k: str(s.get(k, "")) for k in SAMPLE_FIELDS} for s in samples],
            "Cannot resume with changed input timestamps")
    else:
        require(not root.exists(), "Run already exists: " + str(root))
        root.mkdir(parents=True)
        (root / "config.json").write_text(json.dumps(config, indent=2, sort_keys=True) + "\n")
        write_csv(root / "samples.csv", samples, SAMPLE_FIELDS)
    done = successful_attempts(root)
    print("Verified complete:", len(done), "| remaining:", len(jobs) - len(done))
    if args.cooldown_s and len(done) < len(jobs):
        time.sleep(args.cooldown_s)
    failures = 0
    for index, job in enumerate(jobs, 1):
        key = (job["sample_id"], job["method"], job["order_id"])
        if key in done:
            continue
        check_gpu_idle()
        check_sidecars(args.container)
        attempt = 1 + sum(r["sample_id"] == job["sample_id"] and
                          r["method"] == job["method"] and r["order_id"] == job["order_id"]
                          for r in read_csv(root / "run_manifest.csv")) if (root / "run_manifest.csv").exists() else 1
        log = root / "runs" / ("{}_{}_r{:02d}_a{:02d}.log".format(
            job["sample_id"], job["method"], job["repetition"], attempt))
        inner = build_inference_command(args.dataset, job["method"], job,
                                        args.device, args.container, args.binary_dir)
        meter = [sys.executable, str(METER), "--csv", str(root / "energy_measurements.csv"),
                 "--log", str(log), "--label", log.stem,
                 "--dataset", args.dataset, "--sample-id", job["sample_id"],
                 "--model", job["method"], "--order-id", job["order_id"],
                 "--order-position", str(job["order_position"]),
                 "--net-period", str(1.0 / job["network_hz"]),
                 "--flow-period", str(1.0 / FLOW_HZ) if job["flow_hz"] else "",
                 "--gpu-index", str(args.gpu_index), "--", *inner]
        print("[{}/{}]".format(index, len(jobs)), job["sample_id"], job["method"],
              job["order_id"], flush=True)
        status, error, interrupted = "OK", "", False
        try:
            rc = execute_meter(meter, args.timeout_s)
            if rc != 0 or not finished_log(job["method"], log):
                status, error = "FAILED", "meter exit={} or incomplete replay log".format(rc)
        except KeyboardInterrupt:
            status, error, interrupted = "FAILED", "Interrupted by user", True
        except (OSError, subprocess.TimeoutExpired) as exc:
            status, error = "FAILED", repr(exc)
        append_csv(root / "run_manifest.csv",
                   {**job, "attempt": attempt, "input_span_s": next(
                       s["input_span_s"] for s in samples if s["sample_id"] == job["sample_id"]),
                    "command_sha256": sha256_bytes(shlex.join(inner).encode()),
                    "status": status, "log_path": str(log), "error": error}, MANIFEST_FIELDS)
        if interrupted:
            print("INTERRUPTED: no further trials will be started", file=sys.stderr)
            return 130
        if status == "OK":
            # Verify that a real meter row and a complete replay support 'OK'.
            done = successful_attempts(root)
        else:
            failures += 1
            print("FAILED:", error, "|", log, file=sys.stderr)
            if not args.keep_going:
                return 1
        if args.cooldown_s and index < len(jobs):
            time.sleep(args.cooldown_s)
    print("COMPLETE:", len(done), "/", len(jobs), "| failed attempts:", failures)
    return 1 if failures else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, RuntimeError, OSError, subprocess.CalledProcessError) as exc:
        print("ERROR:", exc, file=sys.stderr)
        sys.exit(2)
