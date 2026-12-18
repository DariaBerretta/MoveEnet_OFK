#!/usr/bin/env python3
"""Validate complete-recording energy/RTF sessions without rerunning inference."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import shlex

from energy_common import (EXPECTED_REPEATS, EXPECTED_SAMPLES, FLOW_HZ, OUTPUT_HZ,
                           NETWORK_HZ, read_csv, require, successful_attempts, write_csv)

FIELDS = ("dataset", "sample_id", "source_sample_id", "method", "network_hz",
          "flow_hz", "output_hz", "repetition", "order_position", "gpu_uuid",
          "input_span_s", "wall_seconds", "cpu_package_energy_j", "gpu_energy_j",
          "measured_compute_energy_j", "energy_j_per_input_second", "real_time_factor")


def option(tokens, name):
    require(name in tokens and tokens.index(name) + 1 < len(tokens), "Missing command option: " + name)
    return tokens[tokens.index(name) + 1]


def inspect(root, allow_partial=False):
    """Check exactly one complete measurement per sample/method/repetition."""
    root = Path(root)
    config = json.loads((root / "config.json").read_text())
    samples = read_csv(root / "samples.csv")
    require(len({r["sample_id"] for r in samples}) == len(samples), "Duplicate sample ID")
    method_hz = config["methods"]
    require(method_hz == NETWORK_HZ[config["dataset"]], "Unknown/mismatched model protocol")
    sample_map = {row["sample_id"]: row for row in samples}
    require(set(sample_map) == set(config["sample_ids"]), "Sample/config mismatch")
    successful = successful_attempts(root)
    expected = {(sid, method, "R{}".format(rep))
                for sid in sample_map for method in method_hz
                for rep in range(1, config["repeats"] + 1)}
    require(set(successful).issubset(expected), "Unexpected successful operating point")
    missing = expected - set(successful)
    if missing and not allow_partial:
        raise ValueError("Incomplete energy session: {} missing of {} measurements".format(
            len(missing), len(expected)))
    output, hardware = [], set()
    for key, (manifest, meter) in sorted(successful.items()):
        sid, method, repetition = key
        source = sample_map[sid]
        require(manifest["source_sample_id"] == source["source_sample_id"],
                "Manifest sample does not match recorded source")
        require(manifest["input_span_s"] == source["input_span_s"],
                "Manifest duration does not match stored timestamp span")
        require(source["duration_source"] == config["duration_source"], "Unknown timestamp basis")
        duration = float(source["input_span_s"])
        energy = float(meter["measured_compute_energy_j"])
        cpu = float(meter["cpu_package_energy_j"])
        gpu = float(meter["gpu_energy_j"])
        wall = float(meter["wall_seconds"])
        require(all(math.isfinite(x) for x in (energy, cpu, gpu, wall, duration)),
                "Nonfinite measurement: " + str(key))
        require(duration > 0 and wall > 0 and energy > 0 and cpu >= 0 and gpu >= 0,
                "Non-positive measurement: " + str(key))
        require(math.isclose(energy, cpu + gpu, rel_tol=1e-6, abs_tol=.001),
                "CPU + GPU energy mismatch: " + str(key))
        args = shlex.split(meter["command"])
        expected_net = float(method_hz[method])
        require(math.isclose(float(option(args, "--net_period")), 1 / expected_net, abs_tol=1e-9),
                "Unexpected network rate in command: " + str(key))
        require(math.isclose(float(option(args, "--output_period")), 1 / OUTPUT_HZ, abs_tol=1e-9),
                "Unexpected output rate in command: " + str(key))
        require("--no_csv" in args, "Timing workload unexpectedly writes prediction CSV")
        if method == "moveenetofk":
            require(math.isclose(float(option(args, "--flow_period")), 1 / FLOW_HZ, abs_tol=1e-9),
                    "Unexpected OFK flow rate")
            kf = config["expa_config"]["kf"]
            for flag, name in (("--pu", "pu"), ("--muD", "muD"), ("--muV", "muV"),
                               ("--roi", "roi"), ("--of_gain", "of_gain")):
                require(math.isclose(float(option(args, flag)), float(kf[name]), abs_tol=1e-9),
                        "Changed KF parameter " + flag)
            require(option(args, "--use_lc") == "true", "Latency compensation disabled")
        if method == "movenet":
            require("--moveenet_only" in args, "MoveEnet-only flag missing")
        require(meter["gpu_uuid"] and meter["nvidia_driver"], "Missing GPU provenance")
        hardware.add((meter["gpu_uuid"], meter["nvidia_driver"]))
        output.append({"dataset": config["dataset"], "sample_id": sid,
                       "source_sample_id": source["source_sample_id"], "method": method,
                       "network_hz": expected_net, "flow_hz": FLOW_HZ if method == "moveenetofk" else "",
                       "output_hz": OUTPUT_HZ, "repetition": repetition,
                       "order_position": meter["order_position"], "gpu_uuid": meter["gpu_uuid"],
                       "input_span_s": duration, "wall_seconds": wall,
                       "cpu_package_energy_j": cpu, "gpu_energy_j": gpu,
                       "measured_compute_energy_j": energy,
                       "energy_j_per_input_second": energy / duration,
                       "real_time_factor": wall / duration})
    require(len(hardware) <= 1, "GPU UUID/driver changed across this session")
    full = not missing and len(samples) == EXPECTED_SAMPLES and config["repeats"] == EXPECTED_REPEATS
    metrics = root / "metrics"
    metrics.mkdir(exist_ok=True)
    write_csv(metrics / "per_run.csv", output, FIELDS)
    report = {"protocol": config["protocol"], "dataset": config["dataset"],
              "expected": len(expected), "completed": len(successful),
              "missing": len(missing), "n_sequences": len(samples),
              "repetitions": config["repeats"], "complete_dataset_evaluation": full,
              "metric_scope": "Intel RAPL CPU package + NVML GPU device, not process energy",
              "rtf_definition": "measured_wall_seconds / event_file_input_span_s",
              "duration_source": config["duration_source"]}
    (metrics / "qa.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", required=True, type=Path)
    p.add_argument("--allow-partial", action="store_true")
    args = p.parse_args()
    report = inspect(args.run_dir, args.allow_partial)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
