#!/usr/bin/env python3
"""Aggregate energy/RTF over sequences; technical repeats are NOT independent."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
import random
import statistics

from energy_common import NETWORK_HZ, read_csv, require, write_csv
from validate_results import inspect

BOOTSTRAP_SEED = 20260911
BOOTSTRAP_DRAWS = 5000


def ci95(values):
    sorted_values = sorted(values)
    return (sorted_values[int(.025 * len(values))], sorted_values[int(.975 * len(values))])


def bootstrap(rows, seed=BOOTSTRAP_SEED, draws=BOOTSTRAP_DRAWS):
    """Resample whole recordings, not repeated energy measurements."""
    rng = random.Random(seed)
    result = defaultdict(list)
    n = len(rows)
    for _ in range(draws):
        selected = [rows[rng.randrange(n)] for _ in range(n)]
        e = [x["energy_j"] for x in selected]
        t = [x["wall_seconds"] for x in selected]
        d = [x["input_span_s"] for x in selected]
        result["energy"].append(statistics.mean(e))
        result["rtf"].append(sum(t) / sum(d))
        result["normalized_energy"].append(sum(e) / sum(d))
    return {k: ci95(v) for k, v in result.items()}


def aggregate(root, allow_partial=False):
    """Validate first, then compute an equal-recording mean and a weighted RTF."""
    root = Path(root)
    qa = inspect(root, allow_partial=allow_partial)
    config = json.loads((root / "config.json").read_text())
    rows = read_csv(root / "metrics" / "per_run.csv")
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["sample_id"], row["method"])].append(row)
    per_sequence = []
    for (sid, method), reps in sorted(grouped.items()):
        if len(reps) != config["repeats"]:
            require(allow_partial, "Incomplete repetitions for {} {}".format(sid, method))
            continue
        require(len({x["repetition"] for x in reps}) == len(reps), "Duplicate repetition")
        duration = {float(x["input_span_s"]) for x in reps}
        require(len(duration) == 1, "Different recording durations across repeats")
        D = duration.pop()
        E = statistics.mean(float(x["measured_compute_energy_j"]) for x in reps)
        C = statistics.mean(float(x["cpu_package_energy_j"]) for x in reps)
        G = statistics.mean(float(x["gpu_energy_j"]) for x in reps)
        T = statistics.mean(float(x["wall_seconds"]) for x in reps)
        per_sequence.append({"dataset": config["dataset"], "sample_id": sid,
                             "source_sample_id": reps[0]["source_sample_id"],
                             "method": method, "network_hz": NETWORK_HZ[config["dataset"]][method],
                             "flow_hz": 200 if method == "moveenetofk" else "",
                             "n_repeats": len(reps), "input_span_s": D,
                             "energy_j": E, "cpu_package_energy_j": C, "gpu_energy_j": G,
                             "wall_seconds": T, "real_time_factor": T / D,
                             "energy_j_per_input_second": E / D,
                             "average_compute_power_w": E / T})
    require(per_sequence, "No fully repeated recordings for analysis")
    groups = defaultdict(list)
    for row in per_sequence:
        groups[row["method"]].append(row)
    summary = []
    for method, recordings in sorted(groups.items()):
        recordings = sorted(recordings, key=lambda r: r["sample_id"])
        E = [x["energy_j"] for x in recordings]
        T = [x["wall_seconds"] for x in recordings]
        D = [x["input_span_s"] for x in recordings]
        bounds = bootstrap(recordings)
        item = {"dataset": config["dataset"], "method": method,
                "network_hz": NETWORK_HZ[config["dataset"]][method],
                "flow_hz": 200 if method == "moveenetofk" else "",
                "n_sequences": len(recordings), "repetitions_per_sequence": config["repeats"],
                "energy_mean_j": statistics.mean(E), "energy_sd_j": statistics.stdev(E) if len(E) > 1 else "",
                "cpu_package_energy_mean_j": statistics.mean(x["cpu_package_energy_j"] for x in recordings),
                "gpu_energy_mean_j": statistics.mean(x["gpu_energy_j"] for x in recordings),
                "wall_mean_s": statistics.mean(T), "real_time_factor": sum(T) / sum(D),
                "energy_j_per_input_second": sum(E) / sum(D),
                "average_compute_power_w": sum(E) / sum(T)}
        for name, (lo, hi) in bounds.items():
            item[name + "_ci95_low"] = lo
            item[name + "_ci95_high"] = hi
        summary.append(item)
    # Only pair methods when the set of actual recording IDs is identical.
    comparisons = []
    by_method = {m: {r["sample_id"]: r for r in entries} for m, entries in groups.items()}
    if "moveenetofk" in by_method:
        ofk = by_method["moveenetofk"]
        for method, reference in sorted(by_method.items()):
            if method == "moveenetofk":
                continue
            if set(reference) != set(ofk):
                require(allow_partial, "Cannot compare different sample cohorts: " + method)
                continue
            ids = sorted(reference)
            Eo = sum(ofk[k]["energy_j"] for k in ids)
            Eb = sum(reference[k]["energy_j"] for k in ids)
            To = sum(ofk[k]["wall_seconds"] for k in ids)
            Tb = sum(reference[k]["wall_seconds"] for k in ids)
            # Paired bootstrap: resample the same sequence IDs for both methods.
            rng = random.Random(BOOTSTRAP_SEED)
            e_boot, t_boot = [], []
            for _ in range(BOOTSTRAP_DRAWS):
                selected = [ids[rng.randrange(len(ids))] for _ in ids]
                e_boot.append(100 * (1 - sum(ofk[k]["energy_j"] for k in selected) /
                                       sum(reference[k]["energy_j"] for k in selected)))
                t_boot.append(100 * (1 - sum(ofk[k]["wall_seconds"] for k in selected) /
                                       sum(reference[k]["wall_seconds"] for k in selected)))
            elo, ehi = ci95(e_boot)
            tlo, thi = ci95(t_boot)
            comparisons.append({"dataset": config["dataset"], "reference": method,
                                "method": "moveenetofk", "n_sequences": len(ids),
                                "energy_saving_percent": 100 * (1 - Eo / Eb),
                                "energy_saving_ci95_low": elo, "energy_saving_ci95_high": ehi,
                                "runtime_saving_percent": 100 * (1 - To / Tb),
                                "runtime_saving_ci95_low": tlo, "runtime_saving_ci95_high": thi})
    metrics = root / "metrics"
    write_csv(metrics / "per_sequence.csv", per_sequence, list(per_sequence[0]))
    write_csv(metrics / "summary.csv", summary, list(summary[0]))
    if comparisons:
        write_csv(metrics / "paired_savings.csv", comparisons, list(comparisons[0]))
    print("Validated:", qa["completed"], "/", qa["expected"],
          "| sequence-method pairs:", len(per_sequence))
    for row in summary:
        print("{:16s} energy={:9.3f} J  energy/s={:9.3f} J/s  RTF={:8.3f}".format(
            row["method"], row["energy_mean_j"], row["energy_j_per_input_second"],
            row["real_time_factor"]))
    return summary


def join_accuracy(root, accuracy_path):
    """Optional energy-accuracy match on the SAME 12 recordings and network rates.

    Accuracy must come from ExpA's per_sequence.csv, scored with its frozen
    valid-GT, native-prediction-timestamp MPJPE/PCK implementation.
    """
    root = Path(root)
    q = json.loads((root / "metrics" / "qa.json").read_text())
    require(q["complete_dataset_evaluation"], "Only join complete energy cohorts")
    energy = read_csv(root / "metrics" / "summary.csv")
    recordings = read_csv(root / "metrics" / "per_sequence.csv")
    scored = read_csv(accuracy_path)
    matches = defaultdict(list)
    for score in scored:
        if score.get("dataset") != q["dataset"]:
            continue
        method = score["method"]
        if method not in NETWORK_HZ[q["dataset"]]:
            continue
        if not math.isclose(float(score["network_hz"]), NETWORK_HZ[q["dataset"]][method], abs_tol=1e-6):
            continue
        if method == "moveenetofk" and not math.isclose(float(score["flow_hz"]), 200, abs_tol=1e-6):
            continue
        matches[(method, score["sample_id"])].append(score)
    combined = []
    for item in energy:
        method = item["method"]
        selection = [x for x in recordings if x["method"] == method]
        per = []
        for record in selection:
            key = (method, record["source_sample_id"])
            rows = matches.get(key, [])
            require(len(rows) == 1, "Accuracy missing or ambiguous for " + str(key))
            per.append(rows[0])
        require(len(per) == 12, "Energy/accuracy cohort must contain 12 recordings")
        err = sum(float(x["sum_err_px"]) for x in per)
        n = sum(int(x["n_points"]) for x in per)
        hits = sum(int(x["correct_pck02"]) for x in per)
        pn = sum(int(x["n_pck_points"]) for x in per)
        require(n > 0 and pn > 0, "No evaluable valid GT joints")
        # Bootstrap over sequences, using the separate MPJPE/PCK denominators
        # saved by frozen ExpA. Never resample individual joint observations.
        rng = random.Random(BOOTSTRAP_SEED)
        err_boot, pck_boot = [], []
        for _ in range(BOOTSTRAP_DRAWS):
            subset = [per[rng.randrange(len(per))] for _ in per]
            err_boot.append(sum(float(x["sum_err_px"]) for x in subset) /
                            sum(int(x["n_points"]) for x in subset))
            pck_boot.append(100 * sum(int(x["correct_pck02"]) for x in subset) /
                            sum(int(x["n_pck_points"]) for x in subset))
        mpjpe_lo, mpjpe_hi = ci95(err_boot)
        pck_lo, pck_hi = ci95(pck_boot)
        combined.append({**item, "mpjpe_px": err / n, "pck_percent": 100 * hits / pn,
                         "mpjpe_ci95_low": mpjpe_lo, "mpjpe_ci95_high": mpjpe_hi,
                         "pck_ci95_low": pck_lo, "pck_ci95_high": pck_hi,
                         "accuracy_source": str(Path(accuracy_path).resolve())})
    write_csv(root / "metrics" / "energy_accuracy_summary.csv", combined, list(combined[0]))
    return combined


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--allow-partial", action="store_true", help="Diagnostics only")
    p.add_argument("--accuracy-per-sequence", type=Path,
                   help="Optional FULL ExpA metrics/per_sequence.csv, exact 12-sequence match required")
    args = p.parse_args()
    aggregate(args.run_dir, args.allow_partial)
    if args.accuracy_per_sequence:
        join_accuracy(args.run_dir, args.accuracy_per_sequence)
        print("Saved energy_accuracy_summary.csv")


if __name__ == "__main__":
    main()
