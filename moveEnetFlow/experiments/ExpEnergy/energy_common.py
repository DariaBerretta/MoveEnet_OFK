"""Shared, dependency-light protocol for the Energy + RTF benchmark.

Runs on the HOST; all dataset/model paths are inside the existing Docker container.
ExpA remains read-only and is the source of truth for CLI flags and KF settings.
"""
from __future__ import annotations

import csv
from decimal import Decimal
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys

HERE = Path(__file__).resolve().parent
FLOW = HERE.parent.parent
EXPA = HERE.parent / "ExpA"
sys.path.append(str(EXPA / "scripts"))
from expa_common import git_head, read_config, sha256  # noqa: E402

NETWORK_HZ = {
    "eh36m": {"movenet": 50, "moveenetofk": 5, "openpose": 50, "yolo": 50},
    "dhp19": {"movenet": 200, "moveenetofk": 5, "eventpointpose": 200},
    "moveiit": {"movenet": 200, "moveenetofk": 5, "eventpointpose": 200},
}
OUTPUT_HZ = 200
FLOW_HZ = 200
EXPECTED_SAMPLES = 12
EXPECTED_REPEATS = 5
DURATION_SOURCE = "YARP_data_log_first_last_AE_packet_timestamp"
METER = HERE / "measure_energy.py"  # Existing RAPL/NVML implementation; unchanged.

# Extract the first and last packet headers, never parsing individual events.
# Decimal avoids subtracting large Unix epoch timestamps as binary floats.
PACKET_SPAN_PY = r'''
import json, os, re, sys
p = sys.argv[1]
header = re.compile(rb'(?:^|\n)([0-9]+)[ \t]+([0-9]{10}\.[0-9]+)[ \t]+AE[ \t]+([0-9]+)[ \t]+')
with open(p, 'rb') as f:
    first = header.search(f.read(8192))
    if first is None or first.start() != 0:
        raise RuntimeError('Invalid first AE packet header: ' + p)
    first_id, first_t = int(first.group(1)), first.group(2).decode()
    size, window = os.fstat(f.fileno()).st_size, 262144
    while True:
        f.seek(max(0, size - window))
        candidates = list(header.finditer(f.read()))
        if candidates and int(candidates[-1].group(1)) > first_id:
            last = candidates[-1]
            break
        if window >= size:
            raise RuntimeError('Missing last AE packet header: ' + p)
        window = min(size, window * 2)
    print(json.dumps({'first': first_t, 'last': last.group(2).decode(),
                      'first_packet_id': first_id, 'last_packet_id': int(last.group(1))}))
'''


def require(condition, message):
    """Fail explicitly rather than silently accepting an incomplete benchmark."""
    if not condition:
        raise ValueError(message)


def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows, fields):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def append_csv(path, row, fields):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    needs_header = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        if needs_header:
            writer.writeheader()
        writer.writerow(row)
        stream.flush()


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def capture(command):
    """Run a read-only inspection command, with a finite timeout."""
    result = subprocess.run(list(map(str, command)), capture_output=True,
                            text=True, timeout=120, check=False)
    if result.returncode:
        raise RuntimeError("Command failed: {}\n{}".format(command, result.stderr[-2000:]))
    return result.stdout.strip()


def docker(container, *command):
    return capture(["docker", "exec", container, *map(str, command)])


def parse_latency_manifest(dataset):
    """Read existing ExpLatency selection as DATA, without sourcing a shell file."""
    file = HERE.parent / "ExpLatency" / "manifests" / (
        "h36m_samples.sh" if dataset == "eh36m" else "dhp19_samples.sh")
    require(file.is_file(), "Missing existing latency manifest: " + str(file))
    samples = []
    for line in file.read_text(encoding="utf-8").splitlines():
        match = re.fullmatch(r'\s*"((?:H|D)\d{2}\|[^\"]+)"\s*', line)
        if match is None:
            continue
        parts = match.group(1).split("|")
        if dataset == "eh36m":
            require(len(parts) == 7 and parts[0].startswith("H"), "Invalid eH36M manifest entry")
            sid, subject, seq, camera, _, event, rgb = parts
            require(camera.startswith("cam"), "Unexpected eH36M camera")
            sample = camera + "_" + subject + "_" + seq
            expected_event = "/data/eh36m_testing_set_S9S11/events/{}/ch0dvs/data.log".format(sample)
            require(event == expected_event and rgb.endswith("/" + sample + ".mp4"),
                    "eH36M paths do not match sample ID: " + sid)
        else:
            require(len(parts) == 8 and parts[0].startswith("D"), "Invalid DHP19 manifest entry")
            sid, subject, seq, camera, _, _, _, event = parts
            rgb = ""
            sample = seq + "/" + camera
            expected_event = "/data/dhp19_testing_set_S13toS17/{}/{}/data.log".format(seq, camera)
            require(event == expected_event and camera in ("ch2dvs", "ch3dvs"),
                    "DHP19 paths do not match sample ID: " + sid)
        samples.append({"dataset": dataset, "sample_id": sid, "source_sample_id": sample,
                        "event_file": event, "rgb_file": rgb, "subject": subject,
                        "gt_file": str(Path(event).parent.parent /
                                       Path(event).parent.name.replace("dvs", "GT200Hzskeleton") / "data.log")})
    require(len(samples) == EXPECTED_SAMPLES, "Expected 12 samples in " + str(file))
    require(len({x["sample_id"] for x in samples}) == EXPECTED_SAMPLES, "Duplicate sample ID")
    return samples


def parse_moveiit_reference(reference):
    """Use the historically selected 12 sequences; never invent a new subset."""
    require(reference is not None, "Move-IIT requires --moveiit-reference-dir")
    directory = Path(reference)
    file = directory / "samples_durations.csv"
    require(file.is_file(), "Missing Move-IIT samples_durations.csv: " + str(file))
    original = read_csv(file)
    require(len(original) == EXPECTED_SAMPLES, "Move-IIT reference must contain 12 samples")
    config_file = directory / "config.json"
    if config_file.is_file():
        recorded = json.loads(config_file.read_text(encoding="utf-8"))
        require(set(recorded["sample_ids"]) == {r["sample_id"] for r in original},
                "Move-IIT reference configuration and samples differ")
    samples = []
    for row in original:
        sid, subject, seq = row["sample_id"], row["subject"], row["sequence"]
        require(re.fullmatch(r"M\d{2}", sid) is not None, "Invalid Move-IIT ID: " + sid)
        require(subject in ("luna", "simon") and re.fullmatch(r"[a-z]+(?:-[a-z]+)?_[fs]\d+", seq),
                "Unexpected Move-IIT subject/sequence")
        event = "/data/move-iit-it_testing/{}/{}/atis-s/data.log".format(subject, seq)
        gt_subject = "P1_luna" if subject == "luna" else "P11_simon"
        gt = "/data/move-iit-it_testing/GT/{}/{}_joint_projections.csv".format(gt_subject, seq)
        require(row["event_file"] == event and row["gt_file"] == gt,
                "Move-IIT reference paths differ from expected dataset layout")
        require(row["duration_source"] == DURATION_SOURCE,
                "Move-IIT reference uses a different input-duration definition")
        require(Decimal(row["duration_s"]) > 0, "Non-positive reference event duration")
        samples.append({"dataset": "moveiit", "sample_id": sid,
                        "source_sample_id": "{}/{}/atis-s".format(subject, seq),
                        "event_file": event, "gt_file": gt, "rgb_file": "",
                        "subject": subject, "reference_duration_s": row["duration_s"]})
    require(len({x["sample_id"] for x in samples}) == EXPECTED_SAMPLES, "Duplicate Move-IIT IDs")
    return sorted(samples, key=lambda row: row["sample_id"])


def load_samples(dataset, reference=None):
    require(dataset in NETWORK_HZ, "Unsupported dataset")
    samples = parse_moveiit_reference(reference) if dataset == "moveiit" else parse_latency_manifest(dataset)
    return samples


def build_inference_command(dataset, method, sample, device, container, binary_dir, server_log="/tmp/unused.log"):
    """Reuse ExpA's exact CLI builder while disabling CSV output during timing.

    The host session directory need not be mounted inside Docker. No output or
    GPU telemetry file is written by an inference process inside the container.
    """
    require(method in NETWORK_HZ[dataset], "Method not in energy protocol")
    from importlib.util import module_from_spec, spec_from_file_location
    module_name = "_energy_expa_runner"
    if module_name not in sys.modules:
        spec = spec_from_file_location(module_name, EXPA / "scripts" / "run_experiment.py")
        module = module_from_spec(spec)
        spec.loader.exec_module(module)
        sys.modules[module_name] = module
    build = sys.modules[module_name].command_for
    config = read_config(dataset)
    hz = NETWORK_HZ[dataset][method]
    args = build(config, method, hz,
                 Path(sample["rgb_file"] if method in ("openpose", "yolo") else sample["event_file"]),
                 Path("/tmp/unused_prediction.csv"), Path(server_log),
                 Path("/tmp/unused_gpu.csv"), Path(binary_dir), device)
    clean = []
    skip_next = False
    for i, arg in enumerate(args):
        if skip_next:
            skip_next = False
            continue
        if arg in ("--output_csv", "--output_csv_f", "--gpu_file", "--server_log"):
            require(i + 1 < len(args), "Missing value after " + arg)
            skip_next = True
            continue
        clean.append(arg)
    clean.append("--no_csv")
    base = "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
    if method == "openpose":
        env = ["env", "-u", "VIRTUAL_ENV", "PATH=" + base]
    else:
        env = ["env", "VIRTUAL_ENV=/opt/venv", "PATH=/opt/venv/bin:" + base]
    return ["docker", "exec", container, *env, *map(str, clean)]


def packet_span(container, event_file):
    """Derive input duration from recorded event timestamps, not output cadence."""
    result = json.loads(docker(container, "/opt/venv/bin/python", "-c", PACKET_SPAN_PY, event_file))
    duration = Decimal(result["last"]) - Decimal(result["first"])
    require(duration.is_finite() and duration > 0 and result["last_packet_id"] > result["first_packet_id"],
            "Invalid AE duration for " + event_file)
    return {"input_start_s": result["first"], "input_end_s": result["last"],
            "input_span_s": str(duration), "duration_source": DURATION_SOURCE,
            "first_packet_id": result["first_packet_id"],
            "last_packet_id": result["last_packet_id"]}


def finished_log(method, path):
    """A successful exit code alone is not evidence of complete replay."""
    log = Path(path)
    if not log.is_file():
        return False
    text = log.read_text(errors="replace")
    if re.search(r"Termination signal received|context canceled|Traceback \(most recent call last\)", text):
        return False
    if method in ("movenet", "moveenetofk"):
        return "Finished processing event file." in text
    if method in ("openpose", "yolo"):
        return "End of video reached" in text
    if method == "eventpointpose":
        return ("Events read:" in text and "PointNet requests:" in text and
                re.search(r"Server ERROR responses:\s*0(?:\s|$)", text) is not None and
                "EventPointPose request failed:" not in text)
    return False


def schedule(samples, dataset, repeats):
    """Rotate methods by sample AND repetition to balance measurement order."""
    methods = list(NETWORK_HZ[dataset])
    result = []
    for sample_index, sample in enumerate(samples):
        for rep in range(1, repeats + 1):
            shift = (sample_index + rep - 1) % len(methods)
            ordered = methods[shift:] + methods[:shift]
            for position, method in enumerate(ordered, 1):
                result.append({**sample, "method": method, "network_hz": NETWORK_HZ[dataset][method],
                               "flow_hz": FLOW_HZ if method == "moveenetofk" else "",
                               "output_hz": OUTPUT_HZ, "repetition": rep,
                               "order_id": "R{}".format(rep), "order_position": position})
    return result


def successful_attempts(session):
    """Return ONLY complete, log-verified attempts, keyed by sample/method/repeat.

    A failed manifest attempt may still have an OK meter row (e.g. incomplete
    replay log). Do not mistake that for a completed trial on --resume.
    """
    manifest = Path(session) / "run_manifest.csv"
    meter = Path(session) / "energy_measurements.csv"
    if not manifest.is_file():
        # A killed runner may leave an orphan meter row before its manifest
        # entry was appended. Never count that row as successfully completed.
        return {}
    require(meter.is_file(), "Manifest exists but energy meter data are missing")
    energy_rows = read_csv(meter)
    by_log = {}
    for row in energy_rows:
        log = row["log_path"]
        require(log not in by_log, "Duplicate meter log path: " + log)
        by_log[log] = row
    successes = {}
    for row in read_csv(manifest):
        key = (row["sample_id"], row["method"], row["order_id"])
        if row["status"] != "OK":
            continue
        require(key not in successes, "Duplicate successful manifest entry: " + str(key))
        require(row["log_path"] in by_log, "Success missing from energy meter: " + str(key))
        energy = by_log[row["log_path"]]
        require(energy["status"] == "OK" and energy["exit_code"] in ("0", "0.0"),
                "Meter status is inconsistent with manifest: " + str(key))
        require((energy["sample_id"], energy["model"], energy["order_id"]) == key,
                "Meter and manifest identify different trials: " + str(key))
        require(row["command_sha256"] == sha256_bytes(energy["command"].encode()),
                "Recorded command differs from measured command: " + str(key))
        require(finished_log(row["method"], row["log_path"]),
                "Successful attempt has incomplete log: " + str(key))
        successes[key] = (row, energy)
    return successes
