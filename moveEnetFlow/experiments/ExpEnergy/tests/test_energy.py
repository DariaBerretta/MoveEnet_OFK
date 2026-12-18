"""No-GPU tests for Energy/RTF rates, sampling, provenance, and aggregation."""
import csv
import json
import math
from pathlib import Path
import shlex
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from energy_common import (DURATION_SOURCE, FLOW_HZ, NETWORK_HZ, OUTPUT_HZ,
                           build_inference_command, load_samples, schedule,
                           sha256_bytes, successful_attempts, write_csv)
from analyze_results import aggregate, bootstrap
from validate_results import inspect


class EnergyTests(unittest.TestCase):
    def test_fixed_cohort_and_operating_points(self):
        self.assertEqual(set(NETWORK_HZ), {"eh36m", "dhp19", "moveiit"})
        self.assertEqual(OUTPUT_HZ, 200)
        self.assertEqual(FLOW_HZ, 200)
        self.assertEqual(NETWORK_HZ["dhp19"]["movenet"], 200)
        self.assertEqual(NETWORK_HZ["eh36m"]["movenet"], 50)
        self.assertEqual(NETWORK_HZ["moveiit"]["eventpointpose"], 200)
        self.assertEqual(len(load_samples("eh36m")), 12)
        self.assertEqual(len(load_samples("dhp19")), 12)

    def test_balanced_schedule(self):
        totals = 0
        for dataset in ("eh36m", "dhp19"):
            jobs = schedule(load_samples(dataset), dataset, 5)
            totals += len(jobs)
            self.assertEqual(len(jobs), 12 * len(NETWORK_HZ[dataset]) * 5)
            counts = {}
            for row in jobs:
                key = (row["method"], row["order_position"])
                counts[key] = counts.get(key, 0) + 1
            self.assertEqual(set(counts.values()), {60 // len(NETWORK_HZ[dataset])})
        self.assertEqual(totals, 420)

    def test_command_reuses_expa_and_has_no_prediction_csv(self):
        for dataset in ("eh36m", "dhp19"):
            sample = load_samples(dataset)[0]
            for method in NETWORK_HZ[dataset]:
                cmd = build_inference_command(dataset, method, sample,
                                              "cuda:0", "fake-container", "/workspace/moveEnetFlow/build")
                self.assertEqual(cmd[:3], ["docker", "exec", "fake-container"])
                self.assertIn("--no_csv", cmd)
                self.assertNotIn("--output_csv_f", cmd)
                self.assertNotIn("--output_csv", cmd)
                self.assertNotIn("--gpu_file", cmd)
                self.assertNotIn("--server_log", cmd)
                self.assertAlmostEqual(float(cmd[cmd.index("--net_period") + 1]),
                                       1.0 / NETWORK_HZ[dataset][method])
                if method == "moveenetofk":
                    self.assertIn("--of_gain", cmd)
                    self.assertEqual(cmd[cmd.index("--of_gain") + 1], "1.0")
                    self.assertIn("--use_lc", cmd)
                if method == "movenet":
                    self.assertIn("--moveenet_only", cmd)

    def test_moveiit_requires_real_reference(self):
        with self.assertRaises(ValueError):
            load_samples("moveiit")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            records = []
            for i in range(1, 13):
                sid = "M{:02d}".format(i)
                seq = "box_f{}".format(i)
                records.append({"sample_id": sid, "subject": "luna", "sequence": seq,
                                "event_file": "/data/move-iit-it_testing/luna/{}/atis-s/data.log".format(seq),
                                "gt_file": "/data/move-iit-it_testing/GT/P1_luna/{}_joint_projections.csv".format(seq),
                                "duration_source": DURATION_SOURCE, "duration_s": "8.00000000"})
            write_csv(root / "samples_durations.csv", records, list(records[0]))
            self.assertEqual(len(load_samples("moveiit", root)), 12)
            records[0]["event_file"] = "/wrong/path"
            write_csv(root / "samples_durations.csv", records, list(records[0]))
            with self.assertRaises(ValueError):
                load_samples("moveiit", root)

    def test_cluster_bootstrap_no_repetition_inflation(self):
        rows = [dict(energy_j=10.0, wall_seconds=2.0, input_span_s=1.0),
                dict(energy_j=20.0, wall_seconds=4.0, input_span_s=2.0)]
        self.assertEqual(bootstrap(rows, draws=20), bootstrap(rows, draws=20))
        self.assertEqual(bootstrap(rows, draws=20)["rtf"], (2.0, 2.0))

    def _synthetic_session(self, root):
        """Build three consistent model replays for one DHP19 recording."""
        sample = load_samples("dhp19")[0]
        methods = NETWORK_HZ["dhp19"]
        config = {"protocol": "ExpEnergy_RTF_v1", "dataset": "dhp19",
                  "methods": methods, "sample_ids": [sample["sample_id"]],
                  "repeats": 1, "duration_source": DURATION_SOURCE,
                  "expa_config": {"kf": {"pu": .36, "muD": .01, "muV": .01,
                                            "roi": 10, "of_gain": 1.0}}}
        (root / "config.json").write_text(json.dumps(config))
        spans = {"input_span_s": "10.0", "duration_source": DURATION_SOURCE}
        write_csv(root / "samples.csv", [{**sample, **spans}], list({**sample, **spans}))
        manifests, meters = [], []
        for i, method in enumerate(methods, 1):
            cmd = build_inference_command("dhp19", method, sample, "cuda:0", "docker", "/workspace/moveEnetFlow/build")
            log = root / "runs" / (method + ".log")
            log.parent.mkdir(exist_ok=True)
            if method == "eventpointpose":
                log.write_text("Events read: 100\nPointNet requests: 10\nServer ERROR responses: 0\n")
            else:
                log.write_text("Finished processing event file. Packets: 100\n")
            manifests.append({"sample_id": sample["sample_id"], "method": method,
                              "order_id": "R1", "source_sample_id": sample["source_sample_id"],
                              "input_span_s": "10.0", "status": "OK", "log_path": str(log),
                              "command_sha256": sha256_bytes(shlex.join(cmd).encode())})
            meters.append({"sample_id": sample["sample_id"], "model": method,
                           "order_id": "R1", "status": "OK", "exit_code": "0",
                           "command": shlex.join(cmd), "log_path": str(log),
                           "measured_compute_energy_j": str(i * 10),
                           "cpu_package_energy_j": str(i * 6),
                           "gpu_energy_j": str(i * 4), "wall_seconds": str(i * 2),
                           "gpu_uuid": "GPU-X", "nvidia_driver": "580.0",
                           "order_position": str(i)})
        write_csv(root / "run_manifest.csv", manifests, list(manifests[0]))
        write_csv(root / "energy_measurements.csv", meters, list(meters[0]))
        return manifests, meters

    def test_meter_manifest_validation_and_aggregation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifests, meters = self._synthetic_session(root)
            self.assertEqual(len(successful_attempts(root)), 3)
            report = inspect(root, allow_partial=True)
            self.assertEqual(report["missing"], 0)
            self.assertFalse(report["complete_dataset_evaluation"])
            summary = aggregate(root, allow_partial=True)
            self.assertEqual(len(summary), 3)
            ofk = next(x for x in summary if x["method"] == "moveenetofk")
            self.assertAlmostEqual(ofk["real_time_factor"], .4)
            self.assertAlmostEqual(ofk["energy_j_per_input_second"], 2.0)
            meters[0]["gpu_energy_j"] = "999.0"
            write_csv(root / "energy_measurements.csv", meters, list(meters[0]))
            with self.assertRaises(ValueError):
                inspect(root, allow_partial=True)

    def test_failed_attempt_cannot_be_reused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifests, meters = self._synthetic_session(root)
            # A successful meter exit with an incomplete replay is NOT a success.
            manifests[0]["status"] = "FAILED"
            write_csv(root / "run_manifest.csv", manifests, list(manifests[0]))
            self.assertEqual(len(successful_attempts(root)), 2)
            with self.assertRaises(ValueError):
                inspect(root, allow_partial=False)


if __name__ == "__main__":
    unittest.main()
