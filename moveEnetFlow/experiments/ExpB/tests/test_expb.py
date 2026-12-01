"""Dataset-free regression checks for the ExpB experiment grid and reuse rules."""
import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

EXPB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXPB))
from run_experiment import (FLOW_RATES, METHODS, NETWORK_RATES,
                            command_for, common_recordings, read_config,
                            reusable_predictions)


class ExpBTests(unittest.TestCase):
    def test_grid(self):
        self.assertEqual(NETWORK_RATES, (2, 5, 10, 20))
        self.assertEqual(FLOW_RATES, (50, 100, 200))
        self.assertEqual(METHODS, ('moveenetofk', 'movenet'))
        for dataset, roi in [('eh36m', 20), ('dhp19', 10), ('moveiit', 35)]:
            self.assertEqual(read_config(dataset)['kf']['roi'], roi)

    def test_flow_flag_and_baseline(self):
        cfg = read_config('dhp19')
        for flow in FLOW_RATES:
            cmd = command_for({**cfg, 'flow_hz': flow}, 'moveenetofk', 5,
                              Path('input'), Path('out'), Path('server'),
                              Path('gpu'), Path('build'), 'cpu')
            self.assertEqual(float(cmd[cmd.index('--flow_period') + 1]), 1.0 / flow)
            self.assertNotIn('--moveenet_only', cmd)
        cmd = command_for(cfg, 'movenet', 5, Path('input'), Path('out'),
                          Path('server'), Path('gpu'), Path('build'), 'cpu')
        self.assertIn('--moveenet_only', cmd)

    def test_only_shared_recordings(self):
        a = {'sample_id': 'a', 'input_path': 'event/a', 'gt_path': 'gt/a'}
        b = {'sample_id': 'b', 'input_path': 'event/b', 'gt_path': 'gt/b'}
        def fake_inventory(cfg, method):
            return ([a, b] if method == 'moveenetofk' else [a]), []
        with patch('run_experiment.inventory', side_effect=fake_inventory):
            common, rejected = common_recordings({'dataset': 'dhp19'}, METHODS)
        self.assertEqual([x['sample_id'] for x in common['moveenetofk']], ['a'])
        self.assertEqual(len(rejected), 1)

    def test_run_validate_and_resume_with_mock_binary(self):
        # Exercise the actual CLI with a synthetic one-recording DHP19 dataset.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / 'events' / 'S13_1_1'
            (data / 'ch2dvs').mkdir(parents=True)
            (data / 'ch2GT200Hzskeleton').mkdir()
            (data / 'ch2dvs' / 'data.log').write_text('synthetic input\n')
            (data / 'ch2GT200Hzskeleton' / 'data.log').write_text('synthetic GT\n')
            config = read_config('dhp19')
            config['event_root'] = str(root / 'events')
            config['gt_root'] = str(root / 'events')
            model = root / 'model.pth'
            model.write_bytes(b'fake checkpoint')
            config['movenet_checkpoint'] = str(model)
            config_dir = root / 'config'
            config_dir.mkdir()
            (config_dir / 'dhp19.yaml').write_text(json.dumps(config))
            binary_dir = root / 'build'
            binary_dir.mkdir()
            mock = binary_dir / 'moveEnetOFK_offline'
            mock.write_text("""#!/usr/bin/env python3
import pathlib, sys
args = sys.argv[1:]
output = pathlib.Path(args[args.index('--output_csv_f') + 1])
columns = ','.join('joint{}_{}'.format(j, c) for j in range(13) for c in 'xy')
with output.open('w') as stream:
    stream.write('timestamp,latency,' + columns + '\\n')
    for i in range(12):
        stream.write('{:.3f},0,'.format(i * .005) + ','.join('10' for _ in range(26)) + '\\n')
""")
            mock.chmod(0o755)
            runner = str(EXPB / 'run_experiment.py')
            command = [sys.executable, runner, '--dataset', 'dhp19',
                       '--config-dir', str(config_dir), '--binary-dir', str(binary_dir),
                       '--results-root', str(root / 'out'), '--run-id', 'mock',
                       '--limit', '1', '--network-hz', '5', '--flow-hz', '50',
                       '--flow-hz', '100', '--method', 'moveenetofk',
                       '--method', 'movenet']
            completed = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(completed.returncode, 0, completed.stderr + completed.stdout)
            result_dir = root / 'out' / 'ExpB' / 'mock'
            with (result_dir / 'manifest.csv').open(newline='') as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 3)  # 2 OFK flow rates + 1 MoveEnet-only.
            self.assertTrue(all(r['status'] == 'complete' for r in rows))
            self.assertEqual(sorted(r['flow_hz'] for r in rows), ['', '100', '50'])
            checked = subprocess.run([sys.executable, str(EXPB / 'validate_results.py'),
                                      '--run-dir', str(result_dir)], capture_output=True, text=True)
            self.assertEqual(checked.returncode, 0, checked.stdout + checked.stderr)
            resumed = subprocess.run(command + ['--resume'], capture_output=True, text=True)
            self.assertEqual(resumed.returncode, 0, resumed.stdout + resumed.stderr)
            self.assertIn('SKIP complete', resumed.stdout)

    def test_reuse_existing_expa_output(self):
        # A compatible complete ExpA CSV is referenced, never modified.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = read_config('dhp19')
            checkpoint = root / 'model.pth'
            checkpoint.write_bytes(b'fake checkpoint')
            cfg['movenet_checkpoint'] = str(checkpoint)
            from run_experiment import sha256
            (root / 'config.yaml').write_text(json.dumps({'config': cfg}))
            (root / 'metadata.json').write_text(json.dumps({
                'binary_sha256': {'binary': 'matching-sha'},
                'checkpoint_sha256': {'movenet_checkpoint': sha256(checkpoint)}}))
            pred = root / 'pred.csv'
            cols = ['timestamp'] + ['joint{}_{}'.format(j, c) for j in range(13) for c in 'xy']
            with pred.open('w', newline='') as stream:
                writer = csv.writer(stream)
                writer.writerow(cols)
                writer.writerow([0.0] + [10] * 26)
                writer.writerow([0.005] + [10] * 26)
            with (root / 'manifest.csv').open('w', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=['method', 'sample_id',
                    'network_hz', 'flow_hz', 'prediction_csv', 'status'])
                writer.writeheader()
                writer.writerow({'method': 'movenet', 'sample_id': 'example',
                    'network_hz': 5, 'flow_hz': '', 'prediction_csv': pred, 'status': 'complete'})
            reused = reusable_predictions([root], cfg, 'matching-sha')
            self.assertEqual(len(reused), 1)
            self.assertEqual(reused[('movenet', 'example', 5)][0]['prediction_csv'], str(pred))

    def test_reuse_rejects_mismatched_binary(self):
        cfg = read_config('dhp19')
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'config.yaml').write_text(json.dumps({'config': cfg}))
            (root / 'metadata.json').write_text(json.dumps({'binary_sha256': {'binary': 'x'}}))
            with self.assertRaises(ValueError):
                reusable_predictions([root], cfg, 'y')


if __name__ == '__main__':
    unittest.main()
