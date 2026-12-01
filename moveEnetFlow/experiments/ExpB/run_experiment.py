#!/usr/bin/env python3
"""Experiment B: compare MoveEnet and MoveEnetOFK across optical-flow rates."""
import argparse
import csv
import datetime as dt
import json
import importlib.util
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'ExpA' / 'scripts'))
from expa_common import (DEFAULT_RESULTS, FLOW, append_log, git_head, inventory,
                         read_config, safe_stem, sha256, write_csv)
# Load the frozen ExpA runner under a distinct module name (no circular import).
spec = importlib.util.spec_from_file_location('expa_runner', HERE.parent / 'ExpA' / 'scripts' / 'run_experiment.py')
expa_runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(expa_runner)
FIELDS, EXCLUDED_FIELDS = expa_runner.FIELDS, expa_runner.EXCLUDED_FIELDS
command_for = expa_runner.command_for
count_prediction_rows = expa_runner.count_prediction_rows
execute_trial = expa_runner.execute_trial

NETWORK_RATES = (2, 5, 10, 20)
FLOW_RATES = (50, 100, 200)
METHODS = ('moveenetofk', 'movenet')
FIELDS_B = FIELDS + ('source_run',)


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', choices=('eh36m', 'dhp19', 'moveiit'), required=True)
    p.add_argument('--method', action='append', choices=METHODS)
    p.add_argument('--network-hz', type=int, action='append', choices=NETWORK_RATES)
    p.add_argument('--flow-hz', type=int, action='append', choices=FLOW_RATES)
    p.add_argument('--results-root', default=os.environ.get('HPE_RESULTS_ROOT', DEFAULT_RESULTS))
    p.add_argument('--run-id')
    p.add_argument('--binary-dir', type=Path, default=FLOW / 'build')
    p.add_argument('--config-dir', type=Path, help='Override ExpA dataset config for tests')
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--limit', type=int, default=0, help='Smoke tests only: recording limit')
    p.add_argument('--reuse-expa-run-dir', type=Path, action='append', default=[],
                   help='Reuse compatible, completed ExpA predictions at 200 Hz flow')
    p.add_argument('--trial-timeout-s', type=float, default=3600)
    p.add_argument('--dry-run', action='store_true')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--keep-going', action='store_true')
    return p.parse_args()


def common_recordings(config, methods):
    """Use exactly the same GT-paired event recordings for both methods."""
    found, excluded = {}, []
    for method in METHODS:
        good, bad = inventory(config, method)
        found[method] = {r['sample_id']: r for r in good}
        excluded.extend(bad)
    common = set.intersection(*(set(v) for v in found.values()))
    for method in METHODS:
        for name in sorted(set(found[method]) - common):
            excluded.append({**found[method][name], 'reason': 'missing_in_comparator'})
    if not common:
        raise RuntimeError('No common GT-paired recordings')
    return {m: [found[m][s] for s in sorted(common)] for m in methods}, excluded


def reusable_predictions(directories, config, binary_hash):
    """Index only ExpA outputs with matching model, KF, and C++ binary provenance."""
    indexed = {}
    for directory in directories:
        directory = directory.resolve()
        old = json.loads((directory / 'config.yaml').read_text())['config']
        meta = json.loads((directory / 'metadata.json').read_text())
        if any(old[k] != config[k] for k in
               ('dataset', 'sensor', 'kf', 'movenet_checkpoint', 'output_hz',
                'gt_offset_s', 'max_gt_gap_s')) or old['flow_hz'] != 200:
            raise ValueError('Incompatible ExpA configuration: ' + str(directory))
        old_hashes = meta['binary_sha256']
        if binary_hash is None or binary_hash not in old_hashes.values():
            raise ValueError('ExpA binary checksum differs: ' + str(directory))
        if meta['checkpoint_sha256']['movenet_checkpoint'] != sha256(config['movenet_checkpoint']):
            raise ValueError('ExpA checkpoint checksum differs: ' + str(directory))
        with (directory / 'manifest.csv').open(newline='', encoding='utf-8') as stream:
            for row in csv.DictReader(stream):
                if row['method'] not in METHODS or row['status'] != 'complete':
                    continue
                if row['method'] == 'moveenetofk' and float(row['flow_hz']) != 200:
                    continue
                key = (row['method'], row['sample_id'], int(float(row['network_hz'])))
                if key in indexed:
                    raise ValueError('Duplicate reusable ExpA trial: ' + str(key))
                if count_prediction_rows(Path(row['prediction_csv'])) < 2:
                    raise ValueError('Invalid reusable prediction: ' + row['prediction_csv'])
                indexed[key] = (row, directory)
    return indexed


def main():
    opt = arguments()
    if opt.limit < 0 or not math.isfinite(opt.trial_timeout_s) or opt.trial_timeout_s <= 0:
        raise ValueError('Invalid limit or timeout')
    if opt.resume and not opt.run_id:
        raise ValueError('--resume requires --run-id')
    methods = opt.method or list(METHODS)
    networks = opt.network_hz or list(NETWORK_RATES)
    flows = opt.flow_hz or list(FLOW_RATES)
    if len(set(methods)) != len(methods) or len(set(networks)) != len(networks) or len(set(flows)) != len(flows):
        raise ValueError('Repeated method or rate')

    config = read_config(opt.dataset, opt.config_dir)  # Read-only: ExpA is frozen.
    pairs, excluded = common_recordings(config, methods)
    binary = opt.binary_dir.resolve() / 'moveEnetOFK_offline'
    binary_hash = sha256(binary)
    reusable = reusable_predictions(opt.reuse_expa_run_dir, config, binary_hash)
    now = dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    run_id = opt.run_id or ('expb_' + opt.dataset + '_' + now)
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', run_id):
        raise ValueError('Invalid run ID')
    root = Path(opt.results_root).expanduser().resolve() / 'ExpB' / run_id
    if root.exists() != opt.resume:
        raise FileExistsError('Run exists, or --resume names a missing run: ' + str(root))
    selection = {'methods': methods, 'network_hz': networks, 'flow_hz': flows,
                 'limit': opt.limit, 'device': opt.device,
                 'binary_dir': str(opt.binary_dir.resolve()),
                 'config_dir': str(opt.config_dir.resolve()) if opt.config_dir else None,
                 'reuse_expa_run_dirs': [str(p.resolve()) for p in opt.reuse_expa_run_dir]}
    snapshot = {'config': config, 'selection': selection}
    if opt.resume:
        if json.loads((root / 'config.yaml').read_text()) != snapshot:
            raise ValueError('Resume configuration differs')
    else:
        root.mkdir(parents=True)
        (root / 'config.yaml').write_text(json.dumps(snapshot, indent=2) + '\n')

    plan = []
    for method in methods:
        for source in (pairs[method][:opt.limit] if opt.limit else pairs[method]):
            for net in networks:
                for flow in (flows if method == 'moveenetofk' else [None]):
                    tag = safe_stem(source['sample_id'])
                    rel = Path(opt.dataset) / method / ('nn_{}Hz'.format(net))
                    if flow is not None:
                        rel /= 'of_{}Hz'.format(flow)
                    pred = root / 'predictions' / rel / (tag + '.csv')
                    log = root / 'logs' / rel / (tag + '.log')
                    gpu = root / 'telemetry' / rel / (tag + '.gpu.csv')
                    cfg = {**config, 'flow_hz': flow or 200}
                    cmd = command_for(cfg, method, net, Path(source['input_path']), pred,
                                      log, gpu, opt.binary_dir.resolve(), opt.device)
                    old = reusable.get((method, source['sample_id'], net)) if flow in (None, 200) else None
                    if old and (old[0]['input_path'] != source['input_path'] or
                                old[0]['gt_path'] != source['gt_path']):
                        raise ValueError('ExpA source/GT paths differ for ' + source['sample_id'])
                    if old:
                        row, origin = old
                        pred = Path(row['prediction_csv'])
                        cmd = json.loads(row['command_json'])
                        log = Path(row['log_file'])
                    plan.append({**source, 'network_hz': net, 'flow_hz': flow or '',
                                 'output_hz': 200, 'prediction_csv': str(pred),
                                 'log_file': str(log), 'server_log': '', 'gpu_log': str(gpu) if not old else row['gpu_log'],
                                 'command_json': json.dumps(cmd), 'status': 'complete' if old else 'planned',
                                 'return_code': 0 if old else '', 'elapsed_s': row['elapsed_s'] if old else '',
                                 'prediction_rows': row['prediction_rows'] if old else '', 'error': '',
                                 'source_run': str(origin) if old else ''})

    metadata = {'git_head': git_head(), 'binary_sha256': binary_hash,
                'checkpoint_sha256': sha256(config['movenet_checkpoint']),
                'created_utc': now, 'protocol': 'ExpB/GT_valid_PCK@0.2',
                'configuration': snapshot, 'dry_run': opt.dry_run}
    if opt.resume:
        previous_meta = json.loads((root / 'metadata.json').read_text())
        for key in ('git_head', 'binary_sha256', 'checkpoint_sha256', 'configuration'):
            if metadata[key] != previous_meta[key]:
                raise ValueError('Cannot resume after changing ' + key)
    else:
        (root / 'metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    write_csv(root / 'excluded.csv', excluded, EXCLUDED_FIELDS)
    manifest = root / 'manifest.csv'
    if opt.resume:
        with manifest.open(newline='', encoding='utf-8') as stream:
            previous = {r['prediction_csv']: r for r in csv.DictReader(stream)}
        if set(previous) != {r['prediction_csv'] for r in plan}:
            raise ValueError('Resume worklist changed')
        for row in plan:
            old = previous[row['prediction_csv']]
            for key in ('command_json', 'input_path', 'gt_path', 'source_run'):
                if row[key] != old[key]:
                    raise ValueError('Resume changed ' + key)
            row.update({k: old[k] for k in ('status', 'return_code', 'elapsed_s', 'prediction_rows', 'error')})
    write_csv(manifest, plan, FIELDS_B)
    print('Run:', root, '| trials:', len(plan), '| reused:', sum(bool(r['source_run']) for r in plan))
    if opt.dry_run:
        for row in plan[:12]:
            print('PLAN:', row['method'], row['sample_id'], row['network_hz'], row['flow_hz'] or '-',
                  'reused' if row['source_run'] else 'new')
        return 0
    if binary_hash is None:
        raise FileNotFoundError('Offline binary not built: ' + str(binary))
    failed = 0
    for i, row in enumerate(plan, 1):
        pred = Path(row['prediction_csv'])
        if row['status'] == 'complete' and count_prediction_rows(pred) >= 2:
            print('[{}/{}] SKIP complete'.format(i, len(plan)), row['method'], row['sample_id'])
            continue
        if row['source_run']:
            raise RuntimeError('A reused ExpA prediction is missing or invalid: ' + str(pred))
        pred.parent.mkdir(parents=True, exist_ok=True)
        log = Path(row['log_file'])
        log.parent.mkdir(parents=True, exist_ok=True)
        Path(row['gpu_log']).parent.mkdir(parents=True, exist_ok=True)
        if pred.exists():
            pred.unlink()  # A previous failed trial only.
        row['status'] = 'running'
        write_csv(manifest, plan, FIELDS_B)
        start = time.monotonic()
        interrupted = False
        with log.open('w') as stream:
            try:
                code = execute_trial(json.loads(row['command_json']), stream, opt.trial_timeout_s)
            except subprocess.TimeoutExpired:
                code = 124
                row['error'] = 'trial timed out'
            except KeyboardInterrupt:
                code = 130
                row['error'] = 'interrupted'
                interrupted = True
            except OSError as exc:
                code = 127
                row['error'] = str(exc)
        row['return_code'] = code
        row['elapsed_s'] = round(time.monotonic() - start, 4)
        try:
            n = count_prediction_rows(pred)
            row['prediction_rows'] = n
            if code != 0 or n < 2:
                raise ValueError('return_code={} rows={}'.format(code, n))
            row['status'] = 'complete'
        except (ValueError, OSError) as exc:
            row['status'] = 'failed'
            row['error'] = '; '.join(x for x in (row['error'], str(exc)) if x)
            failed += 1
        write_csv(manifest, plan, FIELDS_B)
        append_log(root / 'audit.jsonl', {'sample_id': row['sample_id'],
                   'method': row['method'], 'network_hz': row['network_hz'],
                   'flow_hz': row['flow_hz'], 'status': row['status'], 'error': row['error']})
        print('[{}/{}]'.format(i, len(plan)), row['status'], row['method'],
              row['sample_id'], row['network_hz'], row['flow_hz'], flush=True)
        if interrupted:
            return 130
        if failed and not opt.keep_going:
            return 1
    print('Complete:', sum(r['status'] == 'complete' for r in plan), '/', len(plan))
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
