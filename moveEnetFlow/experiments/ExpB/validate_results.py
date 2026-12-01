#!/usr/bin/env python3
"""Validate Experiment B predictions, provenance, and actual output cadence."""
import argparse
import csv
import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'ExpA' / 'scripts'))
from expa_common import write_csv
from run_experiment import count_prediction_rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir', required=True, type=Path)
    p.add_argument('--allow-incomplete', action='store_true')
    opt = p.parse_args()
    root = opt.run_dir
    snapshot = json.loads((root / 'config.yaml').read_text())
    selected = snapshot['selection']
    dataset = snapshot['config']['dataset']
    with (root / 'manifest.csv').open(newline='', encoding='utf-8') as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError('Empty manifest')
    issues, timing, seen = [], [], set()
    for r in rows:
        key = (r['method'], r['sample_id'], int(float(r['network_hz'])), r['flow_hz'])
        if key in seen:
            issues.append((key, 'duplicate operating point'))
        seen.add(key)
        method, net = r['method'], int(float(r['network_hz']))
        flow = float(r['flow_hz']) if r['flow_hz'] else None
        if (r['dataset'] != dataset or method not in selected['methods'] or
                net not in selected['network_hz'] or
                (flow not in selected['flow_hz'] if method == 'moveenetofk' else flow is not None)):
            issues.append((key, 'rate or method outside selected grid'))
        if float(r['output_hz']) != 200 or not Path(r['input_path']).is_file() or not Path(r['gt_path']).is_file():
            issues.append((key, 'output frequency, input, or GT invalid'))
        if r['status'] != 'complete':
            if not opt.allow_incomplete:
                issues.append((key, 'status=' + r['status']))
            continue
        try:
            pred = Path(r['prediction_csv'])
            n = count_prediction_rows(pred)
            if n < 2:
                raise ValueError('Too few predictions')
            if r['prediction_rows'] and int(r['prediction_rows']) != n:
                raise ValueError('Prediction row count differs from manifest')
            with pred.open(newline='', encoding='utf-8') as stream:
                timestamps = [float(x['timestamp']) for x in csv.DictReader(stream)]
            step = [b - a for a, b in zip(timestamps[:-1], timestamps[1:])]
            observed = 1.0 / statistics.median(step)
            warning = '' if abs(observed / 200 - 1) <= .2 else 'output_rate_differs_by_over_20_percent'
            timing.append({'method': method, 'sample_id': r['sample_id'],
                           'network_hz': net, 'flow_hz': flow or '',
                           'observed_output_hz': round(observed, 3), 'rows': n,
                           'cadence_warning': warning, 'source_run': r['source_run']})
            if warning:
                print('WARNING:', key, warning, round(observed, 2), 'Hz')
        except (OSError, ValueError, KeyError) as exc:
            issues.append((key, str(exc)))
    write_csv(root / 'metrics' / 'output_timing_qa.csv', timing,
              ('method', 'sample_id', 'network_hz', 'flow_hz', 'observed_output_hz',
               'rows', 'cadence_warning', 'source_run'))
    print('Trials:', len(rows), '| issues:', len(issues), '| timing checked:', len(timing))
    for key, issue in issues[:20]:
        print('ERROR:', key, issue)
    return 1 if issues else 0


if __name__ == '__main__':
    sys.exit(main())
