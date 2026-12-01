#!/usr/bin/env python3
"""Score Experiment B using the exact GT/MPJPE/PCK implementation of ExpA."""
import argparse
import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / 'analysis'))
from paper_figures import raw_metrics


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir', required=True, type=Path)
    p.add_argument('--allow-incomplete', action='store_true')
    opt = p.parse_args()
    root = opt.run_dir
    snapshot = json.loads((root / 'config.yaml').read_text())
    config, selection = snapshot['config'], snapshot['selection']
    with (root / 'manifest.csv').open(newline='', encoding='utf-8') as stream:
        records = list(csv.DictReader(stream))
    if not records:
        raise ValueError('Empty manifest')
    pending = [r for r in records if r['status'] != 'complete']
    if pending and not opt.allow_incomplete:
        raise RuntimeError('{} incomplete trials'.format(len(pending)))
    cache, scored, rejected = {}, [], []
    for row in records:
        if row['status'] != 'complete':
            continue
        try:
            result = raw_metrics.evaluate_one(
                row['prediction_csv'], row['gt_path'], row['dataset'], cache,
                gt_offset_s=config['gt_offset_s'], max_gt_gap_s=config['max_gt_gap_s'])
            scored.append({**result, 'dataset': row['dataset'],
                           'method': row['method'], 'sample_id': row['sample_id'],
                           'network_hz': float(row['network_hz']),
                           'flow_hz': float(row['flow_hz']) if row['flow_hz'] else float('nan'),
                           'source_run': row['source_run']})
        except (OSError, ValueError, KeyError) as exc:
            rejected.append({**row, 'reason': str(exc)})
    import pandas as pd
    per_sequence = pd.DataFrame(scored)
    if per_sequence.empty:
        raise RuntimeError('No valid predictions')
    output = root / 'metrics'
    output.mkdir(exist_ok=True)
    per_sequence.to_csv(output / 'per_sequence.csv', index=False)
    pd.DataFrame(rejected).to_csv(output / 'rejected.csv', index=False)
    summary = raw_metrics.summarize(per_sequence, 'ExpB_2DGT_ExpA_protocol_v1', root.name)
    summary.to_csv(output / 'summary.csv', index=False)
    expected_methods = {'moveenetofk', 'movenet'}
    complete_grid = (set(selection['methods']) == expected_methods and
                     set(selection['network_hz']) == {2, 5, 10, 20} and
                     set(selection['flow_hz']) == {50, 100, 200} and selection['limit'] == 0)
    protocol = {'dataset': config['dataset'], 'network_hz': selection['network_hz'],
                'flow_hz': selection['flow_hz'], 'output_hz_requested': 200,
                'metrics': 'GT-valid pooled MPJPE (px) and torso-normalized PCK@0.2',
                'gt_offset_s': config['gt_offset_s'], 'gt_protocol_status': config['gt_protocol_status'],
                'complete_dataset_evaluation': complete_grid and not pending and not rejected,
                'n_rejected': len(rejected)}
    (output / 'protocol.json').write_text(json.dumps(protocol, indent=2) + '\n')
    print(summary[['dataset', 'method', 'network_hz', 'flow_hz', 'n_sequences',
                   'mpjpe_px', 'pck_percent']].to_string(index=False))
    print('Results:', output)
    return 2 if rejected else 0


if __name__ == '__main__':
    sys.exit(main())
