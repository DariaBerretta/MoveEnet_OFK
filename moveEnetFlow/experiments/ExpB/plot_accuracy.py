#!/usr/bin/env python3
"""Plot ExpB MPJPE/PCK against flow rate with ExpA's shared method style."""
import argparse
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir', required=True, type=Path)
    args = p.parse_args()
    root = args.run_dir
    meta = json.loads((root / 'metrics' / 'protocol.json').read_text())
    if not meta['complete_dataset_evaluation']:
        raise ValueError('Final figures require a complete ExpB dataset run')
    style_path = Path(__file__).resolve().parents[2] / 'analysis' / 'paper_figures' / 'style.json'
    style = json.loads(style_path.read_text())
    import matplotlib.pyplot as plt
    import pandas as pd
    summary = pd.read_csv(root / 'metrics' / 'summary.csv')
    out = root / 'figures'
    out.mkdir(exist_ok=True)
    plt.rcParams.update({'font.family': style['fonts']['family'],
                         'font.size': style['fonts']['label'],
                         'svg.fonttype': 'none', 'pdf.fonttype': 42})
    for metric, label in [('mpjpe_px', 'MPJPE (px)'), ('pck_percent', 'PCK@0.2 (%)')]:
        fig, ax = plt.subplots(figsize=(6, 4))
        for net in (2, 5, 10, 20):
            lines = style['lines']['flow_styles']
            line = lines[(2, 5, 10, 20).index(net)]
            for method in ('moveenetofk', 'movenet'):
                sub = summary[(summary.method == method) & (summary.network_hz == net)]
                spec = style['methods'][method]
                if method == 'moveenetofk':
                    sub = sub.sort_values('flow_hz')
                    ax.plot(sub.flow_hz, sub[metric], color=spec['color'],
                            marker=spec['marker'], linestyle=line,
                            linewidth=style['lines']['width'],
                            label='{} / net {} Hz'.format(spec['label'], net))
                else:
                    ax.axhline(sub[metric].iloc[0], color=spec['color'],
                               linestyle=line, linewidth=style['lines']['width'],
                               label='{} / net {} Hz'.format(spec['label'], net))
        ax.set_xticks([50, 100, 200])
        ax.set_xlabel('Optical-flow rate (Hz)')
        ax.set_ylabel(label)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7, ncol=2)
        fig.tight_layout()
        for extension in ('png', 'svg', 'pdf'):
            fig.savefig(out / ('ExpB_{}_{}.{}'.format(meta['dataset'], metric, extension)), dpi=300)
        plt.close(fig)
    print('Figures:', out)


if __name__ == '__main__':
    main()
