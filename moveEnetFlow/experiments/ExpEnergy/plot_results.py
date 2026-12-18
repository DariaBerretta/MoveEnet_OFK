#!/usr/bin/env python3
"""Paper-style energy/RTF figures; optional energy-accuracy scatter figures."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from energy_common import read_csv, require


def plot(root):
    import matplotlib.pyplot as plt

    root = Path(root)
    qa = json.loads((root / "metrics/qa.json").read_text())
    require(qa["complete_dataset_evaluation"], "Refusing final figures for incomplete session")
    styles = json.loads((Path(__file__).resolve().parents[2] /
                         "analysis/paper_figures/style.json").read_text())
    summary = read_csv(root / "metrics/summary.csv")
    required = set(json.loads((root / "config.json").read_text())["methods"])
    require({x["method"] for x in summary} == required, "Missing methods in summary")
    output = root / "figures"
    output.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family": styles["fonts"]["family"],
                         "font.size": styles["fonts"]["label"],
                         "pdf.fonttype": 42, "svg.fonttype": "none"})
    models = list(required)
    order = [m for m in styles["method_order"] if m in models]
    specs = [styles["methods"][m] for m in order]
    rows = {r["method"]: r for r in summary}
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.1))
    for ax, (field, ylabel) in zip(axes, [
        ("energy_j_per_input_second", "Energy (J / input s)"),
        ("real_time_factor", "Real-time factor (RTF)")]):
        xs = list(range(len(order)))
        interval = "normalized_energy" if field == "energy_j_per_input_second" else "rtf"
        values = [float(rows[m][field]) for m in order]
        errors = [[max(0.0, value - float(rows[m][interval + "_ci95_low"]))
                   for m, value in zip(order, values)],
                  [max(0.0, float(rows[m][interval + "_ci95_high"]) - value)
                   for m, value in zip(order, values)]]
        ax.bar(xs, values, yerr=errors, capsize=2.5,
               color=[s["color"] for s in specs], width=.65)
        ax.set_xticks(xs, [s["label"] for s in specs], rotation=25, ha="right")
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=.35)
        ax.set_axisbelow(True)
    fig.suptitle(styles["datasets"][qa["dataset"]]["label"] + " — energy and RTF")
    fig.tight_layout()
    for fmt in styles["export"]["formats"]:
        fig.savefig(output / ("ExpEnergy_{}_energy_rtf.".format(qa["dataset"]) + fmt),
                    dpi=styles["export"]["dpi"])
    plt.close(fig)

    joined = root / "metrics/energy_accuracy_summary.csv"
    if joined.is_file():
        data = read_csv(joined)
        require({r["method"] for r in data} == required, "Incomplete accuracy comparison")
        fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.1))
        for ax, (metric, ylabel) in zip(axs, [("pck_percent", "PCK@0.2 (%)"),
                                               ("mpjpe_px", "MPJPE (px)")]):
            for row in data:
                spec = styles["methods"][row["method"]]
                x = float(row["energy_j_per_input_second"])
                y = float(row[metric])
                ci = "pck" if metric == "pck_percent" else "mpjpe"
                ax.errorbar(x, y,
                            xerr=[[max(0, x - float(row["normalized_energy_ci95_low"]))],
                                  [max(0, float(row["normalized_energy_ci95_high"]) - x)]],
                            yerr=[[max(0, y - float(row[ci + "_ci95_low"]))],
                                  [max(0, float(row[ci + "_ci95_high"]) - y)]],
                            label=spec["label"], fmt=spec["marker"],
                            color=spec["color"], markersize=6, capsize=2)
            ax.set_xlabel("Energy (J / input s)")
            ax.set_ylabel(ylabel)
            ax.grid(alpha=.3)
        h, labels = axs[0].get_legend_handles_labels()
        fig.legend(h, labels, loc="lower center", ncol=min(len(labels), 4), frameon=False)
        fig.suptitle(styles["datasets"][qa["dataset"]]["label"] + " — energy–accuracy")
        fig.tight_layout(rect=(0, .10, 1, .91))
        for fmt in styles["export"]["formats"]:
            fig.savefig(output / ("ExpEnergy_{}_energy_accuracy.".format(qa["dataset"]) + fmt),
                        dpi=styles["export"]["dpi"])
        plt.close(fig)
    print("Figures:", output)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", required=True, type=Path)
    args = p.parse_args()
    plot(args.run_dir)


if __name__ == "__main__":
    main()
