#!/usr/bin/env python3
"""Read-only inventory of previous energy sessions (NOT provenance certification)."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

from energy_common import read_csv


def audit(root):
    """Report existing successful trials and actual measured configurations."""
    root = Path(root).expanduser()
    if not root.is_dir():
        raise FileNotFoundError("Historical results root not found: " + str(root))
    summary = []
    for path in sorted(root.glob("*/energy_measurements.csv")):
        rows = read_csv(path)
        ok = [r for r in rows if r.get("status") == "OK" and r.get("exit_code") in ("0", "0.0")]
        methods = Counter((r.get("dataset", ""), r.get("model", ""),
                           r.get("net_period_s", ""), r.get("flow_period_s", ""))
                          for r in ok)
        unique_ids = {r.get("sample_id") for r in ok}
        uuids = {r.get("gpu_uuid") for r in ok}
        has_exact_spans = (path.parent / "samples_durations.csv").is_file()
        summary.append({"session": str(path.parent), "total_meter_rows": len(rows),
                        "successful_rows": len(ok), "unique_samples": len(unique_ids),
                        "gpu_uuid_count": len(uuids), "has_duration_manifest": has_exact_spans,
                        "actual_operating_points": [
                            {"dataset": key[0], "model": key[1],
                             "net_period_s": key[2], "flow_period_s": key[3],
                             "successful_rows": count}
                            for key, count in sorted(methods.items())]})
    print(json.dumps({"root": str(root), "n_sessions": len(summary),
                      "sessions": summary}, indent=2))
    print("\nNOTE: this is an inventory, not a compatibility or scientific validity check.")
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True,
                   help="E.g. ~/data/MoveEnet_OFK_results/Energy")
    audit(p.parse_args().root)


if __name__ == "__main__":
    main()
