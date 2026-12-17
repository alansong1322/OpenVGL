"""Average the paper metrics with equal weight for each dataset."""

import argparse
import json
from pathlib import Path
from statistics import fmean

STATIC = ("scannetpp", "co3dv2", "sevenscenes", "nrgbd", "dtu", "eth3d")
DYNAMIC = ("bonn", "tum", "dycheck")
GEOMETRY = ("scannetpp", "sevenscenes", "nrgbd", "bonn", "tum")
DEPTH = (*GEOMETRY, "eth3d", "dycheck")


def summarize(results):
    def average(datasets, metrics):
        return {
            metric: fmean(results[name][metric] for name in datasets)
            for metric in metrics
        }

    return {
        "static_camera": average(STATIC, ("AUC@3", "AUC@30")),
        "dynamic_camera": average(DYNAMIC, ("AUC@3", "AUC@30")),
        "depth": average(DEPTH, ("AbsRel", "delta125 (%)")),
        "geometry": average(GEOMETRY, ("MSE", "F@5% (%)")),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "directory", type=Path, help="Directory of <dataset>.json results"
    )
    args = parser.parse_args()
    results = {}
    for name in (*STATIC, *DYNAMIC):
        report = json.loads((args.directory / f"{name}.json").read_text())
        results[name] = report["metrics"]
    print(json.dumps(summarize(results), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
