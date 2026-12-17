import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path


def digest(value):
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def main():
    parser = argparse.ArgumentParser(
        description="Build training metadata from the dataset annotations."
    )
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--dataset", action="append")
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument(
        "--sample",
        action="store_true",
        help="Load two views from each selected dataset",
    )
    args = parser.parse_args()
    root = args.data_root.resolve()
    os.environ.update(OPENCV_IO_ENABLE_OPENEXR="1", OPENVGL_FAIL_FAST_DATA="1")
    from hydra.utils import instantiate
    from datasets.snapshot import PACKAGE, decode, load_child
    from datasets.metadata import encode
    import numpy as np
    import pandas as pd

    catalog = json.loads((PACKAGE / "manifests/catalog.json").read_text())
    configs = json.loads((PACKAGE / "configs/native_annotations.json").read_text())
    names = args.dataset or list(catalog)
    if set(names) - set(catalog):
        parser.error("Unknown dataset name")
    output = args.cache_dir or root / ".openvgl_metadata"
    output.mkdir(parents=True, exist_ok=True)
    os.environ["OPENVGL_METADATA_DIR"] = str(output.resolve())
    report = {}
    for name in names:
        template = json.loads(
            gzip.decompress(
                (
                    PACKAGE / "manifests/loader_templates" / f"{name}.json.gz"
                ).read_bytes()
            )
        )
        base = template["state"]
        base = base.get("dataset", {}).get("state", base)
        if name in configs:
            fresh = instantiate(
                decode(configs[name], root),
                resolution=decode(base["_resolutions"], root).tolist(),
            )
            values = {}
            for field, spec in base.items():
                if (
                    not isinstance(spec, dict)
                    or spec.get("__type__") != "native_annotation"
                ):
                    continue
                value = getattr(fresh, field)
                if isinstance(value, dict):
                    value = pd.Series(value)
                if "order" in spec:

                    def identity(record):
                        return (
                            record["sequence_name"] + "/" + record["camera_name"]
                            if name == "DynamicReplica"
                            else "/".join(
                                (
                                    record[k]
                                    for k in (
                                        "city",
                                        "view_type",
                                        "split",
                                        "trajectory",
                                    )
                                )
                            )
                        )

                    records = {identity(r): r for r in value}
                    value = np.empty(len(spec["order"]), dtype=object)
                    for i, key in enumerate(spec["order"]):
                        value[i] = records[key]
                encoded = encode(value)
                encoded = json.loads(
                    json.dumps(encoded).replace(str(root), "${data_root}")
                )
                if digest(encoded) != spec["sha256"]:
                    raise ValueError(
                        f"{name}/{field}: official annotations differ from the recorded training inventory"
                    )
                values[field] = encoded
            target = output / f"{name}.json.gz"
            target.write_bytes(
                gzip.compress(
                    json.dumps(values, separators=(",", ":")).encode(), mtime=0
                )
            )
        child = load_child(name, root)
        if len(child) != catalog[name]["count"]:
            raise ValueError(f"{name}: sequence count mismatch")
        if args.sample:
            from datasets.base.easy_dataset import DatasetMixture
            from datasets.scale_reference import TrainingDataset

            mixture = DatasetMixture([child], [name], epoch_size=len(child))
            _ = TrainingDataset(mixture)[0, 0, 0, 2, 1234, 0]
        report[name] = {"records": len(child), "sample_loaded": args.sample}
        print(f"{name}: {len(child)} exact records", flush=True)
    (output / "verification.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
