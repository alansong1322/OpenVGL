import functools
import gzip
import importlib
import json
import os
from pathlib import Path
import numpy as np
import pandas as pd
import torch

PACKAGE = Path(__file__).resolve().parents[1]


def symbol(name):
    if not name.startswith(("datasets.", "torchvision.", "torch.")):
        raise ValueError("Unsupported loader symbol: " + name)
    module, attribute = name.rsplit(".", 1)
    return getattr(importlib.import_module(module), attribute)


@functools.lru_cache(maxsize=1)
def path_overrides(filename):
    return json.loads(Path(filename).read_text())


def decode(value, data_root):
    if isinstance(value, str):
        value = value.replace("${data_root}", str(data_root)).replace(
            "${code_root}", str(PACKAGE)
        )
        path_map = os.environ.get("OPENVGL_PATH_MAP")
        if path_map:
            for source, target in path_overrides(path_map).items():
                if value == source or value.startswith(source + "/"):
                    return target + value[len(source) :]
        return value
    if isinstance(value, list):
        return [decode(x, data_root) for x in value]
    if not isinstance(value, dict):
        return value
    kind = value.get("__type__")
    if kind is None:
        return {decode(k, data_root): decode(v, data_root) for (k, v) in value.items()}
    if kind == "path":
        return Path(decode(value["value"], data_root))
    if kind == "symbol":
        return symbol(value["value"])
    if kind == "partial":
        return functools.partial(
            decode(value["func"], data_root),
            *decode(value["args"], data_root),
            **decode(value["keywords"], data_root),
        )
    if kind == "object":
        result = symbol(value["class"]).__new__(symbol(value["class"]))
        result.__dict__.update(decode(value["state"], data_root))
        return result
    if kind == "array":
        content = decode(value["value"], data_root)
        if value["dtype"] == "object":
            result = np.empty(value["shape"], dtype=object)
            for index in np.ndindex(result.shape):
                item = content
                for i in index:
                    item = item[i]
                result[index] = item
            return result
        return np.asarray(content, dtype=value["dtype"]).reshape(value["shape"])
    if kind == "series":
        return pd.Series(
            decode(value["value"], data_root), index=decode(value["index"], data_root)
        )
    if kind == "rng":
        result = np.random.default_rng()
        result.bit_generator.state = decode(value["state"], data_root)
        return result
    if kind == "mapping":
        return {decode(k, data_root): decode(v, data_root) for (k, v) in value["value"]}
    if kind in ("tuple", "set", "frozenset"):
        return {"tuple": tuple, "set": set, "frozenset": frozenset}[kind](
            decode(value["value"], data_root)
        )
    if kind == "tensor":
        return torch.tensor(value["value"], dtype=symbol(value["dtype"]))
    if kind == "native_annotation":
        path = (
            Path(
                os.environ.get(
                    "OPENVGL_METADATA_DIR", str(Path(data_root) / ".openvgl_metadata")
                )
            )
            / f"{value['dataset']}.json.gz"
        )
        if not path.is_file():
            raise FileNotFoundError(f"Run prepare_data.py first; missing {path}")
        fields = json.loads(gzip.decompress(path.read_bytes()))
        return decode(fields[value["field"]], data_root)
    raise ValueError("Unsupported loader metadata type: " + str(kind))


def load_child(name, data_root):
    path = PACKAGE / "manifests/loader_templates" / f"{name}.json.gz"
    return decode(
        json.loads(gzip.decompress(path.read_bytes())), Path(data_root).resolve()
    )


def load_mixture(data_root):
    from datasets.base.easy_dataset import DatasetMixture

    recipe = json.loads((PACKAGE / "manifests/mixture.json").read_text())
    children = [load_child(name, data_root) for name in recipe["names"]]
    shared_transform = None
    for child in children:
        base = child.dataset if hasattr(child, "dataset") else child
        transform = base.transform
        if shared_transform is None:
            shared_transform = transform.func
        base.transform = functools.partial(
            shared_transform, *transform.args, **transform.keywords
        )
    return DatasetMixture(
        datasets=children,
        names=recipe["names"],
        epoch_size=recipe["epoch_size"],
        sampling_multipliers=recipe["sampling_multipliers"],
    )
