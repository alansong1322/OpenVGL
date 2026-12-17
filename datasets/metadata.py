import functools
from pathlib import Path
import numpy as np
import pandas as pd
import torch


def encode(value):
    if isinstance(value, torch.dtype):
        return {"__type__": "symbol", "value": str(value)}
    if isinstance(value, torch.Tensor):
        return {
            "__type__": "tensor",
            "dtype": str(value.dtype),
            "value": value.tolist(),
        }
    if isinstance(value, functools.partial):
        return {
            "__type__": "partial",
            "func": encode(value.func),
            "args": encode(value.args),
            "keywords": encode(value.keywords),
        }
    if isinstance(value, type) or (
        getattr(value, "__module__", "").startswith(("datasets", "torchvision"))
        and hasattr(value, "__name__")
    ):
        return {"__type__": "symbol", "value": value.__module__ + "." + value.__name__}
    if isinstance(value, Path):
        return {"__type__": "path", "value": str(value)}
    if isinstance(value, np.ndarray):
        return {
            "__type__": "array",
            "dtype": str(value.dtype),
            "shape": list(value.shape),
            "value": encode(value.tolist()),
        }
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, pd.Series):
        return {
            "__type__": "series",
            "index": encode(value.index.tolist()),
            "value": encode(value.to_numpy()),
        }
    if isinstance(value, np.random.Generator):
        return {"__type__": "rng", "state": encode(value.bit_generator.state)}
    if isinstance(value, tuple):
        return {"__type__": "tuple", "value": [encode(x) for x in value]}
    if isinstance(value, (set, frozenset)):
        return {
            "__type__": type(value).__name__,
            "value": [encode(x) for x in sorted(value)],
        }
    if isinstance(value, list):
        return [encode(x) for x in value]
    if isinstance(value, dict):
        if all((isinstance(k, str) for k in value)):
            return {k: encode(v) for (k, v) in value.items()}
        return {
            "__type__": "mapping",
            "value": [[encode(k), encode(v)] for (k, v) in value.items()],
        }
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if type(value).__module__.startswith(("datasets", "torchvision")):
        return {
            "__type__": "object",
            "class": type(value).__module__ + "." + type(value).__name__,
            "state": encode(value.__dict__),
        }
    raise TypeError((type(value), str(value)[:120]))
