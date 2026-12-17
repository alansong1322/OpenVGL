import torch


def slice_mapping(mapping, index, size):
    return {
        k: (
            v[index : index + 1]
            if isinstance(v, torch.Tensor) and v.ndim and (v.shape[0] == size)
            else (
                v[index : index + 1]
                if isinstance(v, (list, tuple)) and len(v) == size
                else v
            )
        )
        for (k, v) in mapping.items()
    }
