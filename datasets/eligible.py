import copy
from datasets.base.easy_dataset import FilteredDataset


def eligible_base(child):
    if isinstance(child, FilteredDataset):
        base = copy.copy(child.dataset)
        if hasattr(base, "dataset"):
            raise ValueError("Unexpected nested holdout wrapper")
        base.records = [base.records[int(i)] for i in child._indices]
        return base
    if hasattr(child, "dataset"):
        raise ValueError("Unexpected holdout wrapper")
    return copy.copy(child)
