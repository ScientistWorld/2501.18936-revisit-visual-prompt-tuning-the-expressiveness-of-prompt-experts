"""Read the official CIFAR-100 python pickles with the standard library only.

`scripts/download.sh` runs on a login node that may not have numpy, so the
image arrays (pickled numpy arrays) are decoded with a minimal unpickler that
captures the raw uint8 buffer instead of building an ndarray.
"""
import pickle
from typing import Dict, List


class _Array:
    def __init__(self, *args):
        self.raw = None
        self.shape = None

    def __setstate__(self, state):
        # numpy ndarray state: (version, shape, dtype, is_fortran, rawdata)
        self.shape = tuple(state[1])
        raw = state[4]
        if isinstance(raw, str):
            raw = raw.encode("latin1")
        self.raw = bytes(raw)


class _DType:
    def __init__(self, *args):
        pass

    def __setstate__(self, state):
        pass


def _reconstruct(cls, shape, dtype):
    return _Array()


class _Unpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if name == "_reconstruct":
            return _reconstruct
        if name == "ndarray":
            return _Array
        if name == "dtype":
            return _DType
        raise pickle.UnpicklingError(f"unexpected global {module}.{name}")


def read_cifar100_pickle(path: str) -> Dict:
    """Return {"images": bytes (N*3072, CHW per image), "num": N, "fine_labels": [int]}."""
    with open(path, "rb") as handle:
        payload = _Unpickler(handle, encoding="latin1").load()
    data = payload["data"]
    if data.shape is None or len(data.shape) != 2 or data.shape[1] != 3072:
        raise ValueError(f"unexpected CIFAR-100 data shape {data.shape} in {path}")
    labels: List[int] = [int(v) for v in payload["fine_labels"]]
    if len(labels) != data.shape[0] or len(data.raw) != data.shape[0] * 3072:
        raise ValueError(f"inconsistent CIFAR-100 pickle {path}")
    return {"images": data.raw, "num": data.shape[0], "fine_labels": labels}
