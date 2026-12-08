"""Build the agent-facing CIFAR-100 VTAB-1k-style data from the official CIFAR-100 files.

Standard library only (runs on the login node from scripts/download.sh).

Inputs : the official `cifar-100-python/{train,test,meta}` pickles (extracted from
         https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz).
Outputs: data/downloads/cifar100_vtab1k/
           train800.u8 + train800_labels.json   (8 labelled images per class)
           val200.u8   + val200_labels.json     (2 labelled images per class)
           train200.u8 + train200_labels.json   (2 per class, subset of train800)
           dev.u8      + dev_labels.json        (50 labelled images per class, never trained on)
           test.u8                              (the 10,000 CIFAR-100 test images, NO labels)
           meta.json                            (class names, counts, sha256 of every file)
Each *.u8 file is raw uint8, N x 3 x 32 x 32 (CIFAR's native channel-first layout).

Only the images listed in data/splits/cifar100_vtab1k.json are kept from the train
file; the test labels are never written here (they live only in the hidden test).
"""
import argparse
import hashlib
import json
import os
import pickle
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.cifar100_stdlib import read_cifar100_pickle  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
SPLITS = os.path.join(HERE, "splits", "cifar100_vtab1k.json")
IMAGE_BYTES = 3 * 32 * 32


def _sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_split(out_dir: str, name: str, images: bytes, labels, indices) -> None:
    buf = bytearray()
    for i in indices:
        buf += images[i * IMAGE_BYTES:(i + 1) * IMAGE_BYTES]
    with open(os.path.join(out_dir, f"{name}.u8"), "wb") as handle:
        handle.write(bytes(buf))
    if labels is not None:
        with open(os.path.join(out_dir, f"{name}_labels.json"), "w") as handle:
            json.dump([int(labels[i]) for i in indices], handle)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cifar-dir", required=True, help="directory holding the official train/test/meta pickles")
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    with open(SPLITS) as handle:
        splits = json.load(handle)
    os.makedirs(args.out_dir, exist_ok=True)

    train = read_cifar100_pickle(os.path.join(args.cifar_dir, "train"))
    for name in ("train800", "val200", "train200", "dev"):
        _write_split(args.out_dir, name, train["images"], train["fine_labels"], splits[name])

    test = read_cifar100_pickle(os.path.join(args.cifar_dir, "test"))
    _write_split(args.out_dir, "test", test["images"], None, range(test["num"]))

    with open(os.path.join(args.cifar_dir, "meta"), "rb") as handle:
        meta = pickle.load(handle, encoding="latin1")
    info = {
        "layout": "raw uint8, N x 3 x 32 x 32 (channel-first, CIFAR native)",
        "fine_label_names": list(meta["fine_label_names"]),
        "counts": {
            "train800": len(splits["train800"]),
            "val200": len(splits["val200"]),
            "train200": len(splits["train200"]),
            "dev": len(splits["dev"]),
            "test": test["num"],
        },
        "sha256": {},
    }
    for fname in sorted(os.listdir(args.out_dir)):
        if fname != "meta.json":
            info["sha256"][fname] = _sha256(os.path.join(args.out_dir, fname))
    with open(os.path.join(args.out_dir, "meta.json"), "w") as handle:
        json.dump(info, handle, indent=1)
    print(json.dumps(info["counts"]))


if __name__ == "__main__":
    main()
