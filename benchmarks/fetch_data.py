"""Prepare the public CLMLC, MLSF and oCC benchmark inputs for MATLAB or Octave."""

import argparse
import hashlib
import io
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from scipy.io import loadmat, savemat
from scipy.sparse import csc_matrix, issparse

TOOLBOX = ("https://raw.githubusercontent.com/futuresun912/MLC_toolbox/"
           "b8f081678669539c90b90ac78e957cb7c7306eec/dataset/matfile/")
MULAN = "https://downloads.sourceforge.net/project/mulan/datasets/"
SHARED = "scene yeast genbase medical enron rcv1s1 rcv1s2 bibtex corel16k1 corel16k2"
SUITES = {
    "CLMLC": SHARED.split() + "birds corel5k rcv1s3 rcv1s4 corel16k3 corel16k4 corel16k5 delicious".split(),
    "MLSF": SHARED.split() + ["emotions", "mediamill"],
    "oCC": ("emotions scene yeast birds genbase medical enron languagelog "
            "rcv1s1 bibtex corel5k corel16k1 delicious").split(),
}

# Rows, features, labels, positive assignments, distinct label sets, empty rows.
COUNTS = {
    "bibtex": (7395, 1836, 159, 17762, 2856, 0),
    "birds": (645, 260, 19, 654, 133, 294),
    "corel16k1": (13766, 500, 153, 39353, 4803, 0),
    "corel16k2": (13761, 500, 164, 39665, 4868, 0),
    "corel16k3": (13760, 500, 154, 38922, 4812, 0),
    "corel16k4": (13837, 500, 162, 39325, 4860, 0),
    "corel16k5": (13847, 500, 160, 39570, 5034, 0),
    "corel5k": (5000, 499, 374, 17610, 3175, 0),
    "delicious": (16105, 500, 983, 306317, 15806, 14),
    "emotions": (593, 72, 6, 1108, 27, 0),
    "enron": (1702, 1001, 53, 5750, 753, 0),
    "genbase": (662, 1185, 27, 829, 32, 0),
    "languagelog": (1460, 1004, 75, 1723, 304, 207),
    "mediamill": (43907, 120, 101, 192118, 6555, 1730),
    "medical": (978, 1449, 45, 1218, 94, 0),
    "rcv1s1": (6000, 944, 101, 17278, 1028, 0),
    "rcv1s2": (6000, 944, 101, 15805, 954, 0),
    "rcv1s3": (6000, 944, 101, 15685, 939, 0),
    "rcv1s4": (6000, 944, 101, 13599, 717, 0),
    "scene": (2407, 294, 6, 2585, 15, 0),
    "yeast": (2417, 103, 14, 10241, 198, 0),
}

# Pinned downloads. Check these before decompression or parsing.
SHA256 = {
    "bibtex.mat": "23e5e02f7f4af6b60a961f5ef3fd1c73297fae9b59d42951bb6537a4e85729b8",
    "birds.rar": "0940fadbeb1be8050404f18da8b0f038b62680153c7b3db4f49f372623d032c0",
    "corel16k1.mat": "2412babc3b217db8e00aaaa15942c4afdfb3f4e1a3da447d5cdaa893f6f32eb7",
    "corel16k2.mat": "eb7bfd435b5091eabb5f0f0a13d4ebff777f2995163842f3974ecd99c9d0e882",
    "corel16k3.mat": "7845de19d298919b56c696b0ac134299d58a6cb7f487d4e1f9912de4c227d309",
    "corel16k4.mat": "2b2c06522ab4626ac9a69436d27db737a0fcf296c3d84f54eca7ea215f0be509",
    "corel16k5.mat": "beaa63a3cb578161b4789cea4457b9cf1f693b146616a9987dd9e0fe722b0bd8",
    "corel5k.mat": "04e44f8079103bf8486d7060493ed000769e2411e8f723f97252fcb275736fc3",
    "delicious.mat": "f2853b2b220aea96bce7830d14b47e000c8ac5b6c5261d49ee89ae1ad67f387a",
    "emotions.mat": "54f72a7926be5953ac2bc51c5e77912069f677a6e7f0b37e3afd9d7ffd119ab1",
    "enron.mat": "83d60db8bc260624eef6469cbfad48d89583ff1ee3cb51780d0e4eea3794b36f",
    "genbase.mat": "b5c71adeab8aae3c683f418d776a8a9612a76792fcb8dcb03ae87c4681ec8805",
    "languagelog.mat": "8e59d37c26017e0ac44f07928bbf03a228051e1c3e2e2d2652985269d376563f",
    "mediamill.mat": "8e65ad15aae32484807008e73b34a2004dfb6fde1a746f3864e51422e6520a1e",
    "medical.mat": "dfc9f45d4810e56e62169d7783ec2c9aa81059ae8fc45b8ea7ecbee5332716e2",
    "rcv1s1.mat": "b2ee886a52fc33753a246afd5025e5e1bc91be8bc95533798e9abf87974f8495",
    "rcv1s2.mat": "dcf47e73085ddc9ecd845c7574fe7762559db66dcdd6dd47a2864424ddda28b6",
    "rcv1s3.mat": "09acb20453492a62b34fdd41190551a00caf21851fb4d63aa1f81d58a301640a",
    "rcv1s4.mat": "983864d627187b91177958308aed1c5f27fa89aaa77c1389d1987b8418183053",
    "scene.mat": "ddf6dd4541b3d47c5d85a4e77d92ad2e5fe7b8751f59ec60679cb4bd0a43c282",
    "yeast.mat": "63dbee5a121de2dfc6f69aa47cf9a21f54fa466883da2e7280506aedc8c0a312",
}


def source(name, cache, offline):
    filename = "birds.rar" if name == "birds" else name + ".mat"
    path = cache / filename if cache else None
    if path and (offline or path.exists()):
        raw = path.read_bytes()
    else:
        root = MULAN if name == "birds" else TOOLBOX
        with urlopen(root + filename, timeout=120) as response:
            raw = response.read()
    if hashlib.sha256(raw).hexdigest() != SHA256[filename]:
        raise ValueError(f"SHA-256 mismatch for {filename}. Check the source or cache.")
    if path and not path.exists():
        with path.open("xb") as f:
            f.write(raw)
    return raw


def prepare(name, raw):
    if name == "birds":
        import libarchive  # Optional for the other datasets.

        names = ["birds-train.arff", "birds-test.arff"]
        with libarchive.memory_reader(raw) as archive:
            parts = {e.name: b"".join(e.get_blocks()) for e in archive if e.name in names}
        a = np.vstack([np.loadtxt(io.BytesIO(parts[k]), delimiter=",", comments="@")
                       for k in names])
        x, y = a[:, :260], a[:, 260:].T
    else:
        mat = loadmat(io.BytesIO(raw))
        x, y = mat["data"], mat["target"]
        if name == "languagelog":
            # MEKA's LangLog -C 75 has labels first. Recover the original
            # column order before splitting to avoid using labels as inputs.
            a = np.hstack((x, y.T))
            x, y = a[:, 75:], a[:, :75].T
    rows, cols, labels, pos, sets, empty = COUNTS[name]
    if x.shape != (rows, cols) or y.shape != (labels, rows) or not np.isfinite(x).all():
        raise ValueError(f"Invalid dimensions or features in {name}")
    if not ((y == 0) | (y == 1)).all() or y.sum() != pos or (y.sum(0) == 0).sum() != empty:
        raise ValueError(f"Unexpected labels in {name}")
    if np.unique(np.packbits(y.astype(bool).T, axis=1), axis=0).shape[0] != sets:
        raise ValueError(f"Unexpected label sets in {name}")
    if x.dtype == np.uint8:
        x = csc_matrix(x, dtype=float)
    return x, y.astype(float)


def same_values(a, b):
    if a is None or a.shape != b.shape:
        return False
    if issparse(a) or issparse(b):
        return (csc_matrix(a) != csc_matrix(b)).nnz == 0
    return np.array_equal(a, b)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", nargs="*", help="optional lowercase subset")
    keys = {name.lower(): name for name in SUITES}
    parser.add_argument("--suite", choices=SUITES, type=lambda s: keys.get(s.lower(), s))
    parser.add_argument("--out", type=Path, default=Path("prepared"))
    parser.add_argument("--cache", type=Path, help="optional cache of upstream downloads")
    parser.add_argument("--offline", action="store_true", help="read only cached files")
    args = parser.parse_args()
    if args.offline and not args.cache:
        parser.error("--offline requires --cache")
    suite = SUITES[args.suite] if args.suite else list(COUNTS)
    names = args.datasets or suite
    if set(names) - set(suite):
        parser.error("available datasets are " + ", ".join(suite))
    if args.cache:
        if args.cache.resolve() == args.out.resolve():
            parser.error("use separate cache and output directories")
        if not args.offline:
            args.cache.mkdir(parents=True, exist_ok=True)
    args.out.mkdir(parents=True, exist_ok=True)
    for name in names:
        path = args.out / (name + ".mat")
        x, y = prepare(name, source(name, args.cache, args.offline))
        if path.exists():
            old = loadmat(path)
            if not same_values(old.get("data"), x) or not same_values(old.get("target"), y):
                raise FileExistsError(f"Different data already exists at {path}")
        else:
            with path.open("xb") as f:
                savemat(f, {"data": x, "target": y}, do_compression=True)
        print(f"{path} verified ({x.shape[0]} rows, {x.shape[1]} features, {y.shape[0]} labels)")


if __name__ == "__main__":
    main()
