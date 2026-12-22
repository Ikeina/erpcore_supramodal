"""Discovery/confirmation split (prereg item 16).

Frozen seed: 20260901. Pinned procedure (first commit of this repository,
before any data contact): numpy.random.default_rng(seed).permutation over
the 40 subject identifiers sorted in ascending ID order; the first 20
permuted entries form the discovery set; the remainder the confirmation set.
"""
import json
from pathlib import Path

import numpy as np

SEED = 20260901
SUBJECTS = [f"{i:03d}" for i in range(1, 41)]


def make_split():
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(len(SUBJECTS))
    discovery = sorted(SUBJECTS[i] for i in perm[:20])
    confirmation = sorted(SUBJECTS[i] for i in perm[20:])
    return {"seed": SEED,
            "procedure": "default_rng(seed).permutation(sorted ids); first 20 = discovery",
            "discovery": discovery, "confirmation": confirmation}


def write_split(out_path):
    split = make_split()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(split, f, indent=2)
    return split


def load_split(path):
    with open(path) as f:
        return json.load(f)


if __name__ == "__main__":
    import sys
    out = sys.argv[1] if len(sys.argv) > 1 else "config/split.json"
    s = write_split(out)
    print(f"wrote {out}")
    print("discovery   :", " ".join(s["discovery"]))
    print("confirmation:", " ".join(s["confirmation"]))
