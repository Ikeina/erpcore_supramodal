"""Split-half reliability, LOSO group filter, versioned filter export
(prereg items 15 and 23). The exported artifact is what the companion
projects (LEP transfer; PD stopping-task reanalysis) consume, frozen."""
import hashlib
import json
from datetime import date
from pathlib import Path

import numpy as np


def spearman_brown(r):
    return 2 * r / (1 + r) if np.isfinite(r) and r > -1 else np.nan


def split_half_percentages(perc_odd, perc_even):
    """Correlate odd/even-trial percentage estimates across subjects,
    Spearman-Brown corrected."""
    a, b = np.asarray(perc_odd, float), np.asarray(perc_even, float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3:
        return np.nan
    r = np.corrcoef(a[ok], b[ok])[0, 1]
    return spearman_brown(r)


def group_filter(subject_filters, ref_filter=None):
    """Sign-align subject filters (to the first, or to ref) and average;
    unit norm."""
    W = np.asarray(subject_filters, float)
    ref = W[0] if ref_filter is None else ref_filter
    aligned = np.array([w if w @ ref >= 0 else -w for w in W])
    g = aligned.mean(axis=0)
    return g / np.linalg.norm(g)


def loso_filters(subject_filters):
    """Leave-one-subject-out group filters: list of (left_out_index, filter)."""
    W = np.asarray(subject_filters, float)
    out = []
    for i in range(len(W)):
        rest = np.delete(W, i, axis=0)
        out.append((i, group_filter(rest, ref_filter=W[0])))
    return out


def export_filter(path, weights, pattern, ch_names, reference,
                  prereg_doi="", dataset="ERP CORE (10.18115/D5JW4R)",
                  version="1.0.0", notes=""):
    """Versioned artifact + sidecar JSON + SHA256 (prereg item 23).

    Conventions travel with the filter: unit-norm weights, pattern positive
    at Cz, defined in the named reference on the 30 named channels. A
    consumer must subset its montage to these channels FIRST and compute
    the same reference in that 30-channel space.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, weights=weights, pattern=pattern,
             ch_names=np.array(ch_names), reference=reference)
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    meta = {"version": version, "date": str(date.today()),
            "dataset": dataset, "prereg": prereg_doi,
            "reference": reference, "n_channels": len(ch_names),
            "sign_convention": "pattern positive at Cz, unit-norm weights",
            "sha256": sha, "notes": notes}
    with open(path.with_suffix(".json"), "w") as f:
        json.dump(meta, f, indent=2)
    return sha
