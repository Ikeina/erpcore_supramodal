"""Circular-shift surrogate null (prereg item 15, construction A2).

Each trial's event latency is displaced by an independent uniform random
offset within its recording block; the full pipeline (deconvolution, GED,
percentage and cosine computation) is re-run unchanged. Within-channel
independent phase randomization is deliberately NOT implemented.
"""
import numpy as np


def shift_events(events_df, sfreq, rng):
    """Return a copy of events_df with circularly shifted samples, per block."""
    df = events_df.copy()
    new_samples = df["sample"].to_numpy().astype(int).copy()
    for b, idx in df.groupby("block").groups.items():
        idx = np.asarray(list(idx))
        s = df.loc[idx, "sample"].to_numpy().astype(int)
        lo, hi = s.min(), s.max()
        span = max(hi - lo, 1)
        shifts = rng.integers(0, span, size=len(s))
        new_samples[idx - df.index[0] if False else idx] = lo + (s - lo + shifts) % span
    df["sample"] = new_samples
    df["onset_s"] = df["sample"] / sfreq
    return df.sort_values("sample").reset_index(drop=True)


def surrogate_seed(base_seed, subject, cell_index, rep):
    """Deterministic per-(subject, cell, rep) seed."""
    return (base_seed * 1_000_003 + int(subject) * 10_007
            + cell_index * 101 + rep) % (2 ** 32 - 1)
