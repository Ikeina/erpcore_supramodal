"""Read ERP CORE BIDS data and derive trial metadata (blocks, local ISI)."""
from pathlib import Path

import mne
import numpy as np
import pandas as pd
from mne_bids import BIDSPath, read_raw_bids

from .config import ERP_CORE_CHANNELS


def read_task_raw(bids_root, subject, task, verbose="ERROR"):
    """Return (raw, events_df). events_df: onset_s, sample, trial_type."""
    bp = BIDSPath(root=bids_root, subject=subject, task=task,
                  datatype="eeg", suffix="eeg")
    match = None
    for ext in (".set", ".vhdr", ".edf", ".bdf", ".fif"):
        m = bp.copy().update(extension=ext).match()
        if m:
            match = m[0]
            break
    if match is None:
        raise FileNotFoundError(f"no BIDS file for sub-{subject} task-{task}")
    raw = read_raw_bids(match, verbose=verbose)
    raw.load_data()
    events_df = _events_from_annotations(raw)
    return raw, events_df


def _events_from_annotations(raw):
    rows = []
    for ann in raw.annotations:
        desc = str(ann["description"]).strip()
        if desc.lower().startswith(("bad", "edge", "boundary")):
            continue
        rows.append({"onset_s": float(ann["onset"]),
                     "sample": int(round(ann["onset"] * raw.info["sfreq"])),
                     "trial_type": desc})
    df = pd.DataFrame(rows).sort_values("onset_s").reset_index(drop=True)
    return df


def keep_stimulus_events(events_df, task):
    """Keep stimulus-onset events; drop response events.

    ERP CORE annotations encode responses with descriptions containing
    'response' (or numeric codes >= 200 in some conversions). The exact
    per-task event map is finalized on the discovery set and recorded here.
    """
    df = events_df.copy()
    mask = ~df["trial_type"].str.contains("response", case=False, na=False)
    df = df[mask].reset_index(drop=True)
    return df


def add_trial_context(events_df, block_gap_s=5.0):
    """Add block id, within-block trial number, local ISI, post-break flag."""
    df = events_df.copy()
    onset = df["onset_s"].to_numpy()
    gaps = np.diff(onset, prepend=onset[0] if len(onset) else 0.0)
    block = np.cumsum(gaps > block_gap_s)
    df["block"] = block
    df["trial_in_task"] = np.arange(1, len(df) + 1)
    df["trial_in_block"] = df.groupby("block").cumcount() + 1
    df["local_isi_s"] = gaps
    df.loc[df["trial_in_block"] == 1, "local_isi_s"] = np.nan
    df["post_break"] = df["trial_in_block"] <= 3
    last10 = df.groupby("block")["trial_in_block"].transform(
        lambda s: s > (s.max() - 10))
    df["pre_break_last10"] = last10 & ~df["post_break"]
    return df


def pick_erpcore_channels(raw):
    """Subset to the 30 shared scalp channels, case-insensitively."""
    lookup = {ch.upper(): ch for ch in raw.ch_names}
    picks = [lookup[ch.upper()] for ch in ERP_CORE_CHANNELS
             if ch.upper() in lookup]
    missing = [ch for ch in ERP_CORE_CHANNELS if ch.upper() not in lookup]
    raw = raw.copy().pick(picks)
    return raw, missing
