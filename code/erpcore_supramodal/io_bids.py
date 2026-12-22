"""Read ERP CORE BIDS data and derive trial metadata (blocks, local ISI).

Event handling [DISCOVERY, finalized 2026-12-22 on sub-003]: the ERP CORE
BIDS conversion stores the semantic condition in the numeric `value`
column, with `trial_type` only distinguishing stimulus/response/STATUS.
We therefore read events.tsv directly (annotations lose `value`) and map
per task:
  MMN: value 70 -> deviant, 80 -> standard, 180 -> standard_initial
       (block-start standards; kept for trial ordering, excluded from the
       H3c standard pool by exact-label matching)
  P3:  two-digit value with equal digits (11,22,33,44,55) -> deviant
       (the block's target letter), otherwise -> standard
  N170, N2pc, N400, ERN: all stimulus events -> label "stimulus"
Response and STATUS rows are dropped. Synthetic datasets (smoke test)
carry the semantic label in trial_type already and pass through unchanged.
"""
from pathlib import Path

import mne
import numpy as np
import pandas as pd
from mne_bids import BIDSPath, read_raw_bids

from .config import ERP_CORE_CHANNELS

_ERPCORE_GENERIC = {"stimulus", "response", "STATUS"}


def _label_erpcore(task, value):
    v = str(value).strip()
    if task == "MMN":
        return {"70": "deviant", "80": "standard",
                "180": "standard_initial"}.get(v, "stimulus")
    if task == "P3":
        if len(v) == 2 and v.isdigit():
            return "deviant" if v[0] == v[1] else "standard"
        return "stimulus"
    return "stimulus"


def read_task_raw(bids_root, subject, task, verbose="ERROR"):
    """Return (raw, events_df). events_df: onset_s, trial_type (semantic
    label), value; `sample` is added downstream at the processing sfreq."""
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

    ev_path = Path(str(match.fpath).rsplit("_eeg", 1)[0] + "_events.tsv")
    if ev_path.exists():
        events_df = _events_from_tsv(ev_path, task)
    else:
        events_df = _events_from_annotations(raw)
    return raw, events_df


def _events_from_tsv(path, task):
    df = pd.read_csv(path, sep="\t")
    df["onset_s"] = df["onset"].astype(float)
    tt = df.get("trial_type", pd.Series(["stimulus"] * len(df))).astype(str)
    if tt.isin(_ERPCORE_GENERIC).any() and "value" in df.columns:
        keep = tt == "stimulus"
        out = df[keep].copy()
        out["value"] = out["value"].astype(str)
        out["trial_type"] = [
            _label_erpcore(task, v) for v in out["value"]]
    else:   # semantic labels already (synthetic / other conversions)
        keep = ~tt.str.contains("response|STATUS|boundary|bad",
                                case=False, na=False)
        out = df[keep].copy()
        out["trial_type"] = tt[keep]
        out["value"] = out.get("value", "")
    out = out[["onset_s", "trial_type", "value"]].sort_values("onset_s")
    return out.reset_index(drop=True)


def _events_from_annotations(raw):
    rows = []
    for ann in raw.annotations:
        desc = str(ann["description"]).strip()
        if any(k in desc.lower() for k in ("bad", "edge", "boundary",
                                           "response", "status")):
            continue
        rows.append({"onset_s": float(ann["onset"]),
                     "trial_type": desc, "value": ""})
    return pd.DataFrame(rows).sort_values("onset_s").reset_index(drop=True)


def set_samples(events_df, sfreq):
    df = events_df.copy()
    df["sample"] = np.round(df["onset_s"] * sfreq).astype(int)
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
