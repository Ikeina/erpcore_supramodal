"""Preprocessing per robustness cell (prereg item 14).

Order: subset to the 30 shared channels -> band-pass 0.1-30 Hz ->
reference computed IN THE 30-CHANNEL SPACE -> optional ICA ocular removal.
References are never compared across schemes; each cell is self-contained.
"""
import mne
import numpy as np

from .io_bids import pick_erpcore_channels


def set_montage(raw):
    montage = mne.channels.make_standard_montage("standard_1005")
    rename = {}
    for ch in raw.ch_names:
        if ch.upper() in ("FP1", "FP2"):
            rename[ch] = ch.upper().replace("FP", "Fp")
    if rename:
        raw.rename_channels(rename)
    raw.set_montage(montage, match_case=False, on_missing="warn")
    return raw


def apply_reference(raw, scheme):
    """Reference in the 30-channel space (companion-project note: never
    inherit a reference computed on a larger montage)."""
    raw = raw.copy()
    if scheme == "P9P10":
        raw.set_eeg_reference(["P9", "P10"], projection=False, verbose="ERROR")
    elif scheme == "average":
        raw.set_eeg_reference("average", projection=False, verbose="ERROR")
    elif scheme == "REST":
        sphere = mne.make_sphere_model("auto", "auto", raw.info,
                                       verbose="ERROR")
        src = mne.setup_volume_source_space(sphere=sphere, pos=15.0,
                                            verbose="ERROR")
        fwd = mne.make_forward_solution(raw.info, trans=None, src=src,
                                        bem=sphere, verbose="ERROR")
        raw.set_eeg_reference("REST", forward=fwd, verbose="ERROR")
    else:
        raise ValueError(scheme)
    return raw


def run_ica_ocular(raw, random_state=20260901):
    """ICA ocular removal. Uses EOG channels when present, else Fp1/Fp2
    as proxies (ERP CORE BIDS carries HEOG/VEOG as misc channels in some
    conversions; verified on the discovery set)."""
    ica = mne.preprocessing.ICA(n_components=0.999, method="fastica",
                                random_state=random_state, verbose="ERROR")
    filt = raw.copy().filter(1.0, None, verbose="ERROR")
    ica.fit(filt, verbose="ERROR")
    eog_chs = [ch for ch in raw.ch_names
               if ch.upper() in ("HEOG", "VEOG")] or ["Fp1", "Fp2"]
    bads = []
    for ch in eog_chs:
        if ch in raw.ch_names:
            idx, _ = ica.find_bads_eog(raw, ch_name=ch, verbose="ERROR")
            bads.extend(idx)
    ica.exclude = sorted(set(bads))
    return ica.apply(raw.copy(), verbose="ERROR")


def preprocess_cell(raw, l_freq, h_freq, reference, ica, resample_sfreq=None):
    raw30, missing = pick_erpcore_channels(raw)
    if missing:
        raise RuntimeError(f"missing shared channels: {missing}")
    raw30 = set_montage(raw30)
    raw30.filter(l_freq, h_freq, verbose="ERROR")
    if resample_sfreq and raw30.info["sfreq"] > resample_sfreq:
        raw30.resample(resample_sfreq, verbose="ERROR")
    raw30 = apply_reference(raw30, reference)
    if ica:
        raw30 = run_ica_ocular(raw30)
    return raw30
