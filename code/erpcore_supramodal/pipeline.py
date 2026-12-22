"""Glue: per-(subject, task, cell) processing and derivative paths."""
from pathlib import Path

import numpy as np
import pandas as pd

from .config import grid_cells, cell_name
from .io_bids import read_task_raw, set_samples, add_trial_context
from .preprocess import preprocess_cell
from . import deconvolve as dc


def cell_dir(cfg, ref, ica):
    return Path(cfg["deriv_root"]) / cell_name(ref, ica)


def subj_task_dir(cfg, ref, ica, subject, task):
    return cell_dir(cfg, ref, ica) / f"sub-{subject}" / f"task-{task}"


def process_subject_task(cfg, subject, task, ref, ica, save_continuous=True):
    """Preprocess one recording in one cell; save evoked (deconvolved and
    classic), residual covariance input epochs, and trial metadata."""
    raw, events = read_task_raw(cfg["bids_root"], subject, task)
    raw = preprocess_cell(raw, cfg["filter"]["l_freq"], cfg["filter"]["h_freq"],
                          ref, ica, resample_sfreq=cfg.get("resample_sfreq"))
    sf = raw.info["sfreq"]
    events = set_samples(events, sf)
    events = add_trial_context(events, cfg["surrogates"]["block_gap_s"])
    data = raw.get_data(picks="eeg")
    ch_names = [raw.ch_names[i] for i in
                range(len(raw.ch_names))]

    tmin, tmax = cfg["epoch"]["tmin"], cfg["epoch"]["tmax"]
    rerps, times, pred = dc.rerp(data, events, sf, tmin, tmax)
    evk_deconv = dc.weighted_evoked(rerps, events)
    evk_classic, _ = dc.classic_evoked(data, events, sf, tmin, tmax)
    use_deconv = task in cfg["deconvolve_tasks"]
    evoked = evk_deconv if use_deconv else evk_classic

    resid = dc.residual_epochs(data, pred, events, sf, tmin, tmax)
    lags = np.arange(int(round(tmin * sf)), int(round(tmax * sf)) + 1)
    epochs = dc.epoch_matrix(data, events["sample"].to_numpy(), lags)

    out = subj_task_dir(cfg, ref, ica, subject, task)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "evoked.npz",
                        evoked=evoked.astype(np.float32),
                        evoked_deconv=evk_deconv.astype(np.float32),
                        evoked_classic=evk_classic.astype(np.float32),
                        times=times, ch_names=np.array(ch_names),
                        used_deconvolution=use_deconv, sfreq=sf)
    np.save(out / "resid_epochs.npy", resid.astype(np.float32))
    np.save(out / "epochs.npy", epochs.astype(np.float32))
    events.to_csv(out / "events.csv", index=False)
    if save_continuous:
        np.savez_compressed(out / "continuous.npz",
                            data=data.astype(np.float32), sfreq=sf,
                            ch_names=np.array(ch_names))
    return out


def load_task(cfg, ref, ica, subject, task):
    out = subj_task_dir(cfg, ref, ica, subject, task)
    z = np.load(out / "evoked.npz", allow_pickle=False)
    events = pd.read_csv(out / "events.csv")
    return {"evoked": z["evoked"], "times": z["times"],
            "ch_names": [str(c) for c in z["ch_names"]],
            "sfreq": float(z["sfreq"]),
            "resid_epochs": np.load(out / "resid_epochs.npy"),
            "epochs": np.load(out / "epochs.npy"),
            "events": events, "dir": out}
