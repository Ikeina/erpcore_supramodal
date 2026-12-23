#!/usr/bin/env python
"""Circular-shift surrogates for one (subject, cell): reps [start, start+n).

Writes two nulls per rep and holdout task:
  percentage_surr      - full surrogate pipeline (H1a null)
  transfer_null        - filter trained on surrogate data, evaluated on the
                         REAL holdout evoked (H1b null i)
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from erpcore_supramodal.config import (load_config, grid_cells,        # noqa: E402
                                       available_tasks)
from erpcore_supramodal import ged as G                                # noqa: E402
from erpcore_supramodal import deconvolve as dc                        # noqa: E402
from erpcore_supramodal.pipeline import load_task, subj_task_dir, cell_dir  # noqa: E402
from erpcore_supramodal.surrogates import shift_events, surrogate_seed  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subject", required=True)
    ap.add_argument("--cell-index", type=int, required=True)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    ref, ica = grid_cells(cfg)[args.cell_index]
    win = cfg["evoked_window_s"]
    tmin, tmax = cfg["epoch"]["tmin"], cfg["epoch"]["tmax"]
    sign_ch = cfg["ged"]["sign_channel"]

    avail = available_tasks(cfg, args.subject)  # item 19 exclusions
    tasks = {}
    for t in avail:
        d = load_task(cfg, ref, ica, args.subject, t)
        z = np.load(subj_task_dir(cfg, ref, ica, args.subject, t)
                    / "continuous.npz")
        d["data"] = z["data"]
        tasks[t] = d
    ch_names = tasks[avail[0]]["ch_names"]
    real_Scov = {t: G.evoked_cov(d["evoked"], d["times"], win)
                 for t, d in tasks.items()}

    rows = []
    for rep in range(args.start, args.start + args.n):
        seed = surrogate_seed(cfg["split"]["seed"], args.subject,
                              args.cell_index, rep)
        rng = np.random.default_rng(seed)
        surr_Scov, surr_evk = {}, {}
        for t, d in tasks.items():
            ev_s = shift_events(d["events"], d["sfreq"], rng)
            if t in cfg["deconvolve_tasks"]:
                rerps, times, _ = dc.rerp(d["data"], ev_s, d["sfreq"],
                                          tmin, tmax)
                evk = dc.weighted_evoked(rerps, ev_s)
            else:
                evk, times = dc.classic_evoked(d["data"], ev_s, d["sfreq"],
                                               tmin, tmax)
            surr_Scov[t] = G.evoked_cov(evk, times, win)
            surr_evk[t] = (evk, times)
        Rcov = {t: G.residual_cov(d["resid_epochs"])[0]
                for t, d in tasks.items()}
        for hold in avail:
            S, R, _, evecs = G.lopo_shared_filter(surr_Scov, Rcov, hold)
            w, a = G.fix_sign_and_norm(evecs[:, 0], S, ch_names, sign_ch)
            evk_h, times_h = surr_evk[hold]
            rows.append({"subject": args.subject, "rep": rep, "task": hold,
                         "percentage_surr":
                             G.explained_variance(evk_h, times_h, win, w),
                         "transfer_null":
                             G.explained_variance(tasks[hold]["evoked"],
                                                  tasks[hold]["times"],
                                                  win, w)})
    out = cell_dir(cfg, ref, ica) / "surrogates"
    out.mkdir(parents=True, exist_ok=True)
    f = out / f"sub-{args.subject}_reps-{args.start:05d}-{args.start+args.n-1:05d}.csv"
    pd.DataFrame(rows).to_csv(f, index=False)
    print(f"wrote {f} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
