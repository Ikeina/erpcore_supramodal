#!/usr/bin/env python
"""Split-half reliability, LOSO group-filter evaluation, and export of the
versioned group filter artifact (prereg items 15 and 23).

The exported filter is the instrument the companion projects consume
(LEP transfer; PD stopping-task reanalysis). Export only after the
discovery-set finalization commit; version it.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from erpcore_supramodal.config import (load_config, grid_cells, cell_name,  # noqa: E402
                                       available_tasks)
from erpcore_supramodal import ged as G                                   # noqa: E402
from erpcore_supramodal import deconvolve as dc                           # noqa: E402
from erpcore_supramodal.pipeline import load_task, cell_dir               # noqa: E402
from erpcore_supramodal.reliability import (split_half_percentages,       # noqa: E402
                                            group_filter, loso_filters,
                                            export_filter, spearman_brown)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell-index", type=int, required=True)
    ap.add_argument("--config", default=None)
    ap.add_argument("--export-version", default="0.0.0-provisional")
    ap.add_argument("--prereg-doi", default="")
    args = ap.parse_args()
    cfg = load_config(args.config)
    ref, ica = grid_cells(cfg)[args.cell_index]
    cdir = cell_dir(cfg, ref, ica)
    win = cfg["evoked_window_s"]

    filt = np.load(cdir / "subject_filters.npz", allow_pickle=False)
    subjects = [str(s) for s in filt["subjects"]]
    W = filt["weights"]
    ch_names = [str(c) for c in filt["ch_names"]]

    # split-half: odd/even trials -> classic evoked halves -> EV of the
    # subject's own full filter in each half
    rows = []
    for i, sub in enumerate(subjects):
        for task in available_tasks(cfg, sub):
            d = load_task(cfg, ref, ica, sub, task)
            ep, times, w = d["epochs"], d["times"], W[i]
            halves = []
            for parity in (0, 1):
                evk = np.nanmean(ep[parity::2], axis=0)
                evk -= evk[:, times < 0].mean(axis=1, keepdims=True)
                halves.append(G.explained_variance(evk, times, win, w))
            rows.append({"subject": sub, "task": task,
                         "ev_odd": halves[1], "ev_even": halves[0]})
    sh = pd.DataFrame(rows)
    rel = {task: split_half_percentages(g.ev_odd, g.ev_even)
           for task, g in sh.groupby("task")}
    sh.to_csv(cdir / "split_half.csv", index=False)

    # LOSO group filter
    loso_rows = []
    for i, g in loso_filters(W):
        sub = subjects[i]
        for task in available_tasks(cfg, sub):
            d = load_task(cfg, ref, ica, sub, task)
            ev_g = G.explained_variance(d["evoked"], d["times"], win, g)
            ev_own = G.explained_variance(d["evoked"], d["times"], win, W[i])
            loso_rows.append({"subject": sub, "task": task,
                              "ev_group_filter": ev_g, "ev_own_filter": ev_own,
                              "difference": ev_own - ev_g})
    pd.DataFrame(loso_rows).to_csv(cdir / "loso_group_filter.csv", index=False)

    # export versioned group filter
    gw = group_filter(W)
    Smean = None
    pattern = filt["patterns"].mean(axis=0)
    pattern = pattern / np.linalg.norm(pattern)
    out = cdir / f"group_filter_{cell_name(ref, ica)}_v{args.export_version}.npz"
    sha = export_filter(out, gw, pattern, ch_names, ref,
                        prereg_doi=args.prereg_doi,
                        version=args.export_version,
                        notes="Consumers: subset to these 30 channels FIRST, "
                              "then compute this reference in the 30-channel "
                              "space, band-pass 0.1-30 Hz, then project.")
    print("split-half (Spearman-Brown) per task:",
          {k: None if v is None else round(v, 3) if v == v else None
           for k, v in rel.items()})
    print(f"exported {out}\nSHA256 {sha}")


if __name__ == "__main__":
    main()
