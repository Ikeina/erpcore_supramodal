#!/usr/bin/env python
"""Probabilistic-ICA convergence analysis for one cell (prereg item 15)."""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from erpcore_supramodal.config import (load_config, grid_cells,        # noqa: E402
                                       available_tasks)
from erpcore_supramodal.pica import pica_decompose, liang_classify     # noqa: E402
from erpcore_supramodal import ged as G                                # noqa: E402
from erpcore_supramodal.pipeline import load_task, cell_dir            # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell-index", type=int, required=True)
    ap.add_argument("--subjects", nargs="*", required=True)
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    ref, ica = grid_cells(cfg)[args.cell_index]
    cdir = cell_dir(cfg, ref, ica)
    filt = np.load(cdir / "subject_filters.npz", allow_pickle=False)
    fsubs = [str(s) for s in filt["subjects"]]

    rows = []
    for sub in args.subjects:
        try:
            tasks = {t: load_task(cfg, ref, ica, sub, t)
                     for t in available_tasks(cfg, sub)}
        except FileNotFoundError:
            continue
        evokeds = {t: d["evoked"] for t, d in tasks.items()}
        A, sources, torder = pica_decompose(evokeds)
        prestim_sd = {}
        for t in torder:
            times = tasks[t]["times"]
            bl = times < 0
            prestim_sd[t] = sources[t][:, bl].std(axis=1)
        labels, Z = liang_classify(sources, prestim_sd)
        # agreement with GED shared pattern
        agree = np.nan
        if sub in fsubs:
            a_ged = filt["patterns"][fsubs.index(sub)]
            ti = [i for i, L in enumerate(labels) if L == "task-independent"]
            if ti:
                cos = [G.cosine(A[:, i], a_ged) for i in ti]
                agree = float(np.max(cos))
        rows.append({"subject": sub, "n_components": A.shape[1],
                     "n_noise": labels.count("noise"),
                     "n_task_dependent": labels.count("task-dependent"),
                     "n_task_independent": labels.count("task-independent"),
                     "max_cosine_ged_vs_taskindependent": agree})
    out = cdir / "pica_convergence.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
