#!/usr/bin/env python
"""H1b pattern-similarity transfer test (exploratory; OSF addendum of
2026-12-22, registered before any confirmation-set analysis).

Specification (fixed in the addendum):
  Per subject, the shared spatial PATTERN of the filter trained on all
  available non-auditory paradigms (the auditory LOPO fold of item 15,
  identical construction) is compared with the auditory paradigm's own
  top within-paradigm GED pattern, as cosine similarity (sign fixed by
  Cz positivity on both). The observed statistic is the group mean
  cosine. The null is the distribution of the group mean cosine obtained
  by replacing the trained pattern with each of 1,000 random unit-norm
  spatially smooth topographies (the same generator and parameters as
  the frozen H1b null ii: Gaussian kernel on 3-D electrode positions,
  sigma 0.06 m, seed 20260901). The criterion is the 95th percentile.
  The test follows the item 14 robustness grid: the directional
  conclusion requires at least 4 of the 6 cells. Item 19 exclusions
  apply; a subject without the auditory paradigm contributes nothing.
  Rationale (discovery set, run_08 D3): raw explained variance cannot
  discriminate filter direction in a low-rank, spatially smooth evoked
  space, so the frozen H1b null ii bounds what any observed value can
  mean; the pattern statistic carries the directional claim.

Usage: run_09_h1b_pattern.py --cell-index <i> --set discovery|confirmation|all
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from erpcore_supramodal.config import (load_config, grid_cells, cell_name,  # noqa: E402
                                       available_tasks)
from erpcore_supramodal.split import make_split                             # noqa: E402
from erpcore_supramodal import ged as G                                     # noqa: E402
from erpcore_supramodal.pipeline import load_task, cell_dir                 # noqa: E402
from run_06_stats import random_smooth_filters                              # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell-index", type=int, required=True)
    ap.add_argument("--set", default="discovery",
                    choices=["discovery", "confirmation", "all"])
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    ref, ica = grid_cells(cfg)[args.cell_index]
    split = make_split()
    if args.set == "all":
        subjects = split["discovery"] + split["confirmation"]
    else:
        subjects = split[args.set]

    aud, win = cfg["auditory_task"], cfg["evoked_window_s"]
    sign_ch = cfg["ged"]["sign_channel"]
    cos_obs, aud_pats, used = [], [], []
    ch = None
    for sub in subjects:
        avail = available_tasks(cfg, sub)
        if aud not in avail:
            continue
        try:
            tasks = {t: load_task(cfg, ref, ica, sub, t) for t in avail}
        except FileNotFoundError as e:
            print(f"skip sub-{sub}: {e}")
            continue
        if ch is None:
            ch = tasks[aud]["ch_names"]
        Scov = {t: G.evoked_cov(d["evoked"], d["times"], win)
                for t, d in tasks.items()}
        Rcov = {t: G.residual_cov(d["resid_epochs"])[0]
                for t, d in tasks.items()}
        S, R, _, evecs = G.lopo_shared_filter(Scov, Rcov, aud, n_keep=1)
        _, a_lopo = G.fix_sign_and_norm(evecs[:, 0], S, ch, sign_ch)
        withins = G.within_paradigm_components(Scov[aud], Rcov[aud], n_keep=1)
        _, a_aud = G.fix_sign_and_norm(withins[:, 0], G.trace_norm(Scov[aud]),
                                       ch, sign_ch)
        cos_obs.append(G.cosine(a_lopo, a_aud))
        aud_pats.append(a_aud)
        used.append(sub)

    W = random_smooth_filters(ch, 1000)
    null = np.mean([[G.cosine(w, p) for w in W] for p in aud_pats], axis=0)
    obs = float(np.mean(cos_obs))
    report = {
        "cell": cell_name(ref, ica), "set": args.set, "n_subjects": len(used),
        "mean_cosine_observed": obs,
        "null_mean": float(null.mean()),
        "null_p95": float(np.percentile(null, 95)),
        "percentile_vs_null": float(100.0 * (obs > null).mean()),
        "passes_95": bool(obs > np.percentile(null, 95)),
        "per_subject": {s: float(c) for s, c in zip(used, cos_obs)},
    }
    out = cell_dir(cfg, ref, ica) / f"h1b_pattern_{args.set}.json"
    with open(out, "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
