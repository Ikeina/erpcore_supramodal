#!/usr/bin/env python
"""Confirmatory statistics for one cell and one subject set (prereg item 17).

Usage: run_06_stats.py --cell-index 0 --set discovery|confirmation|all
"""
import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from erpcore_supramodal.config import (load_config, grid_cells, cell_name,  # noqa: E402
                                       available_tasks)
from erpcore_supramodal.split import make_split                           # noqa: E402
from erpcore_supramodal import stats as S                                 # noqa: E402
from erpcore_supramodal import ged as G                                   # noqa: E402


def random_smooth_filters(ch_names, n, sigma_m=0.06, seed=20260901):
    import mne
    info = mne.create_info(list(ch_names), 1000.0, "eeg")
    info.set_montage(mne.channels.make_standard_montage("standard_1005"),
                     match_case=False)
    pos = np.array([c["loc"][:3] for c in info["chs"]])
    d = np.linalg.norm(pos[:, None] - pos[None, :], axis=-1)
    K = np.exp(-0.5 * (d / sigma_m) ** 2) + 1e-6 * np.eye(len(ch_names))
    L = np.linalg.cholesky(K)
    rng = np.random.default_rng(seed)
    W = rng.standard_normal((n, len(ch_names))) @ L.T
    return W / np.linalg.norm(W, axis=1, keepdims=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell-index", type=int, required=True)
    ap.add_argument("--set", default="confirmation",
                    choices=["discovery", "confirmation", "all"])
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    ref, ica = grid_cells(cfg)[args.cell_index]
    cdir = Path(cfg["deriv_root"]) / cell_name(ref, ica)
    split = make_split()
    if args.set == "all":
        keep = split["discovery"] + split["confirmation"]
    else:
        keep = split[args.set]

    def drop_excluded(df):
        """Item 19: drop (subject, task) pairs on the published exclusion
        lists. Protects against surrogate files computed before the lists
        were wired in; percentages/amplitudes are already exclusion-aware."""
        ok = df.apply(lambda r: r.task in available_tasks(cfg, r.subject),
                      axis=1)
        return df[ok]

    perc = pd.read_csv(cdir / "percentages.csv", dtype={"subject": str})
    amps = pd.read_csv(cdir / "amplitudes.csv", dtype={"subject": str})
    perc = drop_excluded(perc[perc.subject.isin(keep)])
    amps = drop_excluded(amps[amps.subject.isin(keep)])
    surr_files = glob.glob(str(cdir / "surrogates" / "*.csv"))
    surr = (pd.concat([pd.read_csv(f, dtype={"subject": str})
                       for f in surr_files])
            if surr_files else pd.DataFrame())
    if len(surr):
        surr = drop_excluded(surr[surr.subject.isin(keep)])

    report = {"cell": cell_name(ref, ica), "set": args.set,
              "n_subjects": perc.subject.nunique()}

    # H1a: per-task percentage, CI, band, percentile vs surrogate null,
    # paired shared vs largest specific
    h1a = {}
    pvals = []
    for task, g in perc.groupby("task"):
        mean, ci = S.bootstrap_ci(g.percentage, cfg["stats"]["n_bootstrap"])
        entry = {"mean_percentage": mean, "ci95": ci,
                 "band": S.band(mean, tuple(cfg["stats"]["bands"])),
                 "median_rank": float(g["rank"].median()),
                 "mean_cosine_template": float(g.cosine_template.mean())}
        if len(surr):
            null_means = (surr[surr.task == task]
                          .groupby("rep").percentage_surr.mean())
            entry["percentile_vs_surrogate"] = S.percentile_vs_null(
                mean, null_means.to_numpy())
            entry["surrogate_null_mean"] = float(null_means.mean())
        test = S.paired_test(g.percentage, g.specific_percentage)
        entry["shared_vs_specific"] = test
        pvals.append(test["p_t"])
        h1a[task] = entry
    adj = S.holm(pvals)
    for i, task in enumerate(h1a):
        h1a[task]["shared_vs_specific"]["p_holm"] = float(adj[i])
    report["H1a"] = h1a

    # H1b: critical auditory fold vs two nulls
    aud = cfg["auditory_task"]
    obs = perc[perc.task == aud].percentage.mean()
    h1b = {"auditory_fold_mean": float(obs)}
    if len(surr):
        tn = (surr[surr.task == aud].groupby("rep")
              .transfer_null.mean().to_numpy())
        h1b["percentile_vs_surrogate_trained_filters"] = \
            S.percentile_vs_null(obs, tn)
    filt = np.load(cdir / "subject_filters.npz", allow_pickle=False)
    ch_names = [str(c) for c in filt["ch_names"]]
    # random smooth filters null, evaluated per subject on the auditory fold
    W = random_smooth_filters(ch_names, 1000)
    ev_null = []
    for sub in perc[perc.task == aud].subject.unique():
        from erpcore_supramodal.pipeline import load_task
        d = load_task(cfg, ref, ica, sub, aud)
        ev_null.append([G.explained_variance(d["evoked"], d["times"],
                                             cfg["evoked_window_s"], w)
                        for w in W])
    ev_null = np.mean(np.array(ev_null), axis=0)
    h1b["percentile_vs_random_smooth_filters"] = S.percentile_vs_null(obs, ev_null)
    report["H1b"] = h1b

    # H2 (descriptive, pinned)
    report["H2_descriptive"] = S.h2_descriptive(perc, cfg["soa_s"])

    # H3a habituation (finalized task-adjusted model) + per-task + recovery
    report["H3a_interaction"] = S.h3a_habituation(amps)
    report["H3a_per_task"] = S.h3a_per_task(amps)
    report["H3a_recovery"] = S.h3a_recovery(amps)

    # H3b noise-corrected CV (frozen item 5 correction and demotion rule):
    # corrected variance = var(post) - var(prestim); if non-positive in more
    # than 10% of subject-paradigm cells, H3b is demoted to descriptive.
    # Raw CV and a residual-based correction are reported alongside
    # (descriptive / labeled exploratory).
    cv_rows, nonpos, total = [], 0, 0
    has_pre = "amplitude_prestim" in amps.columns
    for (sub, task, comp), g in amps.groupby(["subject", "task", "comp_type"]):
        a = g.amplitude.to_numpy()
        raw_cv = (np.std(a, ddof=1) / abs(np.mean(a))
                  if np.mean(a) != 0 else np.nan)
        row = {"subject": sub, "task": task, "comp_type": comp,
               "cv_raw": raw_cv, "cv_corr": np.nan, "cv_resid": np.nan}
        if has_pre:
            total += 1
            cc = S.h3b_corrected_cv(a, g.amplitude_prestim.to_numpy())
            if cc != cc:
                nonpos += 1
            row["cv_corr"] = cc
            if "amplitude_resid" in g.columns:
                row["cv_resid"] = S.h3b_corrected_cv(
                    a, g.amplitude_resid.to_numpy())
        cv_rows.append(row)
    cvr = pd.DataFrame(cv_rows)
    h3b = {}
    for col, label in (("cv_corr", "corrected"), ("cv_raw", "raw_descriptive"),
                       ("cv_resid", "residual_exploratory")):
        cvd = cvr.pivot_table(index=["subject", "task"], columns="comp_type",
                              values=col)
        if {"shared", "specific"} <= set(cvd.columns) and cvd.notna().any().any():
            h3b[label] = S.paired_test(cvd["shared"], cvd["specific"])
    if has_pre and total:
        h3b["prop_nonpositive_cells"] = nonpos / total
        h3b["demoted_to_descriptive"] = bool(nonpos / total > 0.10)
    report["H3b"] = h3b

    # H3c deviance (MMN critical, P3 secondary)
    h3c = {}
    for task in ["MMN", "P3"]:
        sub_rows = []
        g = amps[(amps.task == task) & (amps.comp_type == "shared")]
        for sub, gg in g.groupby("subject"):
            labels = np.where(gg.trial_type.str.contains("deviant|target",
                                                         case=False),
                              "deviant", "standard")
            dev, std = S.h3c_deviance(gg.amplitude.to_numpy(), labels,
                                      cfg["stats"]["h3c_resamples"])
            sub_rows.append({"subject": sub, "dev": dev, "std": std})
        dd = pd.DataFrame(sub_rows).dropna()
        if len(dd) >= 3:
            h3c[task] = S.paired_test(dd["dev"], dd["std"])
    report["H3c"] = h3c

    out = cdir / f"stats_{args.set}.json"
    with open(out, "w") as f:
        json.dump(report, f, indent=2, default=float)
    print(json.dumps(report, indent=2, default=float)[:2000])
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
