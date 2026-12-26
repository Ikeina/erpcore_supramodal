#!/usr/bin/env python
"""Main figures for the ERP CORE supramodal paper (skeleton v1).

F1 design and instrument; F2 H1a extent; F3 supramodality; F4 dynamics.
Primary display = confirmation set (filled), discovery alongside (open).

Usage:
  python code/run_10_figures.py                     # all four, primary cell
  python code/run_10_figures.py --figures 2 3
  python code/run_10_figures.py --primary-set discovery --no-secondary
Outputs PDF+PNG into figures/.
Degrades gracefully: missing surrogates or missing subjects are skipped
with a printed warning, never a crash.
"""
import argparse
import glob
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrow, Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parent))
from erpcore_supramodal.config import (load_config, grid_cells, cell_name,
                                       available_tasks)
from erpcore_supramodal.split import make_split
from erpcore_supramodal import ged as G
from erpcore_supramodal import stats as S
from erpcore_supramodal.pipeline import load_task
from run_03_ged_lopo import template_for
from run_06_stats import random_smooth_filters

import mne
mne.set_log_level("ERROR")
warnings.filterwarnings("ignore")

TASKS = ["MMN", "N170", "N2pc", "N400", "P3", "ERN"]
C_CONF = "#1b6ca8"      # confirmation, filled
C_DISC = "#8ca8c9"      # discovery, open/lighter
C_NULL = "#b8b8b8"
C_ACCENT = "#c2452f"
plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 150,
                     "pdf.fonttype": 42, "savefig.bbox": "tight"})


def info_for(ch_names):
    info = mne.create_info(list(ch_names), 256.0, "eeg")
    info.set_montage(mne.channels.make_standard_montage("standard_1005"),
                     match_case=False)
    return info


def topo(ax, vec, info, title="", vlim=None):
    v = np.asarray(vec, float)
    lim = vlim or float(np.abs(v).max())
    mne.viz.plot_topomap(v, info, axes=ax, show=False, contours=4,
                         vlim=(-lim, lim), cmap="RdBu_r")
    if title:
        ax.set_title(title, pad=2)


def lopo_patterns(cfg, ref, ica, subjects, hold_out=None):
    """Per-subject LOPO patterns. hold_out=None: pattern per task (trained
    without that task). hold_out=task: only that fold. Returns dict
    task -> list of (subject, pattern) and dict subject -> within-top pattern
    of hold_out when requested."""
    sign_ch = cfg["ged"]["sign_channel"]
    win = cfg["evoked_window_s"]
    pats = {t: [] for t in cfg["tasks"]}
    aud_own = {}
    ch = None
    for sub in subjects:
        avail = available_tasks(cfg, sub)
        try:
            tasks = {t: load_task(cfg, ref, ica, sub, t) for t in avail}
        except FileNotFoundError:
            print(f"  [skip sub-{sub}: cache missing]")
            continue
        if ch is None:
            ch = tasks[avail[0]]["ch_names"]
        Scov = {t: G.evoked_cov(d["evoked"], d["times"], win)
                for t, d in tasks.items()}
        Rcov = {t: G.residual_cov(d["resid_epochs"])[0]
                for t, d in tasks.items()}
        folds = [hold_out] if hold_out else avail
        for t in folds:
            if t not in avail:
                continue
            Sm, Rm, _, evecs = G.lopo_shared_filter(Scov, Rcov, t, n_keep=1)
            _, a = G.fix_sign_and_norm(evecs[:, 0], Sm, ch, sign_ch)
            pats[t].append((sub, a))
            if hold_out:
                withins = G.within_paradigm_components(Scov[t], Rcov[t], n_keep=1)
                _, a_own = G.fix_sign_and_norm(withins[:, 0],
                                               G.trace_norm(Scov[t]), ch, sign_ch)
                aud_own[sub] = a_own
    return pats, aud_own, ch


def mean_pattern(entries):
    A = np.array([a for _, a in entries])
    m = A.mean(axis=0)
    return m / np.linalg.norm(m)


# ---------------------------------------------------------------- figure 1
def figure1(cfg, ref, ica, out):
    fig = plt.figure(figsize=(7.0, 5.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.1, 1.0], hspace=0.45, wspace=0.3)

    # (a) SOA structure
    ax = fig.add_subplot(gs[0, 0])
    soa = cfg["soa_s"]
    for i, t in enumerate(TASKS):
        times = np.arange(0, 10, soa[t])
        ax.scatter(times, np.full_like(times, len(TASKS) - i), marker="|",
                   s=90, color=C_CONF if t == "MMN" else "0.25", linewidths=1.2)
        ax.text(10.15, len(TASKS) - i, f"{t}  ({soa[t]:.2f} s)",
                va="center", fontsize=7)
    ax.axvspan(0, 10, color="0.95", zorder=0)
    ax.set_yticks([])
    ax.set_xlabel("time (s)")
    ax.set_xlim(0, 13.5)
    ax.set_title("a  Massed stimulation in all six paradigms")

    # (b) LOPO schematic
    ax = fig.add_subplot(gs[0, 1])
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.axis("off")
    for i, t in enumerate(TASKS):
        held = t == "MMN"
        ax.add_patch(Rectangle((0.02, 0.84 - 0.13 * i), 0.3, 0.1,
                               facecolor=C_ACCENT if held else "0.85",
                               edgecolor="0.3", lw=0.6))
        ax.text(0.17, 0.89 - 0.13 * i, t, ha="center", va="center",
                fontsize=7, color="white" if held else "black")
    ax.add_patch(FancyArrow(0.36, 0.55, 0.16, 0.0, width=0.015,
                            head_width=0.05, color="0.3"))
    ax.text(0.44, 0.62, "train on five\n(trace-normalized)", ha="center", fontsize=6.5)
    ax.add_patch(Rectangle((0.56, 0.45, ), 0.4, 0.2, facecolor="white",
                           edgecolor="0.3", lw=0.8))
    ax.text(0.76, 0.55, "shared filter\n(GED, Ledoit-Wolf R)",
            ha="center", va="center", fontsize=7)
    ax.add_patch(FancyArrow(0.76, 0.43, 0.0, -0.12, width=0.012,
                            head_width=0.04, color=C_ACCENT))
    ax.text(0.76, 0.2, "evaluated on the\nheld-out paradigm",
            ha="center", fontsize=7, color=C_ACCENT)
    ax.set_title("b  Leave-one-paradigm-out")

    # (c) template vs released group filter pattern
    gfp = None
    for cand in [Path(cfg["deriv_root"]).parent / "artifacts" / "v1.0.0"
                 / f"group_filter_{cell_name(ref, ica)}_v1.0.0.npz",
                 Path(cfg["deriv_root"]) / cell_name(ref, ica)
                 / f"group_filter_{cell_name(ref, ica)}_v1.0.0.npz"]:
        if cand.exists():
            gfp = np.load(cand, allow_pickle=False)
            break
    pattern, ch, provisional = None, None, False
    if gfp is not None:
        pattern = np.asarray(gfp["pattern"], float)
        ch = [str(c) for c in gfp["ch_names"]]
    else:
        sf = Path(cfg["deriv_root"]) / cell_name(ref, ica) / "subject_filters.npz"
        if sf.exists():
            z = np.load(sf, allow_pickle=False)
            pattern = z["patterns"].mean(axis=0)
            pattern = pattern / np.linalg.norm(pattern)
            ch = [str(c) for c in z["ch_names"]]
            provisional = True
    ax1 = fig.add_subplot(gs[1, 0])
    if pattern is not None:
        info = info_for(ch)
        tmpl = template_for(ch, cfg, ref)
        fig_w = ax1.get_position()
        ax1.axis("off")
        sub = fig.add_gridspec(1, 2, left=fig_w.x0, right=fig_w.x1,
                               bottom=fig_w.y0, top=fig_w.y1 - 0.03)
        axa = fig.add_subplot(sub[0, 0]); axb = fig.add_subplot(sub[0, 1])
        topo(axa, tmpl, info, "a priori template")
        lab = "mean subject pattern" if provisional else "group pattern v1.0.0"
        topo(axb, pattern, info, lab)
        cosv = G.cosine(pattern, tmpl)
        ax1.set_title(f"c  Instrument (cosine {cosv:.2f})", y=1.02)
    else:
        ax1.text(0.5, 0.5, "no pattern source found", ha="center")
        ax1.axis("off")

    # (d) firewall timeline
    ax = fig.add_subplot(gs[1, 1])
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.autoscale(False)
    ax.axis("off")
    events = [("Sep 2026", "registration frozen\n(before download)"),
              ("Nov", "data download\n(provenance logged)"),
              ("Dec", "discovery set n=20\nparameters finalized"),
              ("Dec 23", "Addendum 1\ntimestamped"),
              ("Dec 24", "confirmation set\nn=20, untouched")]
    ax.plot([0.03, 0.97], [0.55, 0.55], color="0.3", lw=1)
    for i, (d, lab) in enumerate(events):
        x = 0.08 + i * 0.21
        ax.plot([x], [0.55], "o", color=C_CONF if i < 4 else C_ACCENT, ms=5)
        ax.text(x, 0.64, d, ha="center", fontsize=6.5, weight="bold")
        y = 0.44 if i % 2 == 0 else 0.16
        ax.plot([x, x], [0.52, y + 0.06], color="0.75", lw=0.5)
        ax.text(x, y, lab, ha="center", va="top", fontsize=6)
    ax.set_title("d  Two-stage design")
    fig.savefig(out / "fig1_design.pdf"); fig.savefig(out / "fig1_design.png")
    plt.close(fig)
    print("wrote fig1")


# ---------------------------------------------------------------- figure 2
def figure2(cfg, ref, ica, cdir, prim, seco, out):
    perc = pd.read_csv(cdir / "percentages.csv", dtype={"subject": str})
    bands = cfg["stats"]["bands"]
    surr_files = glob.glob(str(cdir / "surrogates" / "*.csv"))
    surr = (pd.concat([pd.read_csv(f, dtype={"subject": str})
                       for f in surr_files]) if surr_files else None)

    fig = plt.figure(figsize=(7.0, 6.6))
    gs = fig.add_gridspec(3, 1, height_ratios=[1.3, 0.85, 0.9], hspace=0.5)

    # (a) percentages per task
    ax = fig.add_subplot(gs[0])
    rng = np.random.default_rng(7)
    for i, t in enumerate(TASKS):
        for s_set, color, filled, dx in ((seco, C_DISC, False, -0.18),
                                         (prim, C_CONF, True, 0.1)):
            if s_set is None:
                continue
            g = perc[(perc.task == t) & (perc.subject.isin(s_set))]
            if not len(g):
                continue
            x = i + dx + rng.uniform(-0.05, 0.05, len(g))
            ax.scatter(x, g.percentage, s=12,
                       facecolor=color if filled else "none",
                       edgecolor=color, linewidth=0.8, zorder=3)
            m, ci = S.bootstrap_ci(g.percentage, 2000)
            ax.errorbar(i + dx, m, yerr=[[m - ci[0]], [ci[1] - m]],
                        fmt="_", color=color, ms=16, capsize=3,
                        elinewidth=1.4, zorder=4)
        if surr is not None:
            nm = surr[(surr.task == t) & (surr.subject.isin(prim))] \
                .groupby("rep").percentage_surr.mean()
            if len(nm):
                ax.add_patch(Rectangle((i - 0.38, np.percentile(nm, 2.5)), 0.76,
                                       np.percentile(nm, 97.5) - np.percentile(nm, 2.5),
                                       facecolor=C_NULL, alpha=0.5, zorder=1))
    for b in bands:
        ax.axhline(b, color="0.6", lw=0.6, ls="--", zorder=0)
        ax.text(len(TASKS) - 0.45, b + 0.7, f"{b}%", fontsize=6, color="0.4")
    ax.set_xticks(range(len(TASKS)), TASKS)
    ax.set_ylabel("shared-component evoked variance (%)")
    ax.set_title("a  H1a: extent per paradigm (filled = confirmation, "
                 "open = discovery, grey = surrogate null)")
    ax.set_ylim(0, 100)

    # (b) grand-mean LOPO pattern per task (primary set)
    print("  computing grand-mean LOPO patterns (primary set)...")
    pats, _, ch = lopo_patterns(cfg, ref, ica, prim)
    ax0 = fig.add_subplot(gs[1]); ax0.axis("off")
    ax0.set_title("b  Shared-component pattern per held-out paradigm "
                  "(grand mean)", y=0.98)
    if ch is not None:
        info = info_for(ch)
        pos = ax0.get_position()
        sub = fig.add_gridspec(1, 6, left=pos.x0, right=pos.x1,
                               bottom=pos.y0, top=pos.y1 - 0.04)
        for i, t in enumerate(TASKS):
            axt = fig.add_subplot(sub[0, i])
            if pats[t]:
                topo(axt, mean_pattern(pats[t]), info, t)
            else:
                axt.axis("off")

    # (c) rank distribution + (d) robustness grid
    gsc = fig.add_gridspec(1, 2, left=0.08, right=0.98, bottom=0.05,
                           top=0.26, wspace=0.35)
    ax = fig.add_subplot(gsc[0, 0])
    for i, t in enumerate(TASKS):
        g = perc[(perc.task == t) & (perc.subject.isin(prim))]["rank"]
        for r in range(1, 6):
            n = int((g == r).sum())
            if n:
                ax.scatter(i, r, s=n * 14, color=C_CONF, alpha=0.8)
        n5 = int((g > 5).sum())
        if n5:
            ax.scatter(i, 5.8, s=n5 * 14, color="0.5")
    ax.set_xticks(range(len(TASKS)), TASKS)
    ax.set_yticks([1, 2, 3, 4, 5, 5.8], ["1", "2", "3", "4", "5", ">5"])
    ax.invert_yaxis()
    ax.set_ylabel("rank of shared component")
    ax.set_title("c  Rank (confirmation)")

    ax = fig.add_subplot(gsc[0, 1])
    cells = [cell_name(r, i) for r, i in grid_cells(cfg)]
    M = np.full((len(cells), len(TASKS)), np.nan)
    passed = np.zeros_like(M, bool)
    for ci_, cn in enumerate(cells):
        f = Path(cfg["deriv_root"]) / cn / "stats_confirmation.json"
        if not f.exists():
            continue
        r = json.load(open(f))
        for ti, t in enumerate(TASKS):
            e = r["H1a"].get(t, {})
            M[ci_, ti] = e.get("mean_percentage", np.nan)
            passed[ci_, ti] = e.get("percentile_vs_surrogate", 0) >= 95
    im = ax.imshow(M, cmap="Blues", vmin=0, vmax=70, aspect="auto")
    for ci_ in range(len(cells)):
        for ti in range(len(TASKS)):
            if np.isfinite(M[ci_, ti]):
                ax.text(ti, ci_, f"{M[ci_, ti]:.0f}", ha="center", va="center",
                        fontsize=6,
                        color="white" if M[ci_, ti] > 45 else "black")
                if passed[ci_, ti]:
                    ax.text(ti + 0.32, ci_ - 0.28, "*", fontsize=7,
                            color=C_ACCENT)
    ax.set_xticks(range(len(TASKS)), TASKS, fontsize=6)
    ax.set_yticks(range(len(cells)),
                  [c.replace("ref-", "").replace("_ica-", " / ICA ")
                   for c in cells], fontsize=6)
    ax.set_title("d  Robustness grid (confirmation; * = >95th pct)")
    plt.colorbar(im, ax=ax, shrink=0.8, label="%")
    fig.savefig(out / "fig2_h1a.pdf"); fig.savefig(out / "fig2_h1a.png")
    plt.close(fig)
    print("wrote fig2")


# ---------------------------------------------------------------- figure 3
def figure3(cfg, ref, ica, cdir, prim, out):
    aud = cfg["auditory_task"]
    win = cfg["evoked_window_s"]
    perc = pd.read_csv(cdir / "percentages.csv", dtype={"subject": str})
    obs_ev = perc[(perc.task == aud) & (perc.subject.isin(prim))].percentage.mean()
    surr_files = glob.glob(str(cdir / "surrogates" / "*.csv"))
    trained_null = None
    if surr_files:
        surr = pd.concat([pd.read_csv(f, dtype={"subject": str})
                          for f in surr_files])
        surr = surr[(surr.task == aud) & (surr.subject.isin(prim))]
        if len(surr):
            trained_null = surr.groupby("rep").transfer_null.mean().to_numpy()

    print("  computing auditory-fold patterns + nulls (primary set)...")
    pats, aud_own, ch = lopo_patterns(cfg, ref, ica, prim, hold_out=aud)
    info = info_for(ch) if ch else None
    W = random_smooth_filters(ch, 1000) if ch else None
    # random-smooth EV null, averaged over available subjects
    ev_null = None
    if ch:
        evs = []
        for sub in [s for s, _ in pats[aud]]:
            d = load_task(cfg, ref, ica, sub, aud)
            evs.append([G.explained_variance(d["evoked"], d["times"], win, w)
                        for w in W])
        ev_null = np.mean(np.array(evs), axis=0)
    # pattern cosines + null
    cos_obs = [G.cosine(a, aud_own[s]) for s, a in pats[aud] if s in aud_own]
    cos_null = (np.mean([[G.cosine(w, aud_own[s]) for w in W]
                         for s, _ in pats[aud] if s in aud_own], axis=0)
                if ch else None)

    fig = plt.figure(figsize=(7.0, 5.6))
    gs = fig.add_gridspec(2, 2, hspace=0.5, wspace=0.3)

    # (a) raw EV vs two nulls
    ax = fig.add_subplot(gs[0, 0])
    labels, data = [], []
    if trained_null is not None:
        labels.append("trained-filter\nsurrogate null"); data.append(trained_null)
    if ev_null is not None:
        labels.append("random smooth\nfilter null"); data.append(ev_null)
    if data:
        vp = ax.violinplot(data, showextrema=False)
        for b in vp["bodies"]:
            b.set_facecolor(C_NULL); b.set_alpha(0.7)
        for i, d in enumerate(data):
            ax.hlines(np.percentile(d, 95), i + 0.7, i + 1.3,
                      color="0.35", lw=1, ls=":")
    ax.axhline(obs_ev, color=C_ACCENT, lw=1.4)
    ax.text(0.52, obs_ev + 1, f"observed {obs_ev:.1f}%", color=C_ACCENT,
            fontsize=7)
    ax.set_xticks(range(1, len(labels) + 1), labels, fontsize=7)
    ax.set_ylabel("auditory-fold evoked variance (%)")
    ax.set_title("a  Registered H1b: raw variance\n(the second null bounds it)")

    # (b) the two patterns
    ax0 = fig.add_subplot(gs[0, 1]); ax0.axis("off")
    if info is not None and pats[aud]:
        pos = ax0.get_position()
        sub = fig.add_gridspec(1, 2, left=pos.x0, right=pos.x1,
                               bottom=pos.y0, top=pos.y1 - 0.05)
        axa = fig.add_subplot(sub[0, 0]); axb = fig.add_subplot(sub[0, 1])
        topo(axa, mean_pattern(pats[aud]), info, "trained without\nauditory")
        aud_entries = [(s, aud_own[s]) for s, _ in pats[aud] if s in aud_own]
        topo(axb, mean_pattern(aud_entries), info, "auditory own\ntop component")
        ax0.set_title(f"b  Pattern transfer (mean cosine "
                      f"{np.mean(cos_obs):.2f})", y=1.04)

    # (c) per-subject cosines vs null
    ax = fig.add_subplot(gs[1, 0])
    if cos_null is not None:
        ax.hist(cos_null, bins=40, color=C_NULL, alpha=0.8, density=True,
                label="null (group mean)")
        ax.axvline(np.percentile(cos_null, 95), color="0.35", ls=":", lw=1)
    for c in cos_obs:
        ax.axvline(c, color=C_CONF, alpha=0.45, lw=0.8, ymax=0.25)
    ax.axvline(np.mean(cos_obs), color=C_ACCENT, lw=1.6)
    ax.set_xlabel("cosine (LOPO pattern, auditory pattern)")
    ax.set_title("c  Per-subject cosines (ticks)\nand group mean (red)")
    ax.set_yticks([])

    # (d) six-cell verdict
    ax = fig.add_subplot(gs[1, 1])
    cells = [cell_name(r, i) for r, i in grid_cells(cfg)]
    for yi, cn in enumerate(cells):
        for setname, color, filled, dx in (("discovery", C_DISC, False, -0.12),
                                           ("confirmation", C_CONF, True, 0.12)):
            f = Path(cfg["deriv_root"]) / cn / f"h1b_pattern_{setname}.json"
            if not f.exists():
                continue
            r = json.load(open(f))
            ax.scatter(r["percentile_vs_null"], yi + dx, s=26,
                       facecolor=color if filled else "none",
                       edgecolor=color, linewidth=1.0, zorder=3)
    ax.axvline(95, color=C_ACCENT, lw=1, ls="--")
    ax.set_yticks(range(len(cells)),
                  [c.replace("ref-", "").replace("_ica-", " / ICA ")
                   for c in cells], fontsize=6.5)
    ax.set_xlabel("percentile of observed mean cosine vs null")
    ax.set_xlim(50, 101)
    ax.set_title("d  Addendum test across the grid\n(criterion >=4/6 at 95)")
    fig.savefig(out / "fig3_supramodal.pdf"); fig.savefig(out / "fig3_supramodal.png")
    plt.close(fig)
    print("wrote fig3")


# ---------------------------------------------------------------- figure 4
def figure4(cfg, ref, ica, cdir, prim, seco, out):
    perc = pd.read_csv(cdir / "percentages.csv", dtype={"subject": str})
    amps = pd.read_csv(cdir / "amplitudes.csv", dtype={"subject": str})
    fig = plt.figure(figsize=(7.0, 5.4))
    gs = fig.add_gridspec(2, 2, hspace=0.55, wspace=0.32)

    # (a) percentage vs SOA (descriptive H2)
    ax = fig.add_subplot(gs[0, 0])
    soa = cfg["soa_s"]
    rng = np.random.default_rng(3)
    for t in TASKS:
        g = perc[(perc.task == t) & (perc.subject.isin(prim))]
        x = np.log(soa[t]) + rng.uniform(-0.015, 0.015, len(g))
        ax.scatter(x, g.percentage, s=9, color=C_CONF, alpha=0.5)
        ax.scatter(np.log(soa[t]), g.percentage.mean(), s=46, color=C_ACCENT,
                   zorder=4)
        ax.annotate(t, (np.log(soa[t]), g.percentage.mean()),
                    textcoords="offset points", xytext=(6, 5), fontsize=6.5)
    ax.set_xlabel("log SOA (s)")
    ax.set_ylabel("shared variance (%)")
    ax.set_title("a  H2 (descriptive; modality and\nSOA confounded)")

    # (b) H3a per-task interactions with CIs (refit, primary set)
    ax = fig.add_subplot(gs[0, 1])
    import statsmodels.formula.api as smf
    d = amps[amps.subject.isin(prim)].copy()
    d = d[np.isfinite(d.amplitude) & (d.trial_in_task > 0)]
    d["logamp"] = np.log(np.abs(d.amplitude) + 1e-12)
    d["logtrial"] = np.log(d.trial_in_task)
    for i, t in enumerate(TASKS):
        g = d[d.task == t]
        if not len(g):
            continue
        try:
            m = smf.mixedlm("logamp ~ logtrial * comp_type", g,
                            groups=g["subject"]).fit(reml=True)
            k = [x for x in m.params.index if x.startswith("logtrial:comp_type")][0]
            est = m.params[k]
            lo, hi = m.conf_int().loc[k]
            ax.errorbar(est, i, xerr=[[est - lo], [hi - est]], fmt="o",
                        color=C_CONF, ms=4, capsize=2.5, elinewidth=1)
        except Exception as e:
            print(f"  [H3a refit {t}: {e}]")
    ax.axvline(0, color="0.5", lw=0.8)
    ax.set_yticks(range(len(TASKS)), TASKS)
    ax.set_xlabel("log-trial x component interaction")
    ax.set_title("b  H3a per paradigm (finalized model)")

    # (c) post-break recovery per component
    ax = fig.add_subplot(gs[1, 0])
    rec = {}
    for comp, g in d.groupby("comp_type"):
        per = g.groupby("subject").apply(
            lambda s: s.loc[s.post_break, "amplitude"].mean()
            - s.loc[s.pre_break_last10, "amplitude"].mean(),
            include_groups=False) * 1e6
        rec[comp] = per.dropna()
    if {"shared", "specific"} <= set(rec):
        common = rec["shared"].index.intersection(rec["specific"].index)
        for s in common:
            ax.plot([0, 1], [rec["shared"][s], rec["specific"][s]],
                    color="0.75", lw=0.5, zorder=1)
        for xi, comp in enumerate(("shared", "specific")):
            v = rec[comp][common]
            ax.scatter(np.full(len(v), xi), v, s=12, color=C_CONF, zorder=3)
            ax.hlines(v.median(), xi - 0.18, xi + 0.18, color=C_ACCENT,
                      lw=1.6, zorder=4)
    ax.axhline(0, color="0.5", lw=0.7)
    ax.set_xticks([0, 1], ["shared", "specific"])
    ax.set_ylabel("post-break minus pre-break (µV)")
    ax.set_title("c  H3a recovery")

    # (d) MMN deviance per subject
    ax = fig.add_subplot(gs[1, 1])
    g = d[(d.task == "MMN") & (d.comp_type == "shared")]
    pts = []
    for sub, gg in g.groupby("subject"):
        labels = np.where(gg.trial_type.str.contains("deviant", case=False),
                          "deviant", "standard")
        dev, std = S.h3c_deviance(gg.amplitude.to_numpy(), labels,
                                  cfg["stats"]["h3c_resamples"])
        if dev == dev:
            pts.append((std * 1e12, dev * 1e12))
    if pts:
        P = np.array(pts)
        lo, hi = P[P > 0].min() * 0.6, P.max() * 1.6
        ax.plot([lo, hi], [lo, hi], color="0.6", lw=0.7)
        ax.scatter(P[:, 0], P[:, 1], s=16, color=C_CONF)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_xlabel("standard power (pV², log)")
    ax.set_ylabel("deviant power (pV², log)")
    ax.set_title("d  H3c: MMN deviance on the\nshared component")
    fig.savefig(out / "fig4_dynamics.pdf"); fig.savefig(out / "fig4_dynamics.png")
    plt.close(fig)
    print("wrote fig4")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", default="ref-P9P10_ica-on")
    ap.add_argument("--figures", nargs="*", type=int, default=[1, 2, 3, 4])
    ap.add_argument("--primary-set", default="confirmation",
                    choices=["discovery", "confirmation", "all"])
    ap.add_argument("--no-secondary", action="store_true")
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    ref, ica = [(r, i) for r, i in grid_cells(cfg)
                if cell_name(r, i) == args.cell][0]
    cdir = Path(cfg["deriv_root"]) / args.cell
    split = make_split()
    prim = (split["discovery"] + split["confirmation"]
            if args.primary_set == "all" else split[args.primary_set])
    seco = None
    if not args.no_secondary:
        seco = split["discovery" if args.primary_set == "confirmation"
                     else "confirmation"]
    out = Path(cfg["deriv_root"]).parent / "figures"
    out.mkdir(exist_ok=True)
    if 1 in args.figures:
        figure1(cfg, ref, ica, out)
    if 2 in args.figures:
        figure2(cfg, ref, ica, cdir, prim, seco, out)
    if 3 in args.figures:
        figure3(cfg, ref, ica, cdir, prim, out)
    if 4 in args.figures:
        figure4(cfg, ref, ica, cdir, prim, seco, out)
    print(f"figures in {out}")


if __name__ == "__main__":
    main()
