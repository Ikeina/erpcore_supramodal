#!/usr/bin/env python
"""Discovery-set diagnostics (exploratory, prereg item 16 workflow).

Committed as the discovery notebook justifying the v0.1.2 finalization
(run on 2026-12-22, discovery set, primary cell; outputs in the
finalization commit message and in the lab notes).

D1 subject pattern QC; D2 H3a model form; D3 H1b pattern-similarity transfer.
NOTE: this file is the script as executed on the discovery set BEFORE the
item-19 exclusion lists were wired in (they were found missing during this
very review). The finalized, exclusion-aware pattern test lives in
run_09_h1b_pattern.py and supersedes D3 for all reporting.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats as sps

sys.path.insert(0, str(Path(__file__).resolve().parent))
from erpcore_supramodal.config import load_config, grid_cells, cell_name
from erpcore_supramodal.split import make_split
from erpcore_supramodal import ged as G
from erpcore_supramodal.pipeline import load_task
from run_06_stats import random_smooth_filters

CELL = "ref-P9P10_ica-on"

cfg = load_config(None)
ref, ica = [(r, i) for r, i in grid_cells(cfg) if cell_name(r, i) == CELL][0]
cdir = Path(cfg["deriv_root"]) / CELL
f = np.load(cdir / "subject_filters.npz", allow_pickle=False)
subs = [str(s) for s in f["subjects"]]
pats, ch, tmpl = f["patterns"], [str(c) for c in f["ch_names"]], f["template"]

print("== D1 subject pattern QC (full filter, all tasks)")
for i, s in enumerate(subs):
    a = pats[i] / np.linalg.norm(pats[i])
    top = np.argsort(-np.abs(a))[:3]
    dom, cos = float(np.abs(a[top[0]])), G.cosine(a, tmpl)
    flag = "  <<< CHECK" if (dom > 0.6 or cos < 0.3) else ""
    print(f"sub-{s}: cos={cos:.2f} dom={dom:.2f} top3="
          + ",".join(f"{ch[j]}:{a[j]:+.2f}" for j in top) + flag)

print("\n== D2 H3a model form")
import statsmodels.formula.api as smf
amps = pd.read_csv(cdir / "amplitudes.csv", dtype={"subject": str})
d = amps[np.isfinite(amps.amplitude) & (amps.trial_in_task > 0)].copy()
d["logamp"] = np.log(np.abs(d.amplitude) + 1e-12)
d["logtrial"] = np.log(d.trial_in_task)
k = "logtrial:comp_type[T.specific]"
m = smf.mixedlm("logamp ~ logtrial*comp_type + C(task) + logtrial:C(task)",
                d, groups=d["subject"]).fit(reml=True)
print(f"with task fixed effects: {k} = {m.params[k]:+.4f}  p={m.pvalues[k]:.3g}")
print("per-task mixed models:")
for task, g in d.groupby("task"):
    mt = smf.mixedlm("logamp ~ logtrial*comp_type", g,
                     groups=g["subject"]).fit(reml=True)
    print(f"  {task:5s} interaction={mt.params[k]:+.4f}  p={mt.pvalues[k]:.3g}")

print("\nbinned slopes (10 bins, mean signed amp per bin):")
rows = []
for (task, comp, sub), g in d.groupby(["task", "comp_type", "subject"]):
    if len(g) < 50:
        continue
    bins = np.array_split(g.sort_values("trial_in_task"), 10)
    x = np.log([b.trial_in_task.mean() for b in bins])
    y = np.log(np.abs(np.array([b.amplitude.mean() for b in bins])) + 1e-12)
    rows.append({"task": task, "comp": comp, "subject": sub,
                 "slope": np.polyfit(x, y, 1)[0]})
rb = pd.DataFrame(rows)
print(rb.pivot_table(index="task", columns="comp", values="slope").round(3))
for task, g in rb.groupby("task"):
    p = g.pivot(index="subject", columns="comp", values="slope").dropna()
    if {"shared", "specific"} <= set(p.columns) and len(p) > 2:
        t, pv = sps.ttest_rel(p["shared"], p["specific"])
        print(f"  {task:5s} shared-minus-specific="
              f"{float((p['shared']-p['specific']).mean()):+.3f}  p={pv:.3f}")

print("\n== D3 H1b pattern-similarity transfer (exploratory; superseded by run_09)")
split = make_split()
aud, win = cfg["auditory_task"], cfg["evoked_window_s"]
sign_ch = cfg["ged"]["sign_channel"]
cos_obs, aud_pats = [], []
for sub in split["discovery"]:
    tasks = {t: load_task(cfg, ref, ica, sub, t) for t in cfg["tasks"]}
    Scov = {t: G.evoked_cov(dd["evoked"], dd["times"], win)
            for t, dd in tasks.items()}
    Rcov = {t: G.residual_cov(dd["resid_epochs"])[0]
            for t, dd in tasks.items()}
    S, R, evals, evecs = G.lopo_shared_filter(Scov, Rcov, aud, n_keep=1)
    _, a_lopo = G.fix_sign_and_norm(evecs[:, 0], S, ch, sign_ch)
    withins = G.within_paradigm_components(Scov[aud], Rcov[aud], n_keep=1)
    _, a_aud = G.fix_sign_and_norm(withins[:, 0], G.trace_norm(Scov[aud]),
                                   ch, sign_ch)
    cos_obs.append(G.cosine(a_lopo, a_aud))
    aud_pats.append(a_aud)
W = random_smooth_filters(ch, 1000)
null = np.mean([[G.cosine(w, p) for w in W] for p in aud_pats], axis=0)
obs = float(np.mean(cos_obs))
print(f"mean cosine(LOPO pattern, auditory own top pattern) = {obs:.3f}")
print(f"random-smooth null: mean={null.mean():.3f}  95th={np.percentile(null,95):.3f}"
      f"  percentile of observed = {100*(obs > null).mean():.1f}")
print("per-subject:", " ".join(f"{s}:{c:.2f}"
                               for s, c in zip(split['discovery'], cos_obs)))
