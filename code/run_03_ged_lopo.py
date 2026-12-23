#!/usr/bin/env python
"""Cross-paradigm GED with LOPO for one cell: percentages, ranks, cosines,
single-trial amplitudes, per-subject full filters (prereg item 15)."""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from erpcore_supramodal.config import (load_config, grid_cells, cell_name,  # noqa: E402
                                       available_tasks)
from erpcore_supramodal import ged as G                                    # noqa: E402
from erpcore_supramodal.pipeline import load_task, cell_dir                # noqa: E402
from erpcore_supramodal.vertex_template import template_from_info          # noqa: E402
import mne                                                                 # noqa: E402


def template_for(ch_names, cfg, reference):
    """A priori template, expressed in the cell's reference space: the GED
    patterns are referenced, so the comparison pattern must be too."""
    info = mne.create_info(ch_names, 1000.0, "eeg")
    info.set_montage(mne.channels.make_standard_montage("standard_1005"),
                     match_case=False)
    t, names = template_from_info(info, cfg["vertex_template"]["anchors"],
                                  cfg["vertex_template"]["sigma_m"])
    order = [names.index(c) for c in ch_names if c in names]
    t = t[order]
    up = [c.upper() for c in ch_names]
    if reference == "P9P10":
        t = t - 0.5 * (t[up.index("P9")] + t[up.index("P10")])
    elif reference == "average":
        t = t - t.mean()
    # REST: patterns approximate reference-free potentials; keep raw template
    return t / np.linalg.norm(t)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell-index", type=int, required=True)
    ap.add_argument("--subjects", nargs="*", required=True)
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    ref, ica = grid_cells(cfg)[args.cell_index]
    win = cfg["evoked_window_s"]
    ampwin = cfg["amplitude_window_s"]
    nkeep = cfg["ged"]["n_within_components"]
    sign_ch = cfg["ged"]["sign_channel"]

    rows, amp_rows, filt_w, filt_a, subs_ok = [], [], [], [], []
    template = None
    prewin = cfg["h3b"]["prestim_window_s"]
    prebl = (None, cfg["h3b"]["prestim_baseline_end_s"])
    for sub in args.subjects:
        avail = available_tasks(cfg, sub)   # item 19 published exclusions
        try:
            tasks = {t: load_task(cfg, ref, ica, sub, t) for t in avail}
        except FileNotFoundError as e:
            print(f"skip sub-{sub}: {e}")
            continue
        ch_names = tasks[avail[0]]["ch_names"]
        if template is None:
            template = template_for(ch_names, cfg, ref)
        Scov = {t: G.evoked_cov(d["evoked"], d["times"], win)
                for t, d in tasks.items()}
        Rcov = {t: G.residual_cov(d["resid_epochs"])[0]
                for t, d in tasks.items()}

        # full filter (all available tasks) for group export / companions
        Sf = np.mean([G.trace_norm(Scov[t]) for t in avail], axis=0)
        Rf = np.mean([Rcov[t] for t in avail], axis=0)
        _, vf = G.ged(Sf, Rf, n_keep=1)
        wf, af = G.fix_sign_and_norm(vf[:, 0], Sf, ch_names, sign_ch)
        filt_w.append(wf)
        filt_a.append(af)
        subs_ok.append(sub)

        for hold in avail:
            S, R, evals, evecs = G.lopo_shared_filter(Scov, Rcov, hold,
                                                      n_keep=nkeep)
            w, a = G.fix_sign_and_norm(evecs[:, 0], S, ch_names, sign_ch)
            d = tasks[hold]
            ev_shared = G.explained_variance(d["evoked"], d["times"], win, w)
            withins = G.within_paradigm_components(Scov[hold], Rcov[hold],
                                                   n_keep=nkeep)
            ev_w = [G.explained_variance(d["evoked"], d["times"], win,
                                         withins[:, k] / np.linalg.norm(withins[:, k]))
                    for k in range(withins.shape[1])]
            rows.append({"subject": sub, "task": hold,
                         "percentage": ev_shared,
                         "specific_percentage": float(np.max(ev_w)),
                         "rank": G.rank_of_shared(ev_shared, ev_w),
                         "cosine_template": G.cosine(a, template)})

            amps_sh = G.project_single_trials(d["epochs"], w, d["times"], ampwin)
            k_spec = int(np.argmax(ev_w))
            w_spec = withins[:, k_spec] / np.linalg.norm(withins[:, k_spec])
            amps_sp = G.project_single_trials(d["epochs"], w_spec, d["times"],
                                              ampwin)
            # H3b noise terms [DISCOVERY-FINAL]: (i) pre-stimulus amplitudes,
            # structure-identical (baseline then window mean) in the 200 ms
            # available: baseline -0.2..-0.1, window -0.1..0. Differencing
            # adjacent 100 ms means attenuates slow noise, so this UNDER-
            # corrects (see config.yaml bias note). (ii) labeled exploratory:
            # same post-stimulus computation on residual epochs (data minus
            # modeled evoked), the more complete noise estimate.
            pre_sh = G.project_single_trials(d["epochs"], w, d["times"],
                                             prewin, baseline=prebl)
            pre_sp = G.project_single_trials(d["epochs"], w_spec, d["times"],
                                             prewin, baseline=prebl)
            res_sh = G.project_single_trials(d["resid_epochs"], w, d["times"],
                                             ampwin)
            res_sp = G.project_single_trials(d["resid_epochs"], w_spec,
                                             d["times"], ampwin)
            ev = d["events"].reset_index(drop=True)
            for comp, amps, pre, res in (("shared", amps_sh, pre_sh, res_sh),
                                         ("specific", amps_sp, pre_sp, res_sp)):
                for i in range(len(ev)):
                    amp_rows.append({
                        "subject": sub, "task": hold, "comp_type": comp,
                        "amplitude": float(amps[i]),
                        "amplitude_prestim": float(pre[i]),
                        "amplitude_resid": float(res[i]),
                        "trial_in_task": int(ev.loc[i, "trial_in_task"]),
                        "block": int(ev.loc[i, "block"]),
                        "post_break": bool(ev.loc[i, "post_break"]),
                        "pre_break_last10": bool(ev.loc[i, "pre_break_last10"]),
                        "local_isi_s": float(ev.loc[i, "local_isi_s"])
                        if pd.notna(ev.loc[i, "local_isi_s"]) else np.nan,
                        "trial_type": str(ev.loc[i, "trial_type"])})

    out = cell_dir(cfg, ref, ica)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "percentages.csv", index=False)
    pd.DataFrame(amp_rows).to_csv(out / "amplitudes.csv", index=False)
    np.savez(out / "subject_filters.npz", subjects=np.array(subs_ok),
             weights=np.array(filt_w), patterns=np.array(filt_a),
             ch_names=np.array(ch_names), reference=ref, ica=ica,
             template=template)
    print(f"wrote {out}/percentages.csv ({len(rows)} rows), amplitudes.csv "
          f"({len(amp_rows)} rows), subject_filters.npz "
          f"[{cell_name(ref, ica)}]")


if __name__ == "__main__":
    main()
