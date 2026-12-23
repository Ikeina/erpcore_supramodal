#!/usr/bin/env python
"""End-to-end smoke test on SYNTHETIC data (no ERP CORE subject is touched;
prereg firewall, item 16). Exercises: simulate -> subject-level (2 cells) ->
GED/LOPO -> surrogates (small n) -> P-ICA -> stats -> reliability/export.

Run:  python code/smoke_test.py
Pass criteria printed at the end; the simulated ground truth has a vertex
component shared across tasks, so the shared EV should beat the surrogate
null and the recovered pattern should correlate with the template.
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from erpcore_supramodal.simulate import simulate_dataset, SIM_TASKS   # noqa: E402


def run(cmd):
    print("+", " ".join(map(str, cmd)))
    subprocess.run(list(map(str, cmd)), check=True)


def main():
    tmp = Path(tempfile.mkdtemp(prefix="erpcore_smoke_"))
    bids = simulate_dataset(tmp / "bids", n_subjects=4, n_trials=60)
    print("simulated:", bids)

    base = yaml.safe_load(open(HERE.parent / "config" / "config.yaml"))
    base.update({
        "bids_root": str(bids),
        "deriv_root": str(tmp / "derivatives"),
        "tasks": list(SIM_TASKS),
        "auditory_task": "MMN",
        "soa_s": {t: SIM_TASKS[t]["soa"] for t in SIM_TASKS},
        "deconvolve_tasks": ["MMN"],
        "references": ["P9P10", "average"],   # REST skipped for speed
        "published_exclusions": {},           # item 19 lists: real data only
    })
    base["ged"]["n_within_components"] = 8
    base["stats"]["n_bootstrap"] = 500
    base["stats"]["h3c_resamples"] = 20
    cfgp = tmp / "config.yaml"
    yaml.safe_dump(base, open(cfgp, "w"))

    subs = ["001", "002", "003", "004"]
    py = sys.executable
    for cell in (0, 3):                      # P9P10+ica, average-ica
        for s in subs:
            run([py, HERE / "run_02_subject_level.py", "--subject", s,
                 "--cell-index", cell, "--config", cfgp])
        run([py, HERE / "run_03_ged_lopo.py", "--cell-index", cell,
             "--subjects", *subs, "--config", cfgp])
        for s in subs:
            run([py, HERE / "run_04_surrogates.py", "--subject", s,
                 "--cell-index", cell, "--start", 0, "--n", 12,
                 "--config", cfgp])
        run([py, HERE / "run_05_pica.py", "--cell-index", cell,
             "--subjects", *subs, "--config", cfgp])
        run([py, HERE / "run_06_stats.py", "--cell-index", cell,
             "--set", "all", "--config", cfgp])
        run([py, HERE / "run_09_h1b_pattern.py", "--cell-index", cell,
             "--set", "all", "--config", cfgp])
        run([py, HERE / "run_07_reliability_filter.py", "--cell-index", cell,
             "--config", cfgp])

    # assertions on cell 0
    from erpcore_supramodal.config import load_config, grid_cells, cell_name
    cfg = load_config(cfgp)
    ref, ica = grid_cells(cfg)[0]
    cdir = Path(cfg["deriv_root"]) / cell_name(ref, ica)
    import pandas as pd
    perc = pd.read_csv(cdir / "percentages.csv")
    rep = json.load(open(cdir / "stats_all.json"))
    mean_ev = perc.percentage.mean()
    mean_cos = perc.cosine_template.mean()
    surr_mean = np.mean([rep["H1a"][t].get("surrogate_null_mean", np.nan)
                         for t in rep["H1a"]])
    print("\n==== SMOKE SUMMARY ====")
    print(f"mean shared EV {mean_ev:.1f}% | mean cosine to template "
          f"{mean_cos:.2f} | surrogate null mean {surr_mean:.1f}%")
    assert mean_ev > 20, "shared component should dominate simulated data"
    assert mean_cos > 0.7, "recovered pattern should match vertex template"
    assert mean_ev > surr_mean + 5, "real EV should exceed surrogate null"
    assert (cdir / "split_half.csv").exists()
    assert list(cdir.glob("group_filter_*npz")), "filter artifact missing"
    print("SMOKE TEST PASSED")


if __name__ == "__main__":
    main()
