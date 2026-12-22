"""Synthetic BIDS dataset for smoke tests. Never a stand-in for ERP CORE;
exists so code paths can be exercised without touching real subjects
(firewall: prereg item 16)."""
from pathlib import Path

import mne
import numpy as np
from mne_bids import BIDSPath, write_raw_bids

from .config import ERP_CORE_CHANNELS
from .vertex_template import template_from_info

SIM_TASKS = {"MMN": {"soa": 0.6, "deviant_p": 0.2},
             "N170": {"soa": 1.5, "deviant_p": 0.0},
             "P3": {"soa": 1.5, "deviant_p": 0.2}}


def _info(sfreq=125.0):
    rename = {"FP1": "Fp1", "FP2": "Fp2"}
    names = [rename.get(c, c) for c in ERP_CORE_CHANNELS]
    info = mne.create_info(names, sfreq, "eeg")
    info.set_montage(mne.channels.make_standard_montage("standard_1005"),
                     match_case=False)
    return info


def _biphasic(times, t1=0.11, t2=0.22, w=0.04):
    return (-np.exp(-0.5 * ((times - t1) / w) ** 2)
            + 1.2 * np.exp(-0.5 * ((times - t2) / (1.4 * w)) ** 2))


def simulate_dataset(root, n_subjects=4, n_trials=60, seed=7):
    root = Path(root)
    rng = np.random.default_rng(seed)
    info = _info()
    sf = info["sfreq"]
    vertex, names = template_from_info(info)
    spec_topo = np.zeros(len(names))
    spec_topo[[names.index(n) for n in ("PO8", "PO7")]] = 1.0
    spec_topo /= np.linalg.norm(spec_topo)
    kern_t = np.arange(0, 0.5, 1 / sf)
    vker = _biphasic(kern_t)
    sker = -np.exp(-0.5 * ((kern_t - 0.17) / 0.03) ** 2)

    for si in range(1, n_subjects + 1):
        sub = f"{si:03d}"
        for task, pars in SIM_TASKS.items():
            soa = pars["soa"]
            n_samp = int((n_trials * soa + 20) * sf)
            data = rng.normal(0, 2e-6, (len(names), n_samp))
            onsets, descs = [], []
            t = 5.0
            for k in range(n_trials):
                if k == n_trials // 2:
                    t += 8.0          # block break
                is_dev = rng.random() < pars["deviant_p"]
                desc = "stimulus/deviant" if is_dev else "stimulus/standard"
                s = int(t * sf)
                hab = 0.4 + 0.6 * np.exp(-k / 10.0)
                amp_v = 6e-6 * hab * (1.6 if is_dev else 1.0)
                amp_s = 4e-6 * (1.0 if task != "MMN" else 0.5)
                seg = slice(s, s + len(vker))
                if seg.stop < n_samp:
                    data[:, seg] += np.outer(vertex, vker) * amp_v
                    data[:, seg] += np.outer(spec_topo, sker) * amp_s
                onsets.append(t)
                descs.append(desc)
                t += soa + rng.uniform(-0.05, 0.05)
            raw = mne.io.RawArray(data, info.copy(), verbose="ERROR")
            raw.set_annotations(mne.Annotations(onsets, [0.1] * len(onsets),
                                                descs))
            bp = BIDSPath(root=root, subject=sub, task=task,
                          datatype="eeg", suffix="eeg")
            write_raw_bids(raw, bp, format="BrainVision", allow_preload=True,
                           overwrite=True, verbose="ERROR")
    return root
