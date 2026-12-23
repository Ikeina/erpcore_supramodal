"""Load the frozen analysis configuration."""
import os
from pathlib import Path

import yaml

PKG_DIR = Path(__file__).resolve().parent
REPO_DIR = PKG_DIR.parents[1]

ERP_CORE_CHANNELS = [
    "FP1", "F3", "F7", "FC3", "C3", "C5", "P3", "P7", "P9", "PO7",
    "PO3", "O1", "Oz", "Pz", "CPz", "FP2", "Fz", "F4", "F8", "FC4",
    "FCz", "Cz", "C4", "C6", "P4", "P8", "P10", "PO8", "PO4", "O2",
]


def load_config(path=None):
    path = Path(path or REPO_DIR / "config" / "config.yaml")
    with open(path) as f:
        cfg = yaml.safe_load(f)
    env_root = os.environ.get("ERPCORE_BIDS_ROOT")
    if env_root:
        cfg["bids_root"] = env_root
    cfg["deriv_root"] = str((REPO_DIR / cfg["deriv_root"]).resolve()
                            if not os.path.isabs(cfg["deriv_root"]) else cfg["deriv_root"])
    return cfg


def available_tasks(cfg, subject):
    """Tasks available for a subject after the published ERP CORE
    per-paradigm exclusion lists (prereg item 19, applied as-is).

    Source: <task>_Subject_Summary.xlsx shipped with each ERP CORE OSF
    component ('Raw Data and Scripts Only'); lists reproduce the final
    sample sizes of Kappenman et al. (2021), Table 1. A subject missing
    a paradigm contributes to LOPO only for the paradigms available
    (item 19)."""
    excl = cfg.get("published_exclusions") or {}
    sub = int(subject)
    return [t for t in cfg["tasks"]
            if sub not in [int(x) for x in (excl.get(t) or [])]]


def grid_cells(cfg):
    """The six robustness cells of item 14, as (reference, ica) tuples."""
    return [(ref, ica) for ref in cfg["references"] for ica in cfg["ica"]]


def cell_name(ref, ica):
    return f"ref-{ref}_ica-{'on' if ica else 'off'}"
