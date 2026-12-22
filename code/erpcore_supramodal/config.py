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


def grid_cells(cfg):
    """The six robustness cells of item 14, as (reference, ica) tuples."""
    return [(ref, ica) for ref in cfg["references"] for ica in cfg["ica"]]


def cell_name(ref, ica):
    return f"ref-{ref}_ica-{'on' if ica else 'off'}"
