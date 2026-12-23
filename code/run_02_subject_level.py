#!/usr/bin/env python
"""Subject-level preprocessing + evoked estimation for one (subject, cell).

Talapas: one array task per (subject x cell); see slurm/02_subject_level.sbatch.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from erpcore_supramodal.config import (load_config, grid_cells,        # noqa: E402
                                       available_tasks)
from erpcore_supramodal.pipeline import process_subject_task           # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subject", required=True)
    ap.add_argument("--cell-index", type=int, required=True)
    ap.add_argument("--config", default=None)
    ap.add_argument("--tasks", nargs="*", default=None)
    ap.add_argument("--no-continuous", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    ref, ica = grid_cells(cfg)[args.cell_index]
    tasks = args.tasks or available_tasks(cfg, args.subject)
    for task in tasks:
        out = process_subject_task(cfg, args.subject, task, ref, ica,
                                   save_continuous=not args.no_continuous)
        print(f"sub-{args.subject} task-{task} {ref}/ica={ica} -> {out}")


if __name__ == "__main__":
    main()
