"""A priori vertex template from montage geometry alone (prereg item 15).

Gaussian in 3D scalp distance from the Cz/CPz midpoint, defined on the
30-channel montage, unit norm. Never fitted to data.
"""
import numpy as np


def template_from_info(info, anchors=("Cz", "CPz"), sigma_m=0.045):
    pos, names = [], []
    for ch in info["chs"]:
        loc = ch["loc"][:3]
        if np.isfinite(loc).all() and np.linalg.norm(loc) > 0:
            pos.append(loc)
            names.append(ch["ch_name"])
    pos = np.asarray(pos)
    upper = [n.upper() for n in names]
    anchor_pos = np.mean([pos[upper.index(a.upper())] for a in anchors
                          if a.upper() in upper], axis=0)
    d = np.linalg.norm(pos - anchor_pos, axis=1)
    t = np.exp(-0.5 * (d / sigma_m) ** 2)
    t = t / np.linalg.norm(t)
    return t, names
