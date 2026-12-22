"""Cross-paradigm GED, LOPO evaluation, rank, cosine (prereg item 15)."""
import numpy as np
import scipy.linalg
from sklearn.covariance import LedoitWolf


def evoked_cov(evoked, times, window):
    sel = (times >= window[0]) & (times <= window[1])
    E = evoked[:, sel]
    E = E - E.mean(axis=1, keepdims=True)
    return (E @ E.T) / E.shape[1]


def trace_norm(C):
    return C / np.trace(C)


def residual_cov(resid_epochs):
    """Ledoit-Wolf shrunk covariance of residual single-trial activity."""
    n_tr, n_ch, n_t = resid_epochs.shape
    X = np.transpose(resid_epochs, (0, 2, 1)).reshape(-1, n_ch)
    X = X[~np.isnan(X).any(axis=1)]
    lw = LedoitWolf().fit(X)
    return lw.covariance_, lw.shrinkage_


def ged(S, R, n_keep=15):
    """Generalized eigendecomposition S w = lambda R w, descending."""
    evals, evecs = scipy.linalg.eigh(S, R)
    order = np.argsort(evals)[::-1]
    evals, evecs = evals[order], evecs[:, order]
    return evals[:n_keep], evecs[:, :n_keep]


def fix_sign_and_norm(w, S, ch_names, sign_channel="Cz"):
    """Unit-norm filter; pattern (S w) positive at the sign channel."""
    w = w / np.linalg.norm(w)
    a = S @ w
    i = [c.upper() for c in ch_names].index(sign_channel.upper())
    if a[i] < 0:
        w, a = -w, -a
    return w, a / np.linalg.norm(a)


def explained_variance(evoked, times, window, w):
    """Percent evoked variance of the window captured by rank-1
    reconstruction along filter w."""
    sel = (times >= window[0]) & (times <= window[1])
    E = evoked[:, sel]
    E = E - E.mean(axis=1, keepdims=True)
    y = w @ E
    denom = float(y @ y)
    if denom <= 0:
        return 0.0
    a = (E @ y) / denom
    recon = np.outer(a, y)
    ss_tot = float((E ** 2).sum())
    ss_res = float(((E - recon) ** 2).sum())
    return 100.0 * max(0.0, 1.0 - ss_res / ss_tot)


def lopo_shared_filter(task_covs_S, task_covs_R, holdout, n_keep=15):
    """Train on all tasks but `holdout`. task_covs_S: dict task -> evoked cov
    (trace-normalized before averaging); task_covs_R: dict task -> residual cov."""
    train = [t for t in task_covs_S if t != holdout]
    S = np.mean([trace_norm(task_covs_S[t]) for t in train], axis=0)
    R = np.mean([task_covs_R[t] for t in train], axis=0)
    evals, evecs = ged(S, R, n_keep=n_keep)
    return S, R, evals, evecs


def within_paradigm_components(S_task, R_task, n_keep=15):
    _, evecs = ged(trace_norm(S_task), R_task, n_keep=n_keep)
    return evecs


def rank_of_shared(ev_shared, ev_withins):
    """Rank (1 = best) of the shared filter's explained variance among the
    within-paradigm components' explained variances."""
    return int(1 + np.sum(np.asarray(ev_withins) > ev_shared))


def cosine(a, b):
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    return float(abs(a @ b))


def project_single_trials(epochs, w, times, amp_window, baseline=(None, 0.0)):
    """Single-trial component amplitudes: mean of w-projected epoch in the
    amplitude window, baseline-corrected."""
    y = np.einsum("c,tcs->ts", w, np.nan_to_num(epochs))
    bl = (times < (baseline[1] if baseline[1] is not None else 0.0))
    y = y - y[:, bl].mean(axis=1, keepdims=True)
    sel = (times >= amp_window[0]) & (times <= amp_window[1])
    return y[:, sel].mean(axis=1)
