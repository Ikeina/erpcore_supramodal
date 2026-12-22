"""Regression-based overlap correction (rERP; prereg item 14).

Time-expanded design matrix over the epoch window, one regressor set per
event type, solved by ridge-regularized least squares on the continuous
data. For paradigms above the 1.5 s SOA threshold the same code runs with
conventional averaging for the agreement check (topographic cosine >= .95).
"""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import lsqr


def _design(events_samples_by_type, n_samples, lags):
    cols = []
    n_lags = len(lags)
    for t, samples in enumerate(events_samples_by_type):
        rows, colidx = [], []
        for s in samples:
            idx = s + lags
            ok = (idx >= 0) & (idx < n_samples)
            rows.append(idx[ok])
            colidx.append(np.nonzero(ok)[0] + t * n_lags)
        rows = np.concatenate(rows) if rows else np.array([], int)
        colidx = np.concatenate(colidx) if colidx else np.array([], int)
        cols.append((rows, colidx))
    r = np.concatenate([c[0] for c in cols])
    c = np.concatenate([c[1] for c in cols])
    data = np.ones(len(r))
    X = sp.csr_matrix((data, (r, c)),
                      shape=(n_samples, len(events_samples_by_type) * n_lags))
    return X


def rerp(data, events_df, sfreq, tmin, tmax, ridge=0.0):
    """data: (n_ch, n_samples). Returns dict type -> (n_ch, n_lags) rERP,
    plus lag times and the model prediction (for residuals)."""
    lags = np.arange(int(round(tmin * sfreq)), int(round(tmax * sfreq)) + 1)
    types = sorted(events_df["trial_type"].unique())
    ev_by_type = [events_df.loc[events_df.trial_type == t, "sample"].to_numpy()
                  for t in types]
    X = _design(ev_by_type, data.shape[1], lags)
    XtX = (X.T @ X).toarray()
    if ridge:
        XtX += ridge * np.eye(XtX.shape[0])
    XtY = X.T @ data.T                      # (n_betas, n_ch)
    beta = np.linalg.solve(XtX, XtY)        # (n_betas, n_ch)
    pred = (X @ beta).T                     # (n_ch, n_samples)
    out = {}
    n_lags = len(lags)
    for i, t in enumerate(types):
        out[t] = beta[i * n_lags:(i + 1) * n_lags, :].T   # (n_ch, n_lags)
    times = lags / sfreq
    return out, times, pred


def weighted_evoked(rerps, events_df):
    """Count-weighted average across event types -> (n_ch, n_lags)."""
    counts = events_df["trial_type"].value_counts()
    total = counts.sum()
    acc = None
    for t, b in rerps.items():
        w = counts.get(t, 0) / total
        acc = b * w if acc is None else acc + b * w
    return acc


def classic_evoked(data, events_df, sfreq, tmin, tmax, baseline=True):
    lags = np.arange(int(round(tmin * sfreq)), int(round(tmax * sfreq)) + 1)
    epochs = epoch_matrix(data, events_df["sample"].to_numpy(), lags)
    evk = np.nanmean(epochs, axis=0)
    if baseline:
        bl = lags < 0
        evk = evk - evk[:, bl].mean(axis=1, keepdims=True)
    return evk, lags / sfreq


def epoch_matrix(data, samples, lags):
    """(n_trials, n_ch, n_lags); trials exceeding bounds are NaN-padded."""
    n_ch, n_samples = data.shape
    out = np.full((len(samples), n_ch, len(lags)), np.nan)
    for i, s in enumerate(samples):
        idx = s + lags
        ok = (idx >= 0) & (idx < n_samples)
        out[i, :, ok] = data[:, idx[ok]].T
    return out


def residual_epochs(data, pred, events_df, sfreq, tmin, tmax):
    """Single-trial residuals (trial minus full overlap model) for R."""
    lags = np.arange(int(round(tmin * sfreq)), int(round(tmax * sfreq)) + 1)
    resid = data - pred
    return epoch_matrix(resid, events_df["sample"].to_numpy(), lags)
