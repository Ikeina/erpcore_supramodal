"""Probabilistic-ICA convergence analysis (prereg item 15; Liang et al. 2010).

Concatenate the six paradigm-average (deconvolved) ERPs per subject,
estimate dimensionality by PCA with Minka's MLE (the probabilistic-ICA
constraint), run ICA in that subspace, and classify components with the
Liang Z-score procedure (noise < 1.5; dependence ratio 3.5).
"""
import numpy as np
from sklearn.decomposition import PCA, FastICA


def pica_decompose(evokeds, random_state=20260901):
    """evokeds: dict task -> (n_ch, n_t). Returns mixing (n_ch, k),
    sources dict task -> (k, n_t)."""
    tasks = sorted(evokeds)
    X = np.concatenate([evokeds[t] for t in tasks], axis=1)   # ch x time
    pca = PCA(n_components="mle", svd_solver="full").fit(X.T)
    k = max(2, pca.n_components_)
    ica = FastICA(n_components=k, random_state=random_state,
                  whiten="unit-variance", max_iter=2000)
    S = ica.fit_transform(X.T).T                              # k x time
    A = ica.mixing_                                           # ch x k
    bounds = np.cumsum([0] + [evokeds[t].shape[1] for t in tasks])
    sources = {t: S[:, bounds[i]:bounds[i + 1]] for i, t in enumerate(tasks)}
    return A, sources, tasks


def liang_classify(sources, prestim_sd, noise_z=1.5, ratio=3.5):
    """Z of each component's power per task against its pre-stimulus SD;
    classify as noise / task-dependent / task-independent.

    prestim_sd: dict task -> (k,) SD of the component time course in the
    pre-stimulus segment (the concatenated baseline periods).
    """
    tasks = sorted(sources)
    k = next(iter(sources.values())).shape[0]
    Z = np.zeros((k, len(tasks)))
    for j, t in enumerate(tasks):
        power = np.sqrt((sources[t] ** 2).mean(axis=1))
        Z[:, j] = power / np.maximum(prestim_sd[t], 1e-12)
    labels = []
    for i in range(k):
        z = Z[i]
        if z.max() < noise_z:
            labels.append("noise")
            continue
        top = z.max()
        others = np.sort(z)[:-1]
        if (others.max() > 0) and (top / np.maximum(others.max(), 1e-12) > ratio):
            labels.append("task-dependent")
        else:
            labels.append("task-independent")
    return labels, Z
