"""Confirmatory statistics (prereg item 17). Python implementations;
run_06_stats.R cross-checks the mixed models in lme4."""
import numpy as np
import pandas as pd
from scipy import stats as sps


def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    m = len(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def band(percentage, bands=(50, 20, 5)):
    hi, mid, lo = bands
    if percentage > hi:
        return ">50: largely survives"
    if percentage > mid:
        return "20-50: attenuated but substantial"
    if percentage > lo:
        return "5-20: materially reduced"
    return "<5: effectively abolished"


def bootstrap_ci(x, n_boot=5000, seed=20260901):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(n_boot, len(x)), replace=True).mean(axis=1)
    return float(x.mean()), tuple(np.percentile(means, [2.5, 97.5]))


def paired_test(a, b):
    """Paired t and Wilcoxon, dz with CI."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = ~np.isnan(a) & ~np.isnan(b)
    a, b = a[ok], b[ok]
    d = a - b
    t, p = sps.ttest_rel(a, b)
    try:
        w, pw = sps.wilcoxon(a, b)
    except ValueError:
        w, pw = np.nan, np.nan
    dz = d.mean() / d.std(ddof=1) if d.std(ddof=1) > 0 else np.nan
    return {"n": len(d), "t": float(t), "p_t": float(p),
            "p_wilcoxon": float(pw), "dz": float(dz),
            "mean_diff": float(d.mean())}


def percentile_vs_null(observed, null_values):
    null_values = np.asarray(null_values, float)
    return float(100.0 * (observed > null_values).mean())


def h2_descriptive(df_perc, soa_map):
    """Mixed model: percentage ~ log(SOA), subject random intercept,
    NO modality covariate (confounded; prereg pinned text)."""
    import statsmodels.formula.api as smf
    d = df_perc.copy()
    d["log_soa"] = np.log([soa_map[t] for t in d["task"]])
    m = smf.mixedlm("percentage ~ log_soa", d, groups=d["subject"]).fit(reml=True)
    ci = m.conf_int().loc["log_soa"]
    return {"slope": float(m.params["log_soa"]),
            "ci": (float(ci[0]), float(ci[1])),
            "p": float(m.pvalues["log_soa"])}


def _prep_amp(df_amp):
    d = df_amp.copy()
    d = d[np.isfinite(d["amplitude"]) & (d["trial_in_task"] > 0)]
    d["logamp"] = np.log(np.abs(d["amplitude"]) + 1e-12)
    d["logtrial"] = np.log(d["trial_in_task"])
    return d


def h3a_habituation(df_amp):
    """Habituation model, FINALIZED on the discovery set (item 16).

    Task enters with its own baseline, its own component-type offset and
    its own trial slope, so the component-type by trial interaction is
    identified within paradigm. The v0.1.1 pooled model omitted the task
    terms. Task differences in the shared to specific amplitude ratio
    then loaded onto the interaction (leakage demonstrated in
    run_08_discovery_diag.py D2: pooled interaction -0.168 at p~1e-144
    while every per-task model was null). Item 11 requires paradigm as an
    additional grouping term when paradigms are pooled. With six levels a
    random task effect is unstable, so task enters as fixed effects and
    the lme4 cross-check fits the random-task version. Random intercept
    and log-trial slope by subject; block as a variance component."""
    import statsmodels.formula.api as smf
    d = _prep_amp(df_amp)
    vc = {"block": "0 + C(block)"}
    formula = ("logamp ~ logtrial * comp_type + C(task) "
               "+ C(task):comp_type + C(task):logtrial")
    try:
        m = smf.mixedlm(formula, d, groups=d["subject"],
                        re_formula="~logtrial", vc_formula=vc).fit(reml=True)
    except Exception:
        m = smf.mixedlm(formula, d, groups=d["subject"]).fit(reml=True)
    key = [k for k in m.params.index
           if k.startswith("logtrial:comp_type")][0]
    return {"interaction": float(m.params[key]), "p": float(m.pvalues[key]),
            "term": key, "model": "task-adjusted (finalized, item 16)"}


def h3a_per_task(df_amp):
    """Per-task habituation models (reported alongside the pooled model;
    MMN, the only sub-second-SOA paradigm, is the fold of interest)."""
    import statsmodels.formula.api as smf
    d = _prep_amp(df_amp)
    out = {}
    for task, g in d.groupby("task"):
        try:
            m = smf.mixedlm("logamp ~ logtrial * comp_type", g,
                            groups=g["subject"]).fit(reml=True)
            key = [k for k in m.params.index
                   if k.startswith("logtrial:comp_type")][0]
            out[task] = {"interaction": float(m.params[key]),
                         "p": float(m.pvalues[key])}
        except Exception as e:
            out[task] = {"error": str(e)}
    return out


def h3a_recovery(df_amp):
    """Post-break (first 3) vs pre-break (last 10) amplitudes, paired over
    subjects, separately per comp_type; the comp_type difference is the test."""
    out = {}
    for comp, g in df_amp.groupby("comp_type"):
        per_sub = g.groupby(["subject"]).apply(
            lambda s: s.loc[s.post_break, "amplitude"].mean()
            - s.loc[s.pre_break_last10, "amplitude"].mean(),
            include_groups=False)
        out[comp] = per_sub
    aligned = pd.concat(out, axis=1).dropna()
    res = paired_test(aligned.iloc[:, 0], aligned.iloc[:, 1])
    res["columns"] = list(aligned.columns)
    return res


def h3b_corrected_cv(amp_post, amp_pre):
    """Noise-corrected CV: var_post - var_pre, demotion rule handled by caller."""
    v = np.var(amp_post, ddof=1) - np.var(amp_pre, ddof=1)
    if v <= 0:
        return np.nan
    return float(np.sqrt(v) / np.abs(np.mean(amp_post)))


def h3c_deviance(amps, labels, n_resample=100, seed=20260901):
    """Deviant vs standard shared-component variance contribution with
    standards subsampled to deviant count."""
    rng = np.random.default_rng(seed)
    amps = np.asarray(amps, float)
    labels = np.asarray(labels)
    dev = amps[labels == "deviant"]
    std = amps[labels == "standard"]
    if len(dev) == 0 or len(std) < len(dev):
        return np.nan, np.nan
    dev_pow = float(np.mean(dev ** 2))
    std_pows = [np.mean(rng.choice(std, size=len(dev), replace=False) ** 2)
                for _ in range(n_resample)]
    return dev_pow, float(np.mean(std_pows))
