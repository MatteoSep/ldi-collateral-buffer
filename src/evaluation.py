"""Definitive evaluation framework, rebuilt on published definitions.

Nothing here is a home-made metric any more.

PROCYCLICALITY — Murphy, Vasios and Vause (2014), Financial Stability Paper 29,
section 2, verbatim definitions:
  * peak-to-trough measure: the range of the requirement over the observation
    period.
  * n-day procyclicality measure: "the largest increase in margin over an n-day
    period for a constant typical portfolio over a fixed observation period".
    They report n = 1, 5 and 30.  n = 5 is also TPR's recapitalisation window,
    so the literature metric and the regulatory horizon coincide here.
  * stressed variant: the same n-day measures computed only over periods when
    90-day volatility is at least one standard deviation above its average.
    MVV note the first two measures are strictly cyclicality, not
    procyclicality, because they do not isolate increases during stress.
  MVV also warn that margin ~ volatility x price, so rising prices alone raise
  margin, and suggest expressing calls as a percentage of asset value.  That
  caveat does not bite here: the buffer is denominated in basis points of yield,
  which is already normalised.

COVERAGE — the standard backtesting battery:
  * Kupiec (1995), FEDS 95-24: unconditional coverage LR test.
  * Christoffersen (1998), IER 39(4): independence and conditional coverage LR
    tests, from the two-state Markov chain of the hit sequence.
  * Engle and Manganelli (2004), JBES 22(4): dynamic quantile test.
  * plus a DQ variant conditioned on log volatility rather than on lagged hits,
    which is the economically relevant conditioning for a buffer rule and is
    what the tercile ratio measures non-parametrically.

REPORTING — ESMA, Consultation Paper ESMA91-372-1975 sections 47-51, three
dimensions: stability, conservativeness, over-collateralisation.  Rules are
compared at EQUAL MEAN BUFFER so that the over-collateralisation dimension is
held fixed and the other two can be read against each other.
"""
import numpy as np
import pandas as pd
from scipy import stats

from ldi_toolkit import H, BURN


# ------------------------------------------------- procyclicality (MVV 2014)

def vol90(series_bp_changes, window=90):
    """90-day volatility of daily changes, MVV's stress conditioning variable."""
    return pd.Series(series_bp_changes).rolling(window).std()


def procyclicality(B, d1_bp, ns=(1, 5, 30), stress_k=1.0):
    """MVV (2014) measures.  B is the daily required buffer in bp.

    Returns the peak-to-trough measure, the n-day measures, and the n-day
    measures restricted to stressed periods (90-day vol >= mean + k sd).
    """
    b = pd.Series(np.asarray(B, float))
    # positional alignment: B and d1_bp are the SAME daily index, but B may
    # arrive as a bare array.  Reindexing a RangeIndex onto a DatetimeIndex
    # silently produces all-NaN, which is how the stress mask came back empty.
    d1a = np.asarray(d1_bp, float)
    assert len(d1a) == len(b), f"misaligned: {len(d1a)} vs {len(b)}"
    v90 = vol90(d1a)
    thr = v90.mean() + stress_k * v90.std()
    stressed = (v90 >= thr).values
    out = {"peak_trough": float(b.max() / b.min()),
           "p95_p05": float(np.percentile(b, 95) / np.percentile(b, 5)),
           "stress_days": int(np.nansum(stressed)),
           "stress_share_%": float(np.nanmean(stressed) * 100)}
    for n in ns:
        inc = b.diff(n)
        out[f"pc{n}d"] = float(inc.max())
        m = np.zeros(len(b), bool)
        idx = np.where(stressed)[0]
        m[idx] = True
        out[f"pc{n}d_stress"] = float(inc[m].max()) if m.any() else np.nan
    return out


# ------------------------------------------------------ coverage backtests

def _lr_uc(x, n, p):
    """Kupiec (1995) unconditional coverage likelihood ratio."""
    if x == 0:
        return -2 * (n * np.log(1 - p))
    ph = x / n
    ll0 = (n - x) * np.log(1 - p) + x * np.log(p)
    ll1 = (n - x) * np.log(1 - ph) + x * np.log(ph)
    return -2 * (ll0 - ll1)


def christoffersen(hits, p):
    """Kupiec UC, Christoffersen independence and conditional coverage."""
    h = np.asarray(hits, int)
    n, x = len(h), int(h.sum())
    lr_uc = _lr_uc(x, n, p)
    n00 = int(np.sum((h[:-1] == 0) & (h[1:] == 0)))
    n01 = int(np.sum((h[:-1] == 0) & (h[1:] == 1)))
    n10 = int(np.sum((h[:-1] == 1) & (h[1:] == 0)))
    n11 = int(np.sum((h[:-1] == 1) & (h[1:] == 1)))
    p01 = n01 / (n00 + n01) if (n00 + n01) else 0.0
    p11 = n11 / (n10 + n11) if (n10 + n11) else 0.0
    p_ = (n01 + n11) / (n00 + n01 + n10 + n11)

    def _ll(a, b, q):
        if q <= 0 or q >= 1:
            return 0.0
        return a * np.log(1 - q) + b * np.log(q)
    ll_ind = _ll(n00, n01, p01) + _ll(n10, n11, p11)
    ll_0 = _ll(n00 + n10, n01 + n11, p_)
    lr_ind = -2 * (ll_0 - ll_ind)
    lr_cc = lr_uc + lr_ind
    return dict(n=n, x=x, rate=x / n * 100,
                LR_uc=lr_uc, p_uc=1 - stats.chi2.cdf(lr_uc, 1),
                LR_ind=lr_ind, p_ind=1 - stats.chi2.cdf(lr_ind, 1),
                LR_cc=lr_cc, p_cc=1 - stats.chi2.cdf(lr_cc, 2))


def dq_test(hits, B, p, lags=4, extra=None):
    """Engle and Manganelli (2004) out-of-sample dynamic quantile test.

    DQ = Hit' X (X'X)^-1 X' Hit / (p(1-p)) ~ chi2(k), Hit = I - p.
    Regressors: constant, `lags` lagged hits, the current requirement, and any
    `extra` columns (used here for log volatility).
    """
    h = np.asarray(hits, float)
    hit = h - p
    n = len(h)
    cols = [np.ones(n)]
    for L in range(1, lags + 1):
        z = np.zeros(n)
        z[L:] = hit[:-L]
        cols.append(z)
    cols.append(np.asarray(B, float))
    if extra is not None:
        for e in np.atleast_2d(np.asarray(extra, float).T):
            cols.append(e)
    X = np.column_stack(cols)
    k = X.shape[1]
    XtX = X.T @ X
    try:
        stat = float(hit @ X @ np.linalg.solve(XtX, X.T @ hit) / (p * (1 - p)))
    except np.linalg.LinAlgError:
        return dict(DQ=np.nan, df=k, p_DQ=np.nan)
    return dict(DQ=stat, df=k, p_DQ=1 - stats.chi2.cdf(stat, k))


def coverage_logit(hits, logvol):
    """Logit of the hit indicator on log volatility.  beta = 0 is correct
    conditional coverage; always defined, unlike the tercile ratio."""
    y = np.asarray(hits, float)
    X = np.column_stack([np.ones_like(logvol), logvol])
    beta = np.zeros(2)
    for _ in range(200):
        pr = 1 / (1 + np.exp(-X @ beta))
        W = pr * (1 - pr)
        try:
            step = np.linalg.solve(X.T @ (X * W[:, None]), X.T @ (y - pr))
        except np.linalg.LinAlgError:
            break
        beta += step
        if np.max(np.abs(step)) < 1e-10:
            break
    pr = 1 / (1 + np.exp(-X @ beta))
    W = pr * (1 - pr)
    se = np.sqrt(np.diag(np.linalg.pinv(X.T @ (X * W[:, None]))))
    return dict(beta=float(beta[1]), se=float(se[1]),
                z=float(beta[1] / se[1]) if se[1] > 0 else np.nan)


def terciles(hits, vol):
    t1, t2 = np.percentile(vol, [33.3, 66.7])
    lo, hi = hits[vol <= t1], hits[vol >= t2]
    return dict(rate_lo=float(lo.mean() * 100), rate_hi=float(hi.mean() * 100),
                n_lo=int(lo.sum()), n_hi=int(hi.sum()),
                ratio=float(hi.mean() / lo.mean()) if lo.mean() > 0 else np.inf)


# --------------------------------------------------------------- reporting

def assess(name, B_daily, comp, alpha, d1_bp, h=H):
    """Full ESMA-style assessment of one rule.  B_daily in bp, daily series;
    breaches evaluated on non-overlapping h-day windows."""
    p = 1 - alpha / 100.0
    b = np.asarray(B_daily)[::h]
    f = comp["fwd"].values[::h]
    v = comp["vol"].values[::h]
    hits = (f > b).astype(int)
    r = {"rule": name, "mean_buf": float(np.mean(B_daily))}
    r.update(christoffersen(hits, p))
    r.update(dq_test(hits, b, p))
    r.update({"DQ_vol": dq_test(hits, b, p, extra=np.log(v))["DQ"]})
    r.update({f"tc_{k}": val for k, val in terciles(hits, v).items()})
    lg = coverage_logit(hits, np.log(v))
    r.update({"beta": lg["beta"], "z_beta": lg["z"]})
    r.update(procyclicality(B_daily, d1_bp))
    return r
