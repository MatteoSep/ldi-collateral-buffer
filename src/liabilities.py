"""Liability engine for the UK DB universe, anchored to Purple Book 2025.

WHAT THIS IS.  Not a demographic model.  It is the minimal cash-flow profile
consistent with the official anchors below, used to convert a hedge ratio into
a required hedge PV01 and to locate that PV01 on the curve.  Mortality is not
modelled; the survival kernel is a shape device whose parameters are calibrated
or scanned, never asserted.

OFFICIAL ANCHORS (Purple Book 2025, all as at 31 March 2025)
  A1  Figure 4.1   s179 liabilities GBP 854.2bn, assets GBP 1,068.1bn.
  A2  Figure 4.15  share of s179 liabilities by member status:
                   active 10%, deferred 31%, pensioner 59%.
  A3  Figure 5.10  a 0.1pp move in NOMINAL gilt yields alone moves s179
                   liabilities by GBP 9.1bn; in REAL yields alone by 1.7bn.
                   => total 10.8bn per 0.1pp  => D_mod 12.64
                   => real share of liability PV01 = 1.7/10.8 = 15.74%
  A4  Figure 5.9   a +0.3pp parallel move (the only point the PPF states was
                   accurately calculated; the rest of the row is pro-rated)
                   changes liabilities by -3.7%.  USED AS VALIDATION, NOT FIT.
  A5  p.19 text    s179 (A11) discount margins over gilt yields: +0.4% pa for
                   pensioner liabilities, +0.0% pa for deferred liabilities.

CONVENTIONS
  * BoE GLC spot rates are annualised continuously compounded (verified, see
    ldi_toolkit docstring).  A parallel shift of the cc zero curve is what
    "0.1pp movement in gilt yields" is taken to mean.  The PPF does not state
    a compounding convention; mapping a quoted semi-annual gilt yield shift to
    a cc zero shift would raise the implied duration by roughly 2%, which is
    inside the rounding band of the published figures themselves and is
    reported as part of the duration band rather than resolved.
  * Real leg = cash flow expressed in today's money, discounted on the real
    curve.  A share pi of every cash flow is treated as real.  pi is an
    EFFECTIVE linkage calibrated to A3, not a benefit-structure assumption:
    capped LPI increases respond to inflation by less than one for one, and
    pre-1997 accrual not at all (the PPF's own explanation of A3).
  * Beyond the 40-year end of the published curve the instantaneous forward is
    held flat at its 40-year value (exact under cc).  Holding the spot flat
    instead is available as a sensitivity.
  * Real curve starts at 2.5 years; below that the 2.5-year real spot is held
    flat.
"""
import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq

from ldi_toolkit import read_boe_sheet
from paths import DATA

PB = dict(
    L=854.2, A=1068.1,                     # A1, GBP bn
    w={"pensioner": 0.59, "deferred": 0.31, "active": 0.10},   # A2
    dL_nom=9.1, dL_real=1.7,               # A3, GBP bn per 0.1pp
    pct_30bp=-3.7,                         # A4, per cent
    margin={"pensioner": 0.0040, "deferred": 0.0000, "active": 0.0000},  # A5
)
PB["D_target"] = (PB["dL_nom"] + PB["dL_real"]) / PB["L"] / 0.001
PB["real_share_target"] = PB["dL_real"] / (PB["dL_nom"] + PB["dL_real"])

FILES = {"nominal": DATA + "/GLC_Nominal_daily_data_2025_to_present.xlsx",
         "real": DATA + "/GLC_Real_daily_data_2025_to_present.xlsx"}


# --------------------------------------------------------------- curves

class Curve:
    """Continuously compounded zero curve with declared extrapolation."""

    def __init__(self, mats, rates, f_end, long_rule="forward_flat"):
        m = np.isfinite(rates)
        self.t = np.asarray(mats, float)[m]
        self.y = np.asarray(rates, float)[m]
        self.f_end = float(f_end)
        self.long_rule = long_rule
        self._cs = CubicSpline(self.t, self.y, extrapolate=False)

    def __call__(self, t):
        t = np.atleast_1d(np.asarray(t, float))
        out = self._cs(t)
        lo, hi = self.t[0], self.t[-1]
        out = np.where(t < lo, self.y[0], out)                     # flat short end
        if self.long_rule == "forward_flat":
            far = (self.y[-1] * hi + self.f_end * (t - hi)) / t     # exact under cc
        else:
            far = np.full_like(t, self.y[-1])
        return np.where(t > hi, far, out)

    def df(self, t, margin=0.0):
        t = np.atleast_1d(np.asarray(t, float))
        return np.exp(-(self(t) + margin) * t)


def load_curves(date="2025-03-31", long_rule="forward_flat"):
    d = pd.Timestamp(date)
    out = {}
    for kind, path in FILES.items():
        spot = read_boe_sheet(path, "4. spot curve").loc[d].dropna() / 100.0
        fwd = read_boe_sheet(path, "2. fwd curve").loc[d].dropna() / 100.0
        out[kind] = Curve(np.array(spot.index, float), spot.values,
                          fwd.values[-1], long_rule)
    return out


# ------------------------------------------------------- cash-flow profile

def kernel(t, d, lam, kappa):
    """Weibull run-off after a deferral of d years, in run-off (closed) form.

    s179 is a wind-up measure, so no future accrual: every cohort is a closed
    stream of payments starting at d and running off.  kappa > 1 gives the
    rectangular-ish shape of a human survival curve; kappa = 1 would be the
    unrealistic constant-force-of-mortality case.
    """
    u = np.maximum(t - d, 0.0)
    g = np.exp(-(u / lam) ** kappa)
    return np.where(t > d, g, 0.0)


def profile(lam, kappa, d_def, d_act, tmax=100.0):
    t = np.arange(0.5, tmax, 1.0)
    return t, {"pensioner": kernel(t, 0.0, lam, kappa),
               "deferred": kernel(t, d_def, lam, kappa),
               "active": kernel(t, d_act, lam, kappa)}


# ------------------------------------------------------------- pricing

def price(t, g, curves, pi, scale_to=PB["L"]):
    """PV, PV01 by curve, duration, convexity, cohort scaling to A1 and A2."""
    res = {"legs": {}}
    pv_c = {}
    for c, gc in g.items():
        m = PB["margin"][c]
        dn, dr = curves["nominal"].df(t, m), curves["real"].df(t, m)
        pn, pr = (1 - pi) * gc @ dn, pi * gc @ dr
        pv_c[c] = pn + pr
        res["legs"][c] = dict(gc=gc, dn=dn, dr=dr, unit_nom=pn, unit_real=pr)

    # scale each cohort so that PV_c = w_c * L  (A1 + A2 imposed, not fitted)
    tot_n = tot_r = tot_tn = tot_tr = tot_t2 = 0.0
    for c, leg in res["legs"].items():
        A = PB["w"][c] * scale_to / pv_c[c]
        cf = A * leg["gc"]
        pn, pr = (1 - pi) * cf * leg["dn"], pi * cf * leg["dr"]
        leg.update(PV_nom=pn.sum(), PV_real=pr.sum(),
                   PV01_nom=(t * pn).sum(), PV01_real=(t * pr).sum(), A=A)
        tot_n += pn.sum(); tot_r += pr.sum()
        tot_tn += (t * pn).sum(); tot_tr += (t * pr).sum()
        tot_t2 += (t ** 2 * (pn + pr)).sum()

    PV = tot_n + tot_r
    res.update(PV=PV, PV_nom=tot_n, PV_real=tot_r,
               dPV_nom=tot_tn, dPV_real=tot_tr,          # GBP bn per unit shift
               D=(tot_tn + tot_tr) / PV,
               D_nom_only=tot_tn / PV, D_real_only=tot_tr / PV,
               real_share=tot_tr / (tot_tn + tot_tr),
               C=tot_t2 / PV)
    return res


def reprice(t, g, curves, pi, shift_nom=0.0, shift_real=0.0, scale_to=PB["L"]):
    """Full reprice under a parallel shift, using the SAME cohort scaling as
    the base case (so the shocked PV is comparable, not renormalised)."""
    base = price(t, g, curves, pi, scale_to)
    pv = 0.0
    for c, leg in base["legs"].items():
        m = PB["margin"][c]
        cf = leg["A"] * leg["gc"]
        pv += ((1 - pi) * cf * curves["nominal"].df(t, m + shift_nom)).sum()
        pv += (pi * cf * curves["real"].df(t, m + shift_real)).sum()
    return pv, base


def calibrate(curves, kappa, d_def, d_act, tmax=100.0,
              D_target=None, real_share_target=None):
    """Solve (lam, pi) for the two Figure 5.10 targets.  Nested 1-D solves:
    pi controls the real PV01 share, lam controls total duration."""
    D_target = PB["D_target"] if D_target is None else D_target
    rs = PB["real_share_target"] if real_share_target is None else real_share_target

    def pi_for(lam):
        t, g = profile(lam, kappa, d_def, d_act, tmax)
        f = lambda p: price(t, g, curves, p)["real_share"] - rs
        return brentq(f, 1e-6, 0.999, xtol=1e-12)

    def dur(lam):
        t, g = profile(lam, kappa, d_def, d_act, tmax)
        return price(t, g, curves, pi_for(lam))["D"] - D_target

    lam = brentq(dur, 3.0, 80.0, xtol=1e-10)
    pi = pi_for(lam)
    t, g = profile(lam, kappa, d_def, d_act, tmax)
    return dict(lam=lam, pi=pi, kappa=kappa, d_def=d_def, d_act=d_act,
                t=t, g=g, res=price(t, g, curves, pi))


# ------------------------------------------------------ key-rate duration

KEYS = np.array([2.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 40.0])


def tents(t, keys=KEYS):
    """Triangular kernels forming a partition of unity, so that the key-rate
    durations sum exactly to the parallel duration.  The first kernel is 1
    below the first key and the last is 1 above the last key."""
    T = np.zeros((len(keys), len(t)))
    for i, k in enumerate(keys):
        lo = keys[i - 1] if i > 0 else -np.inf
        hi = keys[i + 1] if i < len(keys) - 1 else np.inf
        left = np.where(t <= k, 1.0 if lo == -np.inf else (t - lo) / (k - lo), 0.0)
        right = np.where(t > k, 1.0 if hi == np.inf else (hi - t) / (hi - k), 0.0)
        T[i] = np.clip(np.where(t <= k, left, right), 0.0, 1.0)
    return T


def krd(cal, curves, keys=KEYS):
    """Key-rate duration: PV-weighted t under each tent kernel, in years,
    reported both as the total and split by curve."""
    t, g, pi = cal["t"], cal["g"], cal["pi"]
    base = cal["res"]
    W = tents(t, keys)
    kn = np.zeros(len(keys)); kr = np.zeros(len(keys))
    for c, leg in base["legs"].items():
        cf = leg["A"] * leg["gc"]
        pn = (1 - pi) * cf * leg["dn"]
        pr = pi * cf * leg["dr"]
        kn += W @ (t * pn)
        kr += W @ (t * pr)
    return pd.DataFrame({"key": keys, "KRD_nom": kn / base["PV"],
                         "KRD_real": kr / base["PV"],
                         "KRD_tot": (kn + kr) / base["PV"]}).set_index("key")
