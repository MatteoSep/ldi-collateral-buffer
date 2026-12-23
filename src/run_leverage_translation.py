"""Buffer -> leverage translation, on the regulator's own definition.

CSSF, Macroprudential measures for GBP LDI Funds, section 3, verbatim:

  "The yield buffer is defined as the level of increase in UK yields that a fund
   can withstand before its net asset value (NAV) turns negative. This will
   require the calculation of portfolio duration and convexity (as weighted
   averages) to determine the impact a 300 bps increase in yields would have on
   the value of a fund's portfolio."

So, with V the gross portfolio value, N the NAV and L = V/N the leverage:

      1 - P(y+B)/P(y) = 1/L            (exact, by full repricing)
      D*B - 0.5*C*B^2 = 1/L            (the prescribed second-order calculation)

Two consequences are computed here.

(1) CAPITAL IDENTITY.  To first order, N = PV01 x B, i.e. the capital a scheme
    must commit to a leveraged hedge is its PV01 times the resilience in basis
    points.  This is the mechanism that converts a buffer into a hedge-ratio
    constraint, and it is an identity, not a model.

(2) THE PRESCRIBED CALCULATION OVERSTATES RESILIENCE, ALWAYS.  For a yield rise
    the price function is convex-decreasing and its Taylor expansion truncated
    after the quadratic term omits a negative cubic term, so it understates the
    loss and therefore overstates the yield rise the fund can absorb.  At the
    30 bp shocks of the Purple Book the error is immaterial; at the 250-400 bp
    shocks the regulation actually prescribes, on portfolios of LDI duration, it
    is not.  Magnitude computed below.
"""
import math

import numpy as np
import pandas as pd

import liabilities as LB
from liabilities import PB, load_curves, calibrate, KEYS

pd.set_option("display.width", 220)

curves = load_curves("2025-03-31")
BASE = dict(kappa=5.0, d_def=13.0, d_act=18.0)
cal = calibrate(curves, **BASE)
res = cal["res"]

print("=" * 100)
print("(1) CAPITAL IDENTITY  N = PV01 x B")
print("=" * 100)
pv01 = res["PV"] * res["D"] * 1e-4          # GBP bn per bp
h0 = 93.49                                   # Figure 5.12 implied baseline
print(f"  liability PV01                        GBP {pv01:.4f}bn per bp")
print(f"  universe assets (Fig 4.1)             GBP {PB['A']:.1f}bn")
print(f"  implied baseline hedge ratio          {h0:.2f}%")
print(f"\n  capital locked as collateral if the whole hedge is delivered with leverage:")
print(f"  {'total buffer B':>16s} {'capital GBP bn':>16s} {'% of assets':>13s} "
      f"{'% of liabilities':>18s}")
for B in [250, 300, 350, 400]:
    K = pv01 * (h0 / 100) * B
    print(f"  {B:>13d} bp {K:>16.1f} {K/PB['A']*100:>12.1f}% {K/PB['L']*100:>17.1f}%")
print("\n  TPR's own worked example is 100 bp operational + 250 bp stress = 350 bp.")
print("  Read against the Purple Book allocation (bonds 70.6%, cash -7.9%), the")
print("  350 bp row is the order of magnitude of the whole bond allocation: the")
print("  buffer requirement is not a detail of the balance sheet, it IS the")
print("  balance sheet.  Physical, unleveraged holdings need no buffer but")
print("  consume capital one for one, which is the same constraint by another route.")

print("\n" + "=" * 100)
print("(2) ERROR IN THE PRESCRIBED SECOND-ORDER CALCULATION")
print("=" * 100)


def zero_loss(T, B, curve, margin=0.0):
    """Exact fractional loss on a zero-coupon exposure of maturity T for a
    parallel rise of B (decimal) in the continuously compounded curve."""
    p0 = float(curve.df(T, margin)[0])
    p1 = float(curve.df(T, margin + B)[0])
    return 1.0 - p1 / p0


rows = []
for T in [15.0, 20.0, 25.0, 30.0]:
    D, C = T, T ** 2                      # exact for a zero under cc
    for bp in [250, 300, 350, 400]:
        B = bp / 1e4
        exact = zero_loss(T, B, curves["nominal"])
        appr = D * B - 0.5 * C * B ** 2
        # resilience implied at a fixed leverage: solve loss(B*) = 1/L
        L_exact = 1.0 / exact
        L_appr = 1.0 / appr if appr > 0 else np.inf
        # what yield rise does the fund ACTUALLY withstand if it believes B?
        lo, hi = 1e-6, 0.20
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            if zero_loss(T, mid, curves["nominal"]) < appr:
                lo = mid
            else:
                hi = mid
        B_true = 0.5 * (lo + hi)
        rows.append(dict(T=T, B_bp=bp, loss_exact=exact * 100, loss_2nd=appr * 100,
                         err_pp=(appr - exact) * 100,
                         L_exact=L_exact, L_2nd=L_appr,
                         B_true_bp=B_true * 1e4, overstate_bp=bp - B_true * 1e4))
e = pd.DataFrame(rows)
print("\n  zero-coupon exposure, BoE nominal curve 31-03-2025, parallel rise")
print("  loss in % of gross exposure; L = max leverage at which NAV hits zero;")
print("  B_true = the rise the fund actually withstands when the prescribed")
print("  calculation says B; overstate = B - B_true, in bp of resilience.")
print(e.round(3).to_string(index=False))

print("\n  reading: at the 300 bp the CBI and CSSF codify, a fund whose portfolio")
print("  behaves like a 20-year zero is told it withstands 300 bp when it")
print(f"  withstands {e[(e.T_ == 0) if False else (e['T']==20.0) & (e['B_bp']==300)]['B_true_bp'].iloc[0]:.0f} bp, "
      f"and the prescribed leverage cap is "
      f"{e[(e['T']==20.0)&(e['B_bp']==300)]['L_2nd'].iloc[0]:.2f}x against a true "
      f"{e[(e['T']==20.0)&(e['B_bp']==300)]['L_exact'].iloc[0]:.2f}x.")
print("  The error is one-signed by construction and grows with duration and")
print("  with the size of the shock.  It is a property of the prescribed method,")
print("  not of any particular portfolio.")

# --- the same on the liability-matched profile, which is the scheme's case ---
print("\n" + "=" * 100)
print("(3) SAME CALCULATION ON THE CALIBRATED LIABILITY PROFILE")
print("=" * 100)
t, g, pi = cal["t"], cal["g"], cal["pi"]


def liab_loss(B):
    pv0 = pv1 = 0.0
    for c, leg in res["legs"].items():
        m = PB["margin"][c]
        cf = leg["A"] * leg["gc"]
        pv0 += ((1 - pi) * cf * curves["nominal"].df(t, m)).sum()
        pv0 += (pi * cf * curves["real"].df(t, m)).sum()
        pv1 += ((1 - pi) * cf * curves["nominal"].df(t, m + B)).sum()
        pv1 += (pi * cf * curves["real"].df(t, m + B)).sum()
    return 1.0 - pv1 / pv0


D, C = res["D"], res["C"]
rows = []
for bp in [30, 250, 300, 350, 400]:
    B = bp / 1e4
    ex, ap = liab_loss(B), D * B - 0.5 * C * B ** 2
    rows.append(dict(B_bp=bp, loss_exact=ex * 100, loss_2nd=ap * 100,
                     err_pp=(ap - ex) * 100, rel_err_pct=(ap - ex) / ex * 100))
l = pd.DataFrame(rows)
print(f"  D = {D:.4f}, C = {C:.1f} (from the Purple Book calibration)")
print(l.round(4).to_string(index=False))
print("\n  At 30 bp the second-order error is negligible, which is why the Purple")
print("  Book's own +0.3pp figure is reproduced either way.  At the 250-400 bp")
print("  the LDI regime works with, it is not negligible even at liability")
print("  duration, and LDI fund portfolios are considerably longer than that.")
