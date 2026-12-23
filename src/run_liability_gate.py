"""Calibration and validation of the liability engine.  Seed-free (no MC).

GATE.  Fit two parameters (lam, pi) to the two Figure 5.10 numbers.  Then check,
WITHOUT further fitting, whether the model reproduces Figure 5.9's +0.3pp
number.  Figure 5.9's row is pro-rated from that single point, so it carries no
convexity information of its own; the model's convexity is therefore an
out-of-sample prediction and the check is not circular.
"""
import math
import numpy as np
import pandas as pd

import liabilities as LB
from liabilities import PB, load_curves, calibrate, krd, reprice, KEYS

pd.set_option("display.width", 200)
np.set_printoptions(suppress=True)

print("=" * 78)
print("ANCHORS (Purple Book 2025, 31 March 2025)")
print("=" * 78)
print(f"  s179 liabilities                GBP {PB['L']:.1f}bn")
print(f"  PV01 nominal-only / real-only   GBP {PB['dL_nom']:.1f}bn / "
      f"{PB['dL_real']:.1f}bn per 0.1pp")
print(f"  => D_mod target                 {PB['D_target']:.4f} years")
print(f"  => real share of PV01 target    {PB['real_share_target']*100:.2f}%")
print(f"  member-status weights           {PB['w']}")
print(f"  s179 A11 discount margins       {PB['margin']}")
print(f"  independent check (Fig 5.9)     {PB['pct_30bp']:.1f}% at +0.3pp")

# rounding band on the anchors: each figure is printed to 0.1bn
lo = (PB["dL_nom"] - .05 + PB["dL_real"] - .05) / PB["L"] / .001
hi = (PB["dL_nom"] + .05 + PB["dL_real"] + .05) / PB["L"] / .001
print(f"  rounding band on D_mod          [{lo:.2f}, {hi:.2f}]")
print(f"  Fig 5.9 chord 3.7/0.3           {3.7/0.3:.2f}  <- biased DOWN by convexity")

curves = load_curves("2025-03-31")
for k, c in curves.items():
    pts = [2, 5, 10, 15, 20, 25, 30, 40]
    print(f"\n  BoE {k:8s} spot 31-03-2025 (cc, %):",
          "  ".join(f"{t}y {c(t)[0]*100:.3f}" for t in pts))
    print(f"  {'':13s} f(40y) = {c.f_end*100:.3f}%  -> spot 60y "
          f"{c(60.0)[0]*100:.3f}%, 80y {c(80.0)[0]*100:.3f}%")

# ---------------------------------------------------------------- base case
BASE = dict(kappa=5.0, d_def=13.0, d_act=18.0)
cal = calibrate(curves, **BASE)
r = cal["res"]
gamma_mean = cal["lam"] * float(np.exp(math.lgamma(1 + 1 / BASE["kappa"])))

print("\n" + "=" * 78)
print("BASE CASE  kappa=%.1f  d_deferred=%.0fy  d_active=%.0fy"
      % (BASE["kappa"], BASE["d_def"], BASE["d_act"]))
print("=" * 78)
print(f"  calibrated lam                  {cal['lam']:.4f}  "
      f"(mean remaining term after commencement {gamma_mean:.2f}y)")
print(f"  calibrated effective linkage pi {cal['pi']*100:.2f}% of cash flow")
print(f"  PV                              GBP {r['PV']:.2f}bn   "
      f"(target {PB['L']:.1f})")
print(f"  D_mod                           {r['D']:.4f}y  (target {PB['D_target']:.4f})")
print(f"  D_nominal-only / real-only      {r['D_nom_only']:.4f} / "
      f"{r['D_real_only']:.4f}")
print(f"  PV01 nominal / real  per 0.1pp  GBP {r['dPV_nom']*.001:.3f}bn / "
      f"{r['dPV_real']*.001:.3f}bn   (target {PB['dL_nom']:.1f} / {PB['dL_real']:.1f})")
print(f"  real share of PV01              {r['real_share']*100:.2f}%  "
      f"(target {PB['real_share_target']*100:.2f}%)")
print(f"  convexity  C = E[t^2]           {r['C']:.1f}")
print(f"  implied sd of PV-weighted term  {np.sqrt(r['C']-r['D']**2):.2f}y")
print(f"  PV share nominal / real leg     {r['PV_nom']/r['PV']*100:.2f}% / "
      f"{r['PV_real']/r['PV']*100:.2f}%")
print("\n  cohort detail:")
for c in ["pensioner", "deferred", "active"]:
    lg = r["legs"][c]
    pv = lg["PV_nom"] + lg["PV_real"]
    print(f"    {c:10s} PV {pv:8.2f}bn ({pv/r['PV']*100:5.2f}%)   "
          f"D {(lg['PV01_nom']+lg['PV01_real'])/pv:6.2f}y   "
          f"margin {PB['margin'][c]*1e4:.0f}bp")

# ------------------------------------------------- INDEPENDENT VALIDATION
print("\n" + "=" * 78)
print("VALIDATION — Figure 5.9, not used in the fit")
print("=" * 78)
rows = []
for bp in [10, 20, 30, -10, -20, -30]:
    s = bp / 1e4
    pv, base = reprice(cal["t"], cal["g"], curves, cal["pi"], s, s)
    pct = (pv / base["PV"] - 1) * 100
    prorated = -3.7 * bp / 30.0
    rows.append((f"{bp/100:+.1f}pp", pct, prorated,
                 "ACCURATE" if bp == 30 else "pro-rated"))
v = pd.DataFrame(rows, columns=["shift", "model_%", "PB_5.9_%", "PB status"])
v["diff_pp"] = v["model_%"] - v["PB_5.9_%"]
print(v.round(4).to_string(index=False))
m30 = float(v.loc[v["shift"] == "+0.3pp", "model_%"].iloc[0])
print(f"\n  model at +0.3pp: {m30:.3f}%   PPF accurate point: -3.7%   "
      f"rounding band (-3.75, -3.65]")
print("  GATE %s" % ("PASSED" if -3.75 < m30 <= -3.65 else "FAILED"))
print(f"  the model's own asymmetry at +/-0.3pp is "
      f"{abs(v.loc[v['shift']=='-0.3pp','model_%'].iloc[0]) - abs(m30):+.3f}pp of "
      "convexity, which Figure 5.9 cannot show because it is pro-rated")

# ------------------------------------------------------- key-rate duration
print("\n" + "=" * 78)
print("KEY-RATE DURATION, base case (years, sums to D_mod)")
print("=" * 78)
K = krd(cal, curves)
K["share_%"] = K["KRD_tot"] / K["KRD_tot"].sum() * 100
print(K.round(4).to_string())
print(f"  sum of KRD {K['KRD_tot'].sum():.4f}  vs D_mod {r['D']:.4f}  "
      f"(partition of unity check)")
kmax = K["KRD_tot"].idxmax()
print(f"  modal key rate {kmax:.0f}y; mass at 20y and beyond "
      f"{K.loc[K.index>=20,'KRD_tot'].sum()/r['D']*100:.1f}% of total duration")

# ---------------------------------------------------------- admissible set
print("\n" + "=" * 78)
print("ADMISSIBLE SET — every (kappa, d_def, d_act) that hits both Fig 5.10")
print("targets and passes the Fig 5.9 check.  KRD band is what survives.")
print("=" * 78)
recs = []
for kappa in [3.0, 4.0, 5.0, 6.0, 8.0]:
    for d_def in [8.0, 11.0, 13.0, 15.0, 18.0]:
        for d_act in [d_def + 3, d_def + 7, d_def + 12]:
            try:
                c2 = calibrate(curves, kappa, d_def, d_act)
            except Exception:
                continue
            mean_term = c2["lam"] * float(np.exp(math.lgamma(1 + 1 / kappa)))
            if not (12.0 <= mean_term <= 32.0):   # implausible longevity: drop
                continue
            pv30, b2 = reprice(c2["t"], c2["g"], curves, c2["pi"], .003, .003)
            p30 = (pv30 / b2["PV"] - 1) * 100
            if not (-3.75 < p30 <= -3.65):
                continue
            K2 = krd(c2, curves)
            recs.append(dict(kappa=kappa, d_def=d_def, d_act=d_act,
                             lam=c2["lam"], mean_term=mean_term, pi=c2["pi"],
                             C=c2["res"]["C"], pct30=p30,
                             **{f"krd{int(k)}": K2.loc[k, "KRD_tot"] for k in KEYS}))
adm = pd.DataFrame(recs)
print(f"  admissible profiles: {len(adm)} of 75 scanned")
cols = ["pi", "C", "pct30", "mean_term"] + [f"krd{int(k)}" for k in KEYS]
band = adm[cols].agg(["min", "median", "max"]).T
band["base"] = [cal["pi"], r["C"], m30, gamma_mean] + [K.loc[k, "KRD_tot"] for k in KEYS]
print("\n  band over the admissible set (KRD in years):")
print(band.round(4).to_string())
adm["share20p"] = adm[[f"krd{int(k)}" for k in KEYS if k >= 20]].sum(axis=1) / \
                  adm[[f"krd{int(k)}" for k in KEYS]].sum(axis=1) * 100
print(f"\n  share of duration at 20y+ : min {adm['share20p'].min():.1f}%  "
      f"median {adm['share20p'].median():.1f}%  max {adm['share20p'].max():.1f}%")
print(f"  effective linkage pi      : min {adm['pi'].min()*100:.2f}%  "
      f"median {adm['pi'].median()*100:.2f}%  max {adm['pi'].max()*100:.2f}%")

# ------------------------------------------------------------ sensitivities
print("\n" + "=" * 78)
print("SENSITIVITY — curve extrapolation beyond the 40-year published end")
print("=" * 78)
for rule in ["forward_flat", "spot_flat"]:
    cc = load_curves("2025-03-31", long_rule=rule)
    c3 = calibrate(cc, **BASE)
    K3 = krd(c3, cc)
    pv30, b3 = reprice(c3["t"], c3["g"], cc, c3["pi"], .003, .003)
    print(f"  {rule:13s} lam {c3['lam']:6.3f}  pi {c3['pi']*100:5.2f}%  "
          f"C {c3['res']['C']:6.1f}  +0.3pp {(pv30/b3['PV']-1)*100:+.3f}%  "
          f"KRD40 {K3.loc[40.0,'KRD_tot']:.4f}")

print("\n" + "=" * 78)
print("HOW MUCH DOES THE FIGURE 5.9 CHECK ACTUALLY DISCRIMINATE?")
print("=" * 78)
print("  A gate that everything passes is not a gate.  D is pinned at %.4f, so"
      % r["D"])
print("  the +0.3pp response is -D*0.003 + 0.5*C*9e-6 - ... : the check tests C")
print("  alone.  Range of C that lands inside (-3.75, -3.65]:")
Cs = np.linspace(50, 500, 4501)
ok = [(0.5 * Cs * 9e-6 - r["D"] * 0.003) * 100]
ok = np.array(ok).ravel()
adm_C = Cs[(ok > -3.75) & (ok <= -3.65)]
print(f"    C in [{adm_C.min():.0f}, {adm_C.max():.0f}]  (2nd-order approximation)")
print(f"    any profile has C >= D^2 = {r['D']**2:.1f}, so the binding range is "
      f"[{max(adm_C.min(), r['D']**2):.0f}, {adm_C.max():.0f}]")
print(f"    a single zero-coupon bullet at {r['D']:.2f}y has C = {r['D']**2:.1f} "
      "-> it PASSES too")
print("  => Figure 5.9 confirms that 5.9 and 5.10 are mutually consistent and")
print("     that the 12.33 chord is a convexity artefact.  It does NOT identify")
print("     the cash-flow profile.  Reported as such.")

print("\n" + "=" * 78)
print("WHERE THE PROFILE IS *NOT* IDENTIFIED — the tail past the published curve")
print("=" * 78)
tail = []
for _, row in adm.iterrows():
    c4 = calibrate(curves, row["kappa"], row["d_def"], row["d_act"])
    t4, g4, pi4 = c4["t"], c4["g"], c4["pi"]
    b4 = c4["res"]
    pv40 = pv30 = 0.0
    for c, leg in b4["legs"].items():
        cf = leg["A"] * leg["gc"]
        p = (1 - pi4) * cf * leg["dn"] + pi4 * cf * leg["dr"]
        pv40 += p[t4 > 40].sum(); pv30 += p[t4 > 30].sum()
    tail.append((pv30 / b4["PV"] * 100, pv40 / b4["PV"] * 100))
tail = np.array(tail)
print(f"  PV beyond 30y: min {tail[:,0].min():.2f}%  median "
      f"{np.median(tail[:,0]):.2f}%  max {tail[:,0].max():.2f}%")
print(f"  PV beyond 40y: min {tail[:,1].min():.2f}%  median "
      f"{np.median(tail[:,1]):.2f}%  max {tail[:,1].max():.2f}%")
print("  the calibrated kernels put almost nothing past the 40-year end of the")
print("  published curve, which is WHY the extrapolation rule is immaterial.")
print("  That is a property of the kernel family, not a fact about the universe:")
print("  it is a declared limitation, not a validated result.")

print("\n" + "=" * 78)
print("LIABILITY PV01 FOR THE HEDGE TRANSLATION")
print("=" * 78)
pv01_bp = r["PV"] * r["D"] * 1e-4
print(f"  liability PV01            GBP {pv01_bp:.4f}bn per bp  "
      f"({pv01_bp*1000:.1f}bn per 1pp)")
print(f"  of which nominal curve    GBP {r['dPV_nom']*1e-4:.4f}bn per bp "
      f"({r['dPV_nom']/(r['dPV_nom']+r['dPV_real'])*100:.1f}%)")
print(f"  of which real curve       GBP {r['dPV_real']*1e-4:.4f}bn per bp "
      f"({r['real_share']*100:.1f}%)")
# Figure 5.12 implied baseline hedge ratio, re-derived here for the record
h = np.array([110., 100., 90., 80., 70.]); A = np.array([1017.3, 1048.1, 1078.8, 1109.6, 1140.3])
b = np.polyfit(h, A, 1)
print(f"  Fig 5.12 slope            GBP {b[0]*10:.2f}bn of assets per 10pp of "
      f"hedge ratio (residual max {np.abs(np.polyval(b,h)-A).max():.3f}bn)")
print(f"  implied baseline hedge    {(PB['A']-b[1])/b[0]:.2f}% of s179 PV01")
