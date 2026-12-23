"""Reconciliation of the cost of conditionality in trustee units.

WHY THIS FILE EXISTS.  `run_a11_and_hedge.py` converted the 5-day
procyclicality measure into pounds using the RAW rules, each at its own mean
buffer (flat 11.917 bp, conditional 15.352 bp).  That is not a like-for-like
comparison: the raw conditional rule is simultaneously more procyclical AND
28.8% more expensive, so the pound figure mixes the two costs together.

D34 makes the CONSTANT DELIVERED COVERAGE normalisation primary.  Under it both
rules deliver the same unconditional breach rate, the mean buffers differ by
+2.1%, and the procyclicality difference is the whole of the remaining cost.
This script restates the conversion under that normalisation, and separates the
two components that the earlier table conflated:

  (a) PERMANENT capital: the difference in MEAN buffer.  Held at all times.
  (b) CONTINGENT liquidity: the largest 5-day increase in the requirement
      (Murphy, Vasios and Vause 2014, n = 5; also TPR's replenishment window).
      Held against the worst top-up, or the hedge is cut.

It also fixes a second inconsistency.  The capital identity table in
`run_leverage_translation.py` applies the Figure 5.12 implied baseline hedge
ratio of 93.49% (£353.4bn at 350 bp); the cost table in `run_a11_and_hedge.py`
implicitly assumed a 100% hedge.  Both conventions are reported here and one is
recommended, so that a single convention can be used throughout the paper.

NO NEW EMPIRICS.  Every input is read from frozen output:
  * pc5d and mean_buf from `logs/frontier_data.csv` (written by run_frontier.py)
  * PV01, D_mod, assets, liabilities from `liabilities.py`, the frozen calibration
The only new content is arithmetic on those inputs.

Seed 42.
"""
import numpy as np
import pandas as pd

from liabilities import PB, load_curves, calibrate
from paths import LOGS

pd.set_option("display.width", 220)

# ------------------------------------------------------------------ inputs
curves = load_curves("2025-03-31")
BASE = dict(kappa=5.0, d_def=13.0, d_act=18.0)
res = calibrate(curves, **BASE)["res"]

D = res["D"]
PV01 = res["PV"] * D * 1e-4          # GBP bn per bp of parallel shift
A, L = PB["A"], PB["L"]
FR = A / L
H0 = 0.9349                          # Figure 5.12 implied baseline hedge ratio

fr = pd.read_csv(LOGS + "/frontier_data.csv")
sel = fr[(fr.series == "UK 25y real") & (fr.alpha == 95.0)]

print("=" * 100)
print("INPUTS, all frozen")
print("=" * 100)
print(f"  D_mod                    {D:.4f} years")
print(f"  liability PV01           GBP {PV01:.4f}bn per bp")
print(f"  universe assets          GBP {A:.1f}bn")
print(f"  s179 liabilities         GBP {L:.1f}bn")
print(f"  funding ratio            {FR*100:.2f}%  (Purple Book prints 125.0%)")
print(f"  implied baseline hedge   {H0*100:.2f}% of s179 PV01 (Fig 5.12)")
print("\n  identity:  capital GBP bn = buffer_bp x PV01 x hedge_ratio")
print("  equivalently, share of assets = buffer_bp x D_mod x 1e-4 x hedge_ratio / FR")
chk_a = 350 * PV01 * H0
chk_b = 350 * D * 1e-4 * H0 / FR * A
print(f"  cross-check at 350 bp:   {chk_a:.4f} vs {chk_b:.4f} GBP bn  "
      f"(diff {abs(chk_a-chk_b):.2e})")


def block(norm, label):
    s = sel[sel.norm == norm]
    flat = s[s.rule == "w=0.00"].iloc[0]
    cond = s[s.rule == "w=1.00"].iloc[0]
    pw = s[s.rule == "power"]
    print("\n" + "=" * 100)
    print(f"{label}   (norm = '{norm}')")
    print("=" * 100)
    print(f"  {'rule':<20s}{'mean_buf bp':>13s}{'rate %':>9s}{'beta':>8s}{'z':>7s}"
          f"{'lo/hi':>9s}{'ratio':>8s}{'pc5d bp':>10s}")
    rows = [("flat  w=0", flat), ("conditional w=1", cond)]
    if len(pw):
        rows.insert(1, ("power (gamma OOS)", pw.iloc[0]))
    for nm, r in rows:
        print(f"  {nm:<20s}{r.mean_buf:>13.3f}{r.rate:>9.3f}{r.beta:>8.3f}"
              f"{r.z:>7.2f}{f'{int(r.n_lo)}/{int(r.n_hi)}':>9s}{r.ratio:>8.3f}"
              f"{r.pc5d:>10.3f}")

    dmean = cond.mean_buf - flat.mean_buf
    dpc5 = cond.pc5d - flat.pc5d
    print(f"\n  mean buffer   {flat.mean_buf:.4f} -> {cond.mean_buf:.4f} bp   "
          f"(+{dmean:.4f} bp, +{dmean/flat.mean_buf*100:.2f}%)")
    print(f"  pc5d          {flat.pc5d:.4f} -> {cond.pc5d:.4f} bp   "
          f"(+{dpc5:.4f} bp, x{cond.pc5d/flat.pc5d:.1f})")

    print(f"\n  {'component':<38s}{'bp':>9s}{'GBP bn @100%':>14s}{'% assets':>10s}"
          f"{'GBP bn @93.49%':>16s}{'% assets':>10s}")
    for nm, bp_ in [("(a) permanent  extra MEAN buffer", dmean),
                    ("(b) contingent worst 5-day top-up, level", cond.pc5d),
                    ("(b') contingent, net of flat's own drift", dpc5)]:
        k100, k93 = bp_ * PV01, bp_ * PV01 * H0
        print(f"  {nm:<38s}{bp_:>9.3f}{k100:>14.2f}{k100/A*100:>9.2f}%"
              f"{k93:>16.2f}{k93/A*100:>9.2f}%")

    print(f"\n  for reference, the flat rule's own worst 5-day top-up: "
          f"{flat.pc5d:.3f} bp = GBP {flat.pc5d*PV01*H0:.2f}bn at 93.49% hedge")
    return flat, cond


f_cov, c_cov = block("coverage", "PRIMARY  — constant DELIVERED COVERAGE (D34)")
f_cst, c_cst = block("cost", "ROBUSTNESS — constant COST, equal mean buffer")

# ---------------------------------------------------- the superseded figures
print("\n" + "=" * 100)
print("WHAT IS BEING SUPERSEDED")
print("=" * 100)
raw_pc5 = 57.22236192230377          # evaluation_table.csv, raw conditional w=1
raw_buf = 15.351682133241358         # its mean buffer, vs flat 11.917
print(f"  run_a11_and_hedge.py used the RAW conditional rule:")
print(f"    pc5d {raw_pc5:.3f} bp, mean buffer {raw_buf:.3f} bp "
      f"(+{raw_buf/11.917002557605795*100-100:.1f}% vs flat)")
print(f"    -> {raw_pc5*D*1e-4/1.25*100:.2f}% of assets, "
      f"GBP {raw_pc5*D*1e-4/1.25*A:.1f}bn   [100% hedge, FR rounded to 1.25]")
print(f"  under the primary normalisation the same conversion gives:")
print(f"    pc5d {c_cov.pc5d:.3f} bp -> {c_cov.pc5d*PV01/A*100:.2f}% of assets, "
      f"GBP {c_cov.pc5d*PV01:.1f}bn   [100% hedge]")
print(f"    pc5d {c_cov.pc5d:.3f} bp -> {c_cov.pc5d*PV01*H0/A*100:.2f}% of assets, "
      f"GBP {c_cov.pc5d*PV01*H0:.1f}bn   [93.49% hedge, RECOMMENDED]")
print(f"\n  the 93.49% convention is recommended because it is the one already used")
print(f"  for the headline capital figure (350 bp -> GBP {350*PV01*H0:.1f}bn, "
      f"{350*PV01*H0/A*100:.1f}% of assets).")
print(f"  Mixing a 100%-hedge cost with a 93.49%-hedge capital stock inside one")
print(f"  paper is an inconsistency a judge can find with a calculator.")

print("\n" + "=" * 100)
print("SENTENCE-READY NUMBERS, primary normalisation, 93.49% hedge")
print("=" * 100)
print(f"  mean buffer          {f_cov.mean_buf:.2f} -> {c_cov.mean_buf:.2f} bp "
      f"(+{(c_cov.mean_buf/f_cov.mean_buf-1)*100:.1f}%)")
print(f"  delivered rate       {f_cov.rate:.2f}% -> {c_cov.rate:.2f}% "
      f"(nominal 5.00%)")
print(f"  logit slope beta     {f_cov.beta:.3f} (z {f_cov.z:.2f}) -> "
      f"{c_cov.beta:.3f} (z {c_cov.z:.2f})")
print(f"  tercile ratio        {f_cov.ratio:.2f}x ({int(f_cov.n_lo)}/"
      f"{int(f_cov.n_hi)}) -> {c_cov.ratio:.3f}x ({int(c_cov.n_lo)}/"
      f"{int(c_cov.n_hi)})")
print(f"  worst 5-day top-up   {f_cov.pc5d:.2f} -> {c_cov.pc5d:.2f} bp")
print(f"  permanent capital    GBP {(c_cov.mean_buf-f_cov.mean_buf)*PV01*H0:.2f}bn "
      f"({(c_cov.mean_buf-f_cov.mean_buf)*PV01*H0/A*100:.2f}% of assets)")
print(f"  contingent liquidity GBP {c_cov.pc5d*PV01*H0:.1f}bn "
      f"({c_cov.pc5d*PV01*H0/A*100:.2f}% of assets)")
print(f"  ratio of the two     {c_cov.pc5d/(c_cov.mean_buf-f_cov.mean_buf):.0f}x: "
      f"the cost is not capital, it is liquidity timing")
