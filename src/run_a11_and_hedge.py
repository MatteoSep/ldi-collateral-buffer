"""s179 A11 basis: the liability's factor exposure is a regime switch, and the
buffer translated into the unit a trustee decides in.

PART 1.  A11 does not discount on a curve plus a margin.  It sets a NET discount
rate per benefit cell, each a named FTSE Actuaries index yield, and three of the
six cells are a MAXIMUM of a real-linked and a nominal-linked branch:

  deferment, accrued pre-06/04/2009, increasing   Yield A + 0.2%          (real)
  deferment, accrued post-05/04/2009, increasing  max(A + 0.2%, B - 2.5%)
  deferment, not increasing                       Yield B                 (nom)
  in payment, non-pensioner, no increases         Yield D                 (nom)
  in payment, non-pensioner, increasing           max(E + 0.1%, D - 2.3%)
  in payment, pensioner, no increases             Yield C + 0.4%          (nom)
  in payment, pensioner, increasing               max(A + 0.6%, C - 1.8%)

  A = 50% x (FTSE index-linked real yields 5-15y at 5% and at 0% inflation)
  B = FTSE 10-year fixed interest        C = FTSE 15-year fixed interest
  D = FTSE 20-year fixed interest        E = 50% x (index-linked, over 5 years)

Whether a UK DB liability is exposed to REAL or to NOMINAL gilt yields is
therefore decided by whether a breakeven spread sits above or below a fixed
threshold.  Not a smooth delta: a kink.  This is computed below with BoE curve
proxies for the FTSE indices, which is a proxy and is declared as one: the BoE
publishes continuously compounded spot rates, the FTSE indices are par yields on
actual baskets.  The margins being compared are 1.6pp wide, far outside the
proxy error, so the branch identification is safe; the exact switch date is not.

PART 2.  The buffer, translated.  For a 100% hedge delivered with leverage,
the capital committed is PV01 x B, so

      required liquid share of assets = B(bp) x D_mod x 1e-4 / funding ratio

which is an identity given the CSSF definition, with no free parameter.
"""
import numpy as np
import pandas as pd

from ldi_toolkit import build_boe_panel
import liabilities as LB
from liabilities import PB, load_curves, calibrate
from paths import DATA

pd.set_option("display.width", 200)

real = build_boe_panel(DATA + "/GLC_Real_daily_data_*.xlsx", verbose=False)
nom = build_boe_panel(DATA + "/GLC_Nominal_daily_data_*.xlsx", verbose=False)

# proxies for the FTSE Actuaries indices named in A11
cols_A = [c for c in real.columns if 5.0 <= c <= 15.0]
cols_E = [c for c in real.columns if c >= 5.0]
YA = real[cols_A].mean(axis=1)
YE = real[cols_E].mean(axis=1)
YB, YC, YD = nom[10.0], nom[15.0], nom[20.0]
df = pd.DataFrame({"A": YA, "E": YE, "B": YB, "C": YC, "D": YD}).dropna()

print("=" * 96)
print("PART 1 — which branch of the A11 maximum binds")
print("=" * 96)
print(f"  sample {df.index.min().date()} -> {df.index.max().date()}, N = {len(df)}")

cells = {
    "deferment post-2009, increasing": (df.A + 0.2, df.B - 2.5),
    "in payment non-pensioner, increasing": (df.E + 0.1, df.D - 2.3),
    "in payment pensioner, increasing": (df.A + 0.6, df.C - 1.8),
}
rows = []
for name, (real_br, nom_br) in cells.items():
    nom_binds = nom_br > real_br
    gap = (nom_br - real_br) * 100          # bp, positive = nominal branch binds
    rows.append(dict(cell=name,
                     nom_binds_pct=nom_binds.mean() * 100,
                     gap_now_bp=gap.iloc[-1],
                     gap_2025_03_31=gap.loc[pd.Timestamp("2025-03-31")],
                     gap_min_bp=gap.min(), gap_max_bp=gap.max(),
                     first_switch=str(gap[gap <= 0].index.min().date())
                     if (gap <= 0).any() else "never"))
t = pd.DataFrame(rows)
print(t.round(1).to_string(index=False))
print("\n  gap > 0 means the NOMINAL branch binds, i.e. the liability is")
print("  discounted at a nominal gilt index and carries NO real-rate exposure.")
print("  The only unconditionally real cell is pre-2009 deferment with increases")
print("  (Yield A + 0.2%, no maximum).  That single cell is where the universe's")
print("  real PV01 comes from, which is why the Figure 5.10 real share is small.")

print(f"\n  distance to the switch at 31-03-2025, pensioner-increasing cell: "
      f"{t.loc[t.cell.str.startswith('in payment pensioner'), 'gap_2025_03_31'].iloc[0]:.0f} bp")
print("  A fall of that size in the 15-year breakeven flips the pensioner cell")
print("  from nominal to real exposure discontinuously.  A hedge sized on today's")
print("  15.7% real share would be wrong on the day it flips, and the flip is")
print("  driven by inflation expectations, not by the rates being hedged.")

print("\n" + "=" * 96)
print("PART 2 — the buffer in the unit a trustee decides in")
print("=" * 96)
curves = load_curves("2025-03-31")
cal = calibrate(curves, kappa=5.0, d_def=13.0, d_act=18.0)
D = cal["res"]["D"]
P_L = cal["res"]["PV"] * D * 1e-4
print(f"  D_mod {D:.4f}   liability PV01 GBP {P_L:.4f}bn/bp   "
      f"assets GBP {PB['A']:.1f}bn   funding ratio {PB['A']/PB['L']*100:.1f}%")
print("\n  liquid share of assets required to hold a 100% hedge, "
      "= B x D x 1e-4 / funding ratio")
print(f"  {'buffer':>10s} " + "".join(f"{f'FR {fr:.0%}':>10s}" for fr in
                                      [0.80, 0.90, 1.00, 1.125, 1.25]))
for bp in [250, 300, 350, 400]:
    line = f"  {bp:>7d} bp "
    for fr in [0.80, 0.90, 1.00, 1.125, 1.25]:
        line += f"{bp * D * 1e-4 / fr * 100:>9.1f}%"
    print(line)
print(f"\n  the universe holds bonds 70.6% and cash and deposits -7.9% of assets")
print(f"  (Purple Book p.22), so about 62.7% net in collateral-eligible form.")
print(f"  At the 125.0% funding ratio and TPR's 350 bp worked example the")
print(f"  requirement is {350*D*1e-4/1.25*100:.1f}% of assets: NOT binding in aggregate.")
print(f"  It binds at a 100% funding ratio ({350*D*1e-4:.1%}) for any scheme with")
print(f"  more than {1-350*D*1e-4/0.627:.0%} of its liquid sleeve committed elsewhere,")
print(f"  and at 80% funding it needs {350*D*1e-4/0.80*100:.1f}% of assets.")

print("\n  COST OF A CONDITIONAL RULE, same unit.  The worst 5-day increase in")
print("  the required buffer (Murphy-Vasios-Vause 5-day measure) has to be held")
print("  as additional liquidity, or the hedge is cut:")
print(f"  {'rule':<26s}{'pc5d bp':>10s}{'extra liquid, % assets':>24s}{'GBP bn':>12s}")
for name, pc5 in [("flat", 0.285), ("shrinkage w=0.629", 36.009),
                  ("power (gamma OOS)", 45.762), ("conditional w=1", 57.222)]:
    extra = pc5 * D * 1e-4 / 1.25
    print(f"  {name:<26s}{pc5:>10.2f}{extra*100:>23.2f}%{extra*PB['A']:>12.1f}")
print("\n  This is the frontier in decision units: restoring conditional coverage")
print("  from 7.83x to 1.42x costs the universe about "
      f"{57.222*D*1e-4/1.25*PB['A']:.0f} GBP bn of extra")
print("  liquidity held against the worst five-day top-up, or the equivalent")
print("  reduction in hedge ratio.")
