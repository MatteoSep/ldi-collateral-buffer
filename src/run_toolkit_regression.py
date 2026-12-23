"""Regression test of ldi_toolkit v2 against the Phase-1 numbers.

Purpose: quantify what FIX-1..FIX-4 do to the headline table.  If the fixes
overturn the ranking of rules, the thesis is in trouble and we need to know
today, not on 21 August.  Run on the UK 25y real curve, the Phase-1 primary.
"""
import numpy as np
import pandas as pd

from ldi_toolkit import (build_boe_panel, build_state, buffers, evaluate,
                         fit_gamma, fit_gamma_expanding, coverage_logit,
                         _expanding_q, H, BURN)
from paths import DATA

pd.set_option("display.width", 200)

print("building BoE real panel")
real = build_boe_panel(DATA + "/GLC_Real_daily_data_*.xlsx", verbose=False)
print(f"  {real.shape[0]} rows x {real.shape[1]} cols, "
      f"{real.index.min().date()} -> {real.index.max().date()}")
s = real[25.0].dropna()
print(f"  25y real: N={len(s)}, {s.index.min().date()} -> {s.index.max().date()}")

state = build_state(s)
print(f"  state rows: {len(state)}")

# ---------------------------------------------------------------- FIX-1
print("\n" + "=" * 78)
print("FIX-1  look-ahead of h-1 = 4 business days in every expanding quantile")
print("=" * 78)
f = state["fwd"].values


def q_v1(x, alpha, burn=BURN):
    out = np.full(len(x), np.nan)
    for i in range(burn, len(x)):
        out[i] = np.percentile(x[:i], alpha)
    return out


for a in [95.0, 99.0]:
    b1, b2 = q_v1(f, a), _expanding_q(f, a, BURN, H)
    m = np.isfinite(b1) & np.isfinite(b2)
    d = b1[m] - b2[m]
    print(f"  alpha {a:5.1f}: mean buffer v1 {b1[m].mean():7.3f} bp  "
          f"v2 {b2[m].mean():7.3f} bp  mean diff {d.mean():+.4f} bp  "
          f"max |diff| {np.abs(d).max():.3f} bp")
print("  small in level, but it is the future appearing in an out-of-sample rule")

# ---------------------------------------------------------------- FIX-2/3
print("\n" + "=" * 78)
print("FIX-2/3  gamma: full-sample two-sided (v1) vs expanding one-sided (v2)")
print("=" * 78)
g_full_2s = fit_gamma(state, alpha=95.0)          # now one-sided; see note
g_exp = fit_gamma_expanding(state, alpha=95.0)
ok = np.isfinite(g_exp)
print(f"  full-sample gamma, one-sided       {g_full_2s:.4f}")
print(f"  expanding gamma: first {g_exp[ok][0]:.4f}  last {g_exp[ok][-1]:.4f}  "
      f"mean {g_exp[ok].mean():.4f}  min {g_exp[ok].min():.4f}  "
      f"max {g_exp[ok].max():.4f}")
print(f"  Phase-1 reported (full sample, two-sided): 0.75")

# ---------------------------------------------------------------- headline
print("\n" + "=" * 78)
print("HEADLINE TABLE, rebuilt with v2.  Phase 1 reported, at alpha 95:")
print("   flat 1.7 / 13.8 -> 8.0x    conditional 3.5 / 4.8 -> 1.4x")
print("=" * 78)
rows = []
for a in [95.0, 99.0]:
    B = buffers(state, a, gamma=g_exp)
    for rule in ["B_flat", "B_cond", "B_pow"]:
        e = evaluate(B[rule], B, a)
        lg = coverage_logit(B[rule], B)
        rows.append(dict(alpha=a, rule=rule, mean_buf=e["buf"],
                         rate=e["rate"], lo=e["rate_lo"], hi=e["rate_hi"],
                         n_lo=e["n_lo"], n_hi=e["n_hi"],
                         ratio=e["cond_ratio"], pk_tr=e["peak_trough"],
                         p95_p05=e["p95_p05"],
                         beta=lg["beta"], z=lg["z"], n=lg["n"]))
t = pd.DataFrame(rows)
print(t.round(3).to_string(index=False))
print("\n  ratio = breach rate in top vol tercile / bottom tercile (D10 metric)")
print("  beta  = logit slope on log(vol); beta = 0 is correct conditional")
print("          coverage; z is its t-statistic.  Always defined, unlike ratio.")
print("  n_lo / n_hi = breach COUNTS behind the ratio.  Read the ratio only")
print("          together with these: a ratio built on <10 breaches is noise.")
