"""D11 under out-of-sample gamma: does the power rule still dominate shrinkage?

Phase 1 concluded (D11) that B = k*vol^gamma dominates the shrinkage family on
both axes at equal mean buffer: 2.2x vs 3.7x on UK 25y real.  That gamma was
estimated on the full sample.  With gamma re-estimated on an expanding window
the power rule can only get worse; the question is whether it stays ahead.

Comparison is at EQUAL MEAN BUFFER, which is the only honest way to compare a
coverage gain against a procyclicality cost.
"""
import numpy as np
import pandas as pd
from scipy.optimize import brentq

from ldi_toolkit import (build_boe_panel, build_state, buffers, evaluate,
                         fit_gamma, fit_gamma_expanding, coverage_logit, H, BURN)
from paths import DATA

pd.set_option("display.width", 220)

real = build_boe_panel(DATA + "/GLC_Real_daily_data_*.xlsx", verbose=False)
s = real[25.0].dropna()
state = build_state(s)
g_exp = fit_gamma_expanding(state, alpha=95.0)
g_full = fit_gamma(state, alpha=95.0)
print(f"UK 25y real  N={len(state)}  gamma full-sample {g_full:.4f}  "
      f"expanding mean {np.nanmean(g_exp):.4f}")


def row(name, B, comp, a):
    e = evaluate(B, comp, a)
    lg = coverage_logit(B, comp)
    return dict(rule=name, mean_buf=e["buf"], lo=e["rate_lo"], hi=e["rate_hi"],
                n_lo=e["n_lo"], n_hi=e["n_hi"], ratio=e["cond_ratio"],
                beta=lg["beta"], z=lg["z"],
                p95_p05=e["p95_p05"], pk_tr=e["peak_trough"],
                topup_hi=e["topup_hi"], max_up_5d=e["max_up_h"])


for a in [95.0, 99.0]:
    print("\n" + "=" * 118)
    print(f"alpha = {a:.0f}")
    print("=" * 118)
    B = buffers(state, a, gamma=g_exp)
    Bs = buffers(state, a, gamma=g_full)          # in-sample gamma, for contrast
    out = [row("flat", B["B_flat"], B, a),
           row("conditional (w=1)", B["B_cond"], B, a),
           row(f"power, gamma OOS", B["B_pow"], B, a),
           row(f"power, gamma in-sample {g_full:.2f}", Bs["B_pow"], Bs, a)]

    # shrinkage family
    for w in [0.2, 0.4, 0.6, 0.8]:
        out.append(row(f"shrinkage w={w:.1f}",
                       (1 - w) * B["B_flat"] + w * B["B_cond"], B, a))

    # the matched comparison: w such that mean(B_w) == mean(B_pow, OOS)
    target = B["B_pow"].mean()
    f = lambda w: ((1 - w) * B["B_flat"] + w * B["B_cond"]).mean() - target
    w_star = brentq(f, 0.0, 1.0, xtol=1e-10)
    out.append(row(f"shrinkage MATCHED w={w_star:.3f}",
                   (1 - w_star) * B["B_flat"] + w_star * B["B_cond"], B, a))
    t = pd.DataFrame(out)
    print(t.round(3).to_string(index=False))

    p = t[t["rule"] == "power, gamma OOS"].iloc[0]
    m = t[t["rule"].str.startswith("shrinkage MATCHED")].iloc[0]
    print(f"\n  MATCHED at mean buffer {target:.3f} bp:")
    print(f"    power    ratio {p['ratio']:.3f}  beta {p['beta']:+.3f} "
          f"(z {p['z']:+.2f})  p95/p05 {p['p95_p05']:.3f}  "
          f"worst 5d top-up {p['max_up_5d']:.2f} bp")
    print(f"    shrinkage ratio {m['ratio']:.3f}  beta {m['beta']:+.3f} "
          f"(z {m['z']:+.2f})  p95/p05 {m['p95_p05']:.3f}  "
          f"worst 5d top-up {m['max_up_5d']:.2f} bp")
    better_cov = "power" if p["ratio"] < m["ratio"] else "shrinkage"
    better_pro = "power" if p["p95_p05"] < m["p95_p05"] else "shrinkage"
    print(f"    coverage axis won by: {better_cov};  "
          f"procyclicality axis won by: {better_pro}")
    print(f"    => power {'DOMINATES' if better_cov == better_pro == 'power' else 'does NOT dominate'}")
