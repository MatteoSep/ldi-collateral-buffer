"""Definitive evaluation table on published definitions.  UK 25y real primary."""
import numpy as np
import pandas as pd
from scipy.optimize import brentq

from ldi_toolkit import (build_boe_panel, build_ecb_panel, build_gsw,
                         build_state, buffers, fit_gamma, fit_gamma_expanding, H)
from evaluation import assess
from paths import DATA, LOGS

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 60)

print("loading panels")
real = build_boe_panel(DATA + "/GLC_Real_daily_data_*.xlsx", verbose=False)
nom = build_boe_panel(DATA + "/GLC_Nominal_daily_data_*.xlsx", verbose=False)
ecb = build_ecb_panel()
gsw = build_gsw()

SERIES = {"UK 25y real": real[25.0].dropna(),
          "UK 25y nominal": nom[25.0].dropna(),
          "EUR AAA 30y": ecb[30.0].dropna(),
          "US 30y (GSW)": gsw["SVENY30"].dropna()}

ROWS_MAIN = []
for label, s in SERIES.items():
    state = build_state(s)
    d1 = s.diff().dropna().mul(100).reindex(state.index)
    g_exp = fit_gamma_expanding(state, alpha=95.0)
    g_full = fit_gamma(state, alpha=95.0)
    print(f"\n{'='*128}\n{label}   N(state)={len(state)}   "
          f"{state.index.min().date()} -> {state.index.max().date()}   "
          f"gamma full {g_full:.3f}, expanding mean {np.nanmean(g_exp):.3f}\n{'='*128}")
    for alpha in ([95.0, 99.0] if label == "UK 25y real" else [95.0]):
        B = buffers(state, alpha, gamma=g_exp)
        comp = B
        d1a = d1.reindex(B.index)
        rules = {"flat": B["B_flat"], "conditional w=1": B["B_cond"],
                 "power (gamma OOS)": B["B_pow"]}
        target = B["B_pow"].mean()
        f0 = B["B_flat"].mean(); f1 = B["B_cond"].mean()
        if min(f0, f1) <= target <= max(f0, f1):
            w = brentq(lambda w: ((1 - w) * B["B_flat"] + w * B["B_cond"]).mean() - target,
                       0.0, 1.0, xtol=1e-12)
            rules[f"shrinkage w={w:.3f} (matched)"] = (1 - w) * B["B_flat"] + w * B["B_cond"]
        else:
            # the power rule sits outside the shrinkage family's mean-buffer
            # range: no matched comparison exists.  Report the endpoints.
            print(f"    [no matched shrinkage: power mean {target:.3f} bp is outside "
                  f"[{min(f0,f1):.3f}, {max(f0,f1):.3f}]]")
            rules["shrinkage w=0.5"] = 0.5 * B["B_flat"] + 0.5 * B["B_cond"]
        rows = [assess(k, vv, comp, alpha, d1a) for k, vv in rules.items()]
        t = pd.DataFrame(rows)
        t.insert(0, "alpha", alpha)
        t.insert(0, "series", label)
        ROWS_MAIN.append(t)

        cons = t[["rule", "mean_buf", "rate", "LR_uc", "p_uc", "LR_cc", "p_cc",
                  "DQ", "p_DQ", "tc_rate_lo", "tc_rate_hi", "tc_ratio",
                  "tc_n_lo", "tc_n_hi", "beta", "z_beta"]]
        stab = t[["rule", "peak_trough", "p95_p05", "pc1d", "pc5d", "pc30d",
                  "pc1d_stress", "pc5d_stress", "pc30d_stress"]]
        print(f"\n--- alpha {alpha:.0f}  CONSERVATIVENESS (Kupiec / Christoffersen / DQ / "
              f"vol-conditioned) ---")
        print(cons.round(3).to_string(index=False))
        print(f"\n--- alpha {alpha:.0f}  STABILITY (MVV 2014 measures, bp) ---")
        print(stab.round(3).to_string(index=False))
        print(f"    stressed days {t['stress_days'].iloc[0]} "
              f"({t['stress_share_%'].iloc[0]:.1f}% of sample), "
              f"threshold = mean + 1 sd of 90-day volatility")
        print(f"--- OVER-COLLATERALISATION: all rules matched at mean buffer "
              f"{target:.3f} bp except flat ({t['mean_buf'].iloc[0]:.3f}) and "
              f"conditional ({t['mean_buf'].iloc[1]:.3f}) ---")

full = pd.concat(ROWS_MAIN, ignore_index=True)
full.to_csv(LOGS + "/evaluation_table.csv", index=False)
print("\n\nwritten: logs/evaluation_table.csv")

print("\n" + "=" * 128)
print("HEADLINE ACROSS MARKETS, alpha 95: flat vs conditional")
print("=" * 128)
hl = full[(full.alpha == 95.0) & (full.rule.isin(["flat", "conditional w=1"]))]
print(hl[["series", "rule", "mean_buf", "rate", "tc_rate_lo", "tc_rate_hi",
          "tc_ratio", "z_beta", "p_cc", "p_DQ", "pc5d", "pc5d_stress"]]
      .round(3).to_string(index=False))
