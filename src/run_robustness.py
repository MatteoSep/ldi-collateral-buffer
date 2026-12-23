"""Robustness.  Twelve axes.  The question in every one is the same: does the
flat rule still fail conditional coverage and the conditional rule still pass?

R1  horizon h in {3, 5, 10} business days
R2  EWMA decay lambda in {0.94, 0.97, 0.99}, reported with its ENS
R3  tenor: 20y and 25y, real and nominal
R4  subperiods: 2003-07, 2008-14, 2015-21, 2022-26
R5  PHASE of the non-overlapping partition.  B[::h] is one of h possible
    partitions and nothing forces the results to be the same across them.
    This is the axis that is usually forgotten.
R6  excluding the September-November 2022 episode from the evaluation, and
    excluding everything from September 2022 onwards
R7  burn-in in {750, 1250, 2500}
R8  block length in the bootstrap in {10, 21, 42, 63}
R9  OIS curve, post-2016 only
R10 stress threshold k in {0.5, 1.0, 1.5} standard deviations, for the MVV
    stressed procyclicality measure
R11 rolling 10-year window instead of expanding, which is the Bank of England's
    own stated lookback and therefore the closest analogue to the calibration
    actually in force
R12 volatility terciles defined on an expanding basis rather than full-sample,
    removing the one in-sample element left in the diagnostic

Rules are reported RAW, not rescaled, with their mean buffers shown, so the
reader can see the cost difference directly.  The equal-coverage and equal-cost
normalisations are in run_frontier.py and give the same qualitative answer.
"""
import numpy as np
import pandas as pd

from ldi_toolkit import (build_boe_panel, build_state, buffers, block_bootstrap_q,
                         BURN, LAM)
from evaluation import (procyclicality, coverage_logit, terciles, christoffersen,
                        dq_test, vol90)

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)


def assess(state, d1, alpha=95.0, h=5, lam=LAM, burn=BURN, phase=0,
           drop=None, roll=None, tercile="full"):
    """One robustness cell.  Returns flat and conditional side by side."""
    B = buffers(state, alpha, gamma=None, h=h, burn=burn) if roll is None \
        else _rolling_buffers(state, alpha, h, burn, roll)
    if drop is not None:
        B = B[~((B.index >= drop[0]) & (B.index <= drop[1]))]
    d1a = np.asarray(d1.reindex(B.index), float)
    p = 1 - alpha / 100.0
    sl = slice(phase, None, h)
    f, v = B["fwd"].values[sl], B["vol"].values[sl]
    out = {}
    for nm, col in [("flat", "B_flat"), ("cond", "B_cond")]:
        b = B[col].values[sl]
        hits = (f > b).astype(int)
        lg = coverage_logit(hits, np.log(v))
        if tercile == "full":
            tc = terciles(hits, v)
        else:
            lo, hi = [], []
            for i in range(len(v)):
                if i < 60:
                    continue
                t1, t2 = np.percentile(v[:i], [33.3, 66.7])
                if v[i] <= t1:
                    lo.append(hits[i])
                elif v[i] >= t2:
                    hi.append(hits[i])
            tc = dict(rate_lo=np.mean(lo) * 100, rate_hi=np.mean(hi) * 100,
                      n_lo=int(np.sum(lo)), n_hi=int(np.sum(hi)),
                      ratio=np.mean(hi) / np.mean(lo) if np.mean(lo) > 0 else np.inf)
        cc = christoffersen(hits, p)
        pc = procyclicality(B[col].values, d1a)
        out[nm] = dict(buf=float(B[col].mean()), rate=cc["rate"],
                       beta=lg["beta"], z=lg["z"], ratio=tc["ratio"],
                       n_lo=tc["n_lo"], n_hi=tc["n_hi"],
                       p_cc=cc["p_cc"],
                       p_DQ=dq_test(hits, b, p)["p_DQ"], pc5d=pc["pc5d"])
    out["n_win"] = len(f)
    return out


def _rolling_buffers(state, alpha, h, burn, win):
    """R11: rolling window of `win` observations instead of expanding."""
    v, f = state["vol"].values, state["fwd"].values
    z = f / (v * np.sqrt(h))
    n = len(v)
    bf, bc = np.full(n, np.nan), np.full(n, np.nan)
    for i in range(max(burn, win), n):
        j = i - h + 1
        lo = max(0, j - win)
        bf[i] = np.percentile(f[lo:j], alpha)
        bc[i] = np.percentile(z[lo:j], alpha) * v[i] * np.sqrt(h)
    out = pd.DataFrame({"vol": v, "fwd": f, "B_flat": bf, "B_cond": bc},
                       index=state.index)
    return out.dropna()


def row(tag, r):
    fl, cn = r["flat"], r["cond"]
    return dict(variant=tag, n_win=r["n_win"],
                flat_buf=fl["buf"], flat_rate=fl["rate"], flat_beta=fl["beta"],
                flat_z=fl["z"], flat_ratio=fl["ratio"],
                flat_nlo=fl["n_lo"], flat_nhi=fl["n_hi"], flat_pDQ=fl["p_DQ"],
                cond_buf=cn["buf"], cond_rate=cn["rate"], cond_beta=cn["beta"],
                cond_z=cn["z"], cond_ratio=cn["ratio"],
                cond_nlo=cn["n_lo"], cond_nhi=cn["n_hi"], cond_pDQ=cn["p_DQ"],
                cost=cn["buf"] / fl["buf"], flat_pc5d=fl["pc5d"],
                cond_pc5d=cn["pc5d"],
                VERDICT="holds" if (abs(fl["z"]) > 1.96 and abs(cn["z"]) < 1.96)
                else ("flat n.s." if abs(fl["z"]) <= 1.96 else "cond rejected"))


print("loading panels")
real = build_boe_panel("/mnt/project/GLC_Real_daily_data_*.xlsx", verbose=False)
nom = build_boe_panel("/mnt/project/GLC_Nominal_daily_data_*.xlsx", verbose=False)
ois = build_boe_panel("/mnt/project/OIS_daily_data_*.xlsx", verbose=False)

S = real[25.0].dropna()
BASE_state = build_state(S, lam=LAM, h=5)
BASE_d1 = S.diff().dropna().mul(100).reindex(BASE_state.index)
rows = [row("BASE  UK 25y real, h=5, lam=0.97, expanding",
            assess(BASE_state, BASE_d1))]

# R1 horizon
for h in [3, 10]:
    st = build_state(S, lam=LAM, h=h)
    d1 = S.diff().dropna().mul(100).reindex(st.index)
    rows.append(row(f"R1  horizon h={h}", assess(st, d1, h=h)))

# R2 lambda
for lam in [0.94, 0.99]:
    st = build_state(S, lam=lam, h=5)
    d1 = S.diff().dropna().mul(100).reindex(st.index)
    ensv = {0.94: 43.9, 0.97: 89.2, 0.99: 270.5}[lam]
    rows.append(row(f"R2  lambda={lam} (ENS {ensv:.0f})", assess(st, d1)))

# R3 tenor
for lab, ser in [("UK 20y real", real[20.0]), ("UK 20y nominal", nom[20.0]),
                 ("UK 25y nominal", nom[25.0])]:
    s2 = ser.dropna()
    st = build_state(s2)
    d1 = s2.diff().dropna().mul(100).reindex(st.index)
    rows.append(row(f"R3  {lab}", assess(st, d1)))

# R4 subperiods
for a, b in [("2003", "2007"), ("2008", "2014"), ("2015", "2021"), ("2022", "2026")]:
    st = BASE_state
    sub = st.loc[a:b]
    if len(sub) < 300:
        continue
    B = buffers(st, 95.0, gamma=None)
    Bs = B.loc[a:b]
    d1s = np.asarray(BASE_d1.reindex(Bs.index), float)
    r = {"n_win": len(Bs[::5])}
    for nm, col in [("flat", "B_flat"), ("cond", "B_cond")]:
        f, v, bb = Bs["fwd"].values[::5], Bs["vol"].values[::5], Bs[col].values[::5]
        hits = (f > bb).astype(int)
        lg = coverage_logit(hits, np.log(v)); tc = terciles(hits, v)
        cc = christoffersen(hits, 0.05)
        r[nm] = dict(buf=float(Bs[col].mean()), rate=cc["rate"], beta=lg["beta"],
                     z=lg["z"], ratio=tc["ratio"], n_lo=tc["n_lo"], n_hi=tc["n_hi"],
                     p_cc=cc["p_cc"], p_DQ=dq_test(hits, bb, 0.05)["p_DQ"],
                     pc5d=procyclicality(Bs[col].values, d1s)["pc5d"])
    rows.append(row(f"R4  subperiod {a}-{b}", r))

# R5 phase of the non-overlapping partition
for ph in range(5):
    rows.append(row(f"R5  phase {ph}/5", assess(BASE_state, BASE_d1, phase=ph)))

# R6 crisis exclusion
rows.append(row("R6  drop Sep-Nov 2022",
                assess(BASE_state, BASE_d1,
                       drop=(pd.Timestamp("2022-09-01"), pd.Timestamp("2022-11-30")))))
rows.append(row("R6  drop everything from Sep 2022",
                assess(BASE_state, BASE_d1,
                       drop=(pd.Timestamp("2022-09-01"), pd.Timestamp("2030-01-01")))))

# R7 burn-in
for bn in [750, 2500]:
    rows.append(row(f"R7  burn-in {bn}", assess(BASE_state, BASE_d1, burn=bn)))

# R11 rolling window
for win in [2520, 1260]:
    rows.append(row(f"R11 rolling {win//252}y window", assess(BASE_state, BASE_d1, roll=win)))

# R12 expanding terciles
rows.append(row("R12 expanding terciles", assess(BASE_state, BASE_d1, tercile="exp")))

# R9 OIS post-2016
o = ois[25.0].dropna() if 25.0 in ois.columns else ois[ois.columns.max()].dropna()
sto = build_state(o)
d1o = o.diff().dropna().mul(100).reindex(sto.index)
rows.append(row(f"R9  OIS {ois.columns.max():.0f}y, N={len(sto)}, burn 500",
                assess(sto, d1o, burn=500)))

T = pd.DataFrame(rows)
T.to_csv("/home/claude/ldi/logs/robustness.csv", index=False)
show = ["variant", "n_win", "flat_buf", "flat_rate", "flat_z", "flat_ratio",
        "flat_nlo", "flat_nhi", "cond_buf", "cond_rate", "cond_z", "cond_ratio",
        "cond_nlo", "cond_nhi", "cost", "flat_pc5d", "cond_pc5d", "VERDICT"]
print("\n" + "=" * 240)
print("ROBUSTNESS.  z is the logit slope t-statistic; |z| > 1.96 rejects correct")
print("conditional coverage.  VERDICT 'holds' means flat rejected AND conditional not.")
print("=" * 240)
print(T[show].round(3).to_string(index=False))
print(f"\n  verdict counts: {T.VERDICT.value_counts().to_dict()}")

# R8 block length, and R10 stress threshold: separate, they measure other things
print("\n" + "=" * 100)
print("R8  block bootstrap length: 95% CI on the unconditional 5-day quantile")
print("=" * 100)
x = np.asarray((S.diff(5).dropna() * 100), float)
for L in [10, 21, 42, 63]:
    for a in [95.0, 99.0, 99.8]:
        q, ci = block_bootstrap_q(x, a, L=L, B=1000)
        print(f"  L={L:>3d}  alpha={a:>5.1f}  q={q:>7.2f} bp  "
              f"CI [{ci[0]:>7.2f}, {ci[1]:>7.2f}]  width {ci[1]-ci[0]:>6.2f} bp "
              f"({(ci[1]-ci[0])/q*100:>5.1f}% of the estimate)")

print("\n" + "=" * 100)
print("R10 stress threshold for the MVV stressed procyclicality measure")
print("=" * 100)
B = buffers(BASE_state, 95.0, gamma=None)
d1a = np.asarray(BASE_d1.reindex(B.index), float)
for k in [0.5, 1.0, 1.5]:
    pf = procyclicality(B["B_flat"].values, d1a, stress_k=k)
    pc = procyclicality(B["B_cond"].values, d1a, stress_k=k)
    print(f"  k={k:.1f}  stressed {pf['stress_share_%']:>5.1f}% of days   "
          f"flat pc5d_stress {pf['pc5d_stress']:>6.2f}   "
          f"conditional pc5d_stress {pc['pc5d_stress']:>6.2f} bp")
