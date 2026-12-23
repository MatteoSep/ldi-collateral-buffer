"""Figure 1 - the premise.  A fixed buffer has no well-defined confidence level.

CONSTRUCTION.  Both rules are calibrated to deliver EXACTLY the nominal
unconditional coverage, which is the most favourable possible calibration for
the flat rule: whatever is left on the picture is pure conditional
mis-specification, not a level error.  Breach probability is then read against
the volatility state.

The curves are fitted logits of the breach indicator on log volatility, which is
the same object as the beta reported throughout.  Bands are POINTWISE 2.5-97.5
percentiles from a moving-block bootstrap of the (hit, log-vol) pairs, block
length 63 non-overlapping windows, 800 replications.  The asymptotic band would
be about half as wide: both series are persistent and the textbook standard
error is understated by a factor of 1.1 to 2.0 (see placebo_critical_values).

Markers are empirical quintile frequencies with exact Clopper-Pearson intervals,
so the reader can see how thin the calm cells are.  Seed 42.
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import beta as beta_dist

from ldi_toolkit import (build_boe_panel, build_ecb_panel, build_gsw,
                         build_state, buffers, H)

rng = np.random.default_rng(42)
NB, LBLK = 800, 63


def logit_fit(y, x):
    X = np.column_stack([np.ones_like(x), x])
    b = np.zeros(2)
    for _ in range(200):
        p = 1 / (1 + np.exp(-X @ b))
        W = p * (1 - p)
        try:
            st = np.linalg.solve(X.T @ (X * W[:, None]), X.T @ (y - p))
        except np.linalg.LinAlgError:
            break
        b = b + st
        if np.max(np.abs(st)) < 1e-11:
            break
    return b


def curve_and_band(hits, lv, grid):
    b = logit_fit(hits.astype(float), lv)
    fit = 1 / (1 + np.exp(-(b[0] + b[1] * grid)))
    n = len(lv)
    nb = int(np.ceil(n / LBLK))
    draws = np.empty((NB, len(grid)))
    for i in range(NB):
        st = rng.integers(0, max(n - LBLK, 1), size=nb)
        idx = np.concatenate([np.arange(s, s + LBLK) for st_ in [0] for s in st])[:n]
        idx = idx[idx < n]
        bb = logit_fit(hits[idx].astype(float), lv[idx])
        draws[i] = 1 / (1 + np.exp(-(bb[0] + bb[1] * grid)))
    return fit, np.percentile(draws, [2.5, 97.5], axis=0), b


def cp(k, n, a=0.05):
    """Clopper-Pearson exact interval."""
    lo = 0.0 if k == 0 else beta_dist.ppf(a / 2, k, n - k + 1)
    hi = 1.0 if k == n else beta_dist.ppf(1 - a / 2, k + 1, n - k)
    return lo, hi


def rescale_to_coverage(b, f, p):
    lo, hi = 0.2, 6.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if (f > b * mid).mean() > p:
            lo = mid
        else:
            hi = mid
    return b * 0.5 * (lo + hi)


print("loading")
real = build_boe_panel("/mnt/project/GLC_Real_daily_data_*.xlsx", verbose=False)
nom = build_boe_panel("/mnt/project/GLC_Nominal_daily_data_*.xlsx", verbose=False)
ecb, gsw = build_ecb_panel(), build_gsw()
SER = {"UK 25y real": real[25.0].dropna(), "UK 25y nominal": nom[25.0].dropna(),
       "EUR AAA 30y": ecb[30.0].dropna(), "US 30y (GSW)": gsw["SVENY30"].dropna()}
ALPHA, P = 95.0, 0.05

DATA = {}
for lab, s in SER.items():
    st = build_state(s)
    B = buffers(st, ALPHA, gamma=None)
    f, v = B["fwd"].values[::H], B["vol"].values[::H]
    d = {"v": v, "lv": np.log(v)}
    for nm, col in [("flat", "B_flat"), ("cond", "B_cond")]:
        b = rescale_to_coverage(B[col].values[::H], f, P)
        d[nm] = (f > b).astype(int)
        d[nm + "_mean"] = float(b.mean())
    DATA[lab] = d
    print(f"  {lab:16s} n={len(f)}  flat rate {d['flat'].mean()*100:.2f}%  "
          f"cond rate {d['cond'].mean()*100:.2f}%")

plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.grid": True,
                     "grid.alpha": 0.25, "grid.linewidth": 0.4,
                     "axes.linewidth": 0.6})
fig, ax = plt.subplots(1, 2, figsize=(7.0, 3.0))

# ---- panel A
d = DATA["UK 25y real"]
grid = np.linspace(np.percentile(d["lv"], 2.5), np.percentile(d["lv"], 97.5), 160)
rows = []
for nm, ls, col, lab in [("flat", "-", "black", "flat buffer"),
                         ("cond", (0, (5, 2)), "0.35", "conditional buffer")]:
    fit, band, b = curve_and_band(d[nm], d["lv"], grid)
    ax[0].plot(np.exp(grid), fit * 100, ls=ls, color=col, lw=1.2, label=lab, zorder=3)
    ax[0].fill_between(np.exp(grid), band[0] * 100, band[1] * 100,
                       color=col, alpha=0.12, lw=0, zorder=1)
    q = pd.qcut(d["lv"], 5, labels=False)
    for i in range(5):
        m = q == i
        k, n = int(d[nm][m].sum()), int(m.sum())
        lo, hi = cp(k, n)
        xm = np.exp(np.median(d["lv"][m])) * (0.97 if nm == "flat" else 1.03)
        ax[0].errorbar(xm, k / n * 100, yerr=[[k / n * 100 - lo * 100],
                                              [hi * 100 - k / n * 100]],
                       fmt="o" if nm == "flat" else "s", ms=3.2, mfc="white",
                       mec=col, ecolor=col, elinewidth=0.6, capsize=1.6, zorder=4)
        rows.append(dict(series="UK 25y real", rule=nm, quintile=i + 1, n=n,
                         breaches=k, rate=k / n * 100, cp_lo=lo * 100, cp_hi=hi * 100))
ax[0].axhline(5.0, color="0.5", lw=0.7, ls=(0, (1, 1.6)), zorder=2)
ax[0].set_ylim(0, 26)
ax[0].annotate("nominal 5%", (0.985, 5.0), xycoords=("axes fraction", "data"),
               xytext=(0, 4), textcoords="offset points", fontsize=6.5,
               color="0.4", ha="right")
ax[0].set_xscale("log")
ax[0].set_xlabel("volatility state: lagged EWMA of daily changes (bp)")
ax[0].set_ylabel("probability the buffer is exhausted (%)")
ax[0].set_title("A. UK 25-year real, both rules at 5% average coverage",
                fontsize=7.5, loc="left")
ax[0].legend(frameon=False, fontsize=7, loc="upper left")

# ---- panel B
styles = {"UK 25y real": ("-", "o"), "UK 25y nominal": ((0, (5, 2)), "s"),
          "EUR AAA 30y": ((0, (1, 1.4)), "^"), "US 30y (GSW)": ((0, (4, 1.5, 1, 1.5)), "D")}
for lab in SER:
    d = DATA[lab]
    rel = d["lv"] - np.median(d["lv"])
    g = np.linspace(np.percentile(rel, 2), np.percentile(rel, 98), 140)
    b = logit_fit(d["flat"].astype(float), rel)
    ax[1].plot(np.exp(g), 100 / (1 + np.exp(-(b[0] + b[1] * g))),
               ls=styles[lab][0], color="0.2", lw=1.0, label=lab)
ax[1].axhline(5.0, color="0.5", lw=0.7, ls=(0, (1, 1.6)))
ax[1].annotate("nominal 5%", (0.985, 5.0), xycoords=("axes fraction", "data"),
               xytext=(0, 4), textcoords="offset points", fontsize=6.5,
               color="0.4", ha="right")
ax[1].set_xscale("log")
ax[1].set_xlabel("volatility state relative to its own median")
ax[1].set_ylabel("probability of exhaustion (%)")
ax[1].set_title("B. flat buffer, four markets", fontsize=7.5, loc="left")
ax[1].legend(frameon=False, fontsize=6.5, loc="upper left", handlelength=2.6)

fig.tight_layout(pad=0.6)
for ext in ["pdf", "png"]:
    fig.savefig(f"/home/claude/ldi/figures/fig01_premise.{ext}", dpi=300,
                bbox_inches="tight",
                metadata={"Title": "", "Author": "", "Subject": "",
                          "Keywords": "", "Creator": "", "Producer": "",
                          "CreationDate": None})
pd.DataFrame(rows).to_csv("/home/claude/ldi/logs/fig01_quintiles.csv", index=False)
print("\nwritten figures/fig01_premise.pdf and logs/fig01_quintiles.csv")
print(pd.DataFrame(rows).round(2).to_string(index=False))

print("\nimplied confidence level of the flat rule, UK 25y real, "
      "from the fitted logit:")
d = DATA["UK 25y real"]
b = logit_fit(d["flat"].astype(float), d["lv"])
for q, nm in [(10, "calm decile"), (50, "median"), (90, "stressed decile")]:
    lv = np.percentile(d["lv"], q)
    pr = 1 / (1 + np.exp(-(b[0] + b[1] * lv)))
    print(f"  {nm:16s} vol {np.exp(lv):6.2f} bp/day -> exhaustion "
          f"{pr*100:5.2f}%  = confidence {100-pr*100:5.2f}%")
