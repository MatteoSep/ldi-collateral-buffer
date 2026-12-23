"""The coverage-procyclicality frontier, at constant mean buffer.

CONSTRUCTION.  The shrinkage family B_w = (1-w) B_flat + w B_cond has a mean
that RISES with w.  Plotting coverage against procyclicality along that family
without correction collapses a three-dimensional trade-off onto two axes and
flatters the conditional end: part of its coverage gain is simply bought with a
bigger buffer.  ESMA's own taxonomy (CP 91-372-1975 sections 47-51) names the
third dimension explicitly - over-collateralisation - so it must be held fixed.

Every rule is therefore rescaled by a constant so that its mean buffer equals the
mean buffer of the FLAT rule at the same alpha.  The frontier then answers the
policy question: at the same average capital cost as the regime in force, what
conditional coverage can be bought and at what procyclicality?

AXES
  vertical    logit slope beta of the breach indicator on log volatility.
              beta = 0 is correct conditional coverage.  Always defined, has a
              standard error, and the tercile ratio is recoverable from it.
  horizontal  the 5-day procyclicality measure of Murphy, Vasios and Vause
              (2014), FSP 29 section 2: the largest increase in the requirement
              over 5 business days, in basis points.  Five days is also TPR's
              recapitalisation window.

Seed 42.  matplotlib 3.10.8, numpy 2.4.4, pandas 3.0.2, scipy 1.17.1.
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ldi_toolkit import (build_boe_panel, build_ecb_panel, build_gsw,
                         build_state, buffers, fit_gamma_expanding, H)
from evaluation import (procyclicality, coverage_logit, terciles, christoffersen,
                        dq_test)

pd.set_option("display.width", 200)
WGRID = np.round(np.arange(0.0, 1.0001, 0.05), 4)


def frontier(state, d1, alpha, gamma=None, target=None, norm="cost"):
    """Rules rescaled to a common reference, then measured.

    norm='cost'     every rule rescaled so its MEAN BUFFER equals the flat
                    rule's: holds ESMA's over-collateralisation dimension fixed
                    and asks what conditioning can be bought at constant capital.
    norm='coverage' every rule rescaled so its realised UNCONDITIONAL breach
                    rate equals the nominal 1-alpha: holds ESMA's
                    conservativeness dimension fixed and asks what conditioning
                    costs at constant delivered confidence level.
    Both are legitimate; the conclusion must not depend on which is chosen, so
    both are computed and the invariance is checked rather than assumed.
    """
    B = buffers(state, alpha, gamma=gamma)
    d1a = np.asarray(d1.reindex(B.index), float)
    p = 1 - alpha / 100.0
    ref = B["B_flat"].mean() if target is None else target
    v = B["vol"].values[::H]
    f = B["fwd"].values[::H]
    rows = []
    fam = [(f"w={w:.2f}", (1 - w) * B["B_flat"] + w * B["B_cond"]) for w in WGRID]
    if gamma is not None:
        fam.append(("power", B["B_pow"]))
    for name, bb in fam:
        if norm == "cost":
            bb = bb * (ref / bb.mean())        # hold over-collateralisation fixed
        else:                                   # hold conservativeness fixed
            lo, hi = 0.2, 6.0
            for _ in range(60):
                mid = 0.5 * (lo + hi)
                r = (f > np.asarray(bb * mid)[::H]).mean()
                if r > p:
                    lo = mid
                else:
                    hi = mid
            bb = bb * 0.5 * (lo + hi)
        hits = (f > np.asarray(bb)[::H]).astype(int)
        lg = coverage_logit(hits, np.log(v))
        tc = terciles(hits, v)
        cc = christoffersen(hits, p)
        pc = procyclicality(bb, d1a)
        rows.append(dict(rule=name, w=float(name[2:]) if name.startswith("w=") else np.nan,
                         mean_buf=float(bb.mean()), rate=cc["rate"],
                         p_uc=cc["p_uc"], p_cc=cc["p_cc"],
                         p_DQ=dq_test(hits, np.asarray(bb)[::H], p)["p_DQ"],
                         beta=lg["beta"], se=lg["se"], z=lg["z"],
                         ratio=tc["ratio"], n_lo=tc["n_lo"], n_hi=tc["n_hi"],
                         pc1d=pc["pc1d"], pc5d=pc["pc5d"], pc30d=pc["pc30d"],
                         pc5d_stress=pc["pc5d_stress"],
                         peak_trough=pc["peak_trough"], p95_p05=pc["p95_p05"]))
    return pd.DataFrame(rows)


print("loading")
real = build_boe_panel("/mnt/project/GLC_Real_daily_data_*.xlsx", verbose=False)
nom = build_boe_panel("/mnt/project/GLC_Nominal_daily_data_*.xlsx", verbose=False)
ecb = build_ecb_panel()
gsw = build_gsw()
SER = {"UK 25y real": real[25.0].dropna(), "UK 25y nominal": nom[25.0].dropna(),
       "EUR AAA 30y": ecb[30.0].dropna(), "US 30y (GSW)": gsw["SVENY30"].dropna()}

OUT = {}
for lab, s in SER.items():
    st = build_state(s)
    d1 = s.diff().dropna().mul(100).reindex(st.index)
    g = fit_gamma_expanding(st, alpha=95.0) if lab == "UK 25y real" else None
    for a in ([95.0, 99.0] if lab == "UK 25y real" else [95.0]):
        for nm in ["cost", "coverage"]:
            fr = frontier(st, d1, a, gamma=g if a == 95.0 else None, norm=nm)
            OUT[(lab, a, nm)] = fr
        fr = OUT[(lab, a, "cost")]
        print(f"\n{'='*110}\n{lab}  alpha {a:.0f}  "
              f"(all rules rescaled to mean buffer {fr.mean_buf.iloc[0]:.3f} bp)\n{'='*110}")
        print(fr[["rule", "mean_buf", "rate", "beta", "z", "ratio", "n_lo", "n_hi",
                  "p_cc", "p_DQ", "pc1d", "pc5d", "pc30d", "peak_trough"]]
              .round(3).to_string(index=False))

allf = pd.concat([v.assign(series=k[0], alpha=k[1], norm=k[2])
                  for k, v in OUT.items()], ignore_index=True)
allf.to_csv("/home/claude/ldi/logs/frontier_data.csv", index=False)
print("\nwritten logs/frontier_data.csv")

# ------------------------------------------------------------------ figure
plt.rcParams.update({"font.size": 8, "font.family": "serif",
                     "axes.grid": True, "grid.alpha": 0.25,
                     "grid.linewidth": 0.4, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6})
fig, ax = plt.subplots(1, 2, figsize=(7.0, 3.1))

# panel A: UK 25y real, alpha 95, annotated
f0 = OUT[("UK 25y real", 95.0, "coverage")]
fw = f0[f0.rule.str.startswith("w=")].sort_values("w")
ax[0].plot(fw.pc5d, fw.beta, "-", color="0.25", lw=1.0, zorder=2)
ax[0].scatter(fw.pc5d, fw.beta, s=9, facecolors="white", edgecolors="0.25",
              lw=0.6, zorder=3)
ax[0].axhline(0.0, color="0.55", lw=0.6, ls=(0, (4, 3)), zorder=1)
for w, mk, txt, xy in [(0.0, "s", "flat rule ($w=0$)", (9, -1)),
                       (1.0, "o", "conditional ($w=1$)", (-64, 9))]:
    r = fw[np.isclose(fw.w, w)].iloc[0]
    ax[0].scatter(r.pc5d, r.beta, s=32, marker=mk, color="black", zorder=4)
    ax[0].annotate(txt, (r.pc5d, r.beta), textcoords="offset points",
                   xytext=xy, fontsize=7)
pw = f0[f0.rule == "power"]
if len(pw):
    ax[0].scatter(pw.pc5d, pw.beta, s=32, marker="^", facecolors="white",
                  edgecolors="black", lw=0.9, zorder=4)
    ax[0].annotate("power rule", (pw.pc5d.iloc[0], pw.beta.iloc[0]),
                   textcoords="offset points", xytext=(4, -9), fontsize=7)
ax[0].set_xlabel("procyclicality: largest 5-day rise in required buffer (bp)")
ax[0].set_ylabel(r"conditional coverage: logit slope $\beta$ on $\log$ volatility")
ax[0].set_title("A. UK 25-year real, 95% level, equal delivered coverage",
                fontsize=7.5, loc="left")
for w, xy in [(0.0, (9, -20)), (1.0, (-64, -10))]:
    r = fw[np.isclose(fw.w, w)].iloc[0]
    ax[0].annotate(f"mean {r.mean_buf:.2f} bp, rate {r.rate:.2f}%",
                   (r.pc5d, r.beta), textcoords="offset points",
                   xytext=xy, fontsize=6, color="0.35")
ax[0].set_ylim(-0.22, 1.98)
ax[0].set_xlim(-3.5, 62)

# panel B: all four markets
styles = {"UK 25y real": ("-", "o"), "UK 25y nominal": ((0, (5, 2)), "s"),
          "EUR AAA 30y": ((0, (1, 1.4)), "^"), "US 30y (GSW)": ((0, (4, 1.5, 1, 1.5)), "D")}
for lab in SER:
    f = OUT[(lab, 95.0, "coverage")]
    f = f[f.rule.str.startswith("w=")].sort_values("w")
    ls, mk = styles[lab]
    ax[1].plot(f.pc5d, f.beta, ls=ls, color="0.2", lw=0.9, label=lab)
    ax[1].scatter(f.pc5d.iloc[[0, -1]], f.beta.iloc[[0, -1]], s=16, marker=mk,
                  facecolors="white", edgecolors="0.2", lw=0.7, zorder=3)
ax[1].axhline(0.0, color="0.55", lw=0.6, ls=(0, (4, 3)))
ax[1].set_xscale("log")
ax[1].set_xlabel("procyclicality, 5-day measure (bp, log scale)")
ax[1].set_ylabel(r"$\beta$")
ax[1].set_title("B. four markets, same construction", fontsize=7.5, loc="left")
ax[1].legend(frameon=False, fontsize=6.5, loc="upper right", handlelength=2.6)
fig.tight_layout(pad=0.6)
for ext in ["pdf", "png"]:
    fig.savefig(f"/home/claude/ldi/figures/fig02_frontier.{ext}", dpi=300,
                bbox_inches="tight",
                metadata={"Title": "", "Author": "", "Subject": "",
                          "Keywords": "", "Creator": "", "Producer": "",
                          "CreationDate": None})
print("written figures/fig02_frontier.pdf and .png")

print("\n" + "=" * 110)
print("IS THE FRONTIER MONOTONE?  checked, because a non-monotone frontier has")
print("no interior optimum and the whole framing would be wrong.")
print("=" * 110)
for (lab, a, nm), f in OUT.items():
    fw = f[f.rule.str.startswith("w=")].sort_values("w")
    db, dp = np.diff(fw.beta.values), np.diff(fw.pc5d.values)
    vb, vp = int((db > 1e-12).sum()), int((dp < -1e-12).sum())
    print(f"  {lab:16s} a{a:.0f} {nm:8s}:  beta up-steps {vb:>2d}/{len(db)}   "
          f"pc5d down-steps {vp:>2d}/{len(dp)}   "
          f"beta {fw.beta.iloc[0]:+.3f} -> {fw.beta.iloc[-1]:+.3f}   "
          f"pc5d {fw.pc5d.iloc[0]:5.2f} -> {fw.pc5d.iloc[-1]:6.2f} bp   "
          f"max up-step {db.max() if len(db) else 0:+.4f}")
