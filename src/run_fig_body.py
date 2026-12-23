"""Body figure and its appendix companion, rebuilt from the frozen inputs.

WHY.  The seven-page constraint is binding: two full-width two-panel figures plus
a table consume about 1.8 pages of a 7-page body, which does not leave room for
the prose of sections 5 to 7.  The corpus median for a winning paper is one
figure and one table in the body.

This script therefore emits TWO figures from exactly the same computations that
produced fig01_premise and fig02_frontier:

  fig_body.pdf    panel A = the premise (UK 25y real, both rules at equal
                  delivered coverage);  panel B = the frontier (UK 25y real).
                  This is the single body figure.
  fig_appx_markets.pdf   the four-market versions of both, for the appendix.

NO NEW EMPIRICS.  The premise panel re-runs the same seeded bootstrap as
run_fig01.py (seed 42, 63-window blocks, 800 replications) and the frontier
panel reads logs/frontier_data.csv, which is bit-identical to the frozen file.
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
# Anonymity: matplotlib stamps its own /Creator, /Producer and /CreationDate
# inside every figure PDF.  Those live in the embedded XObject, not in the
# document Info dictionary, so neither \hypersetup{} nor `exiftool -all=` on the
# final file removes them.  They are scrubbed at source instead.
CLEAN = {"Title": "", "Author": "", "Subject": "", "Keywords": "",
         "Creator": "", "Producer": "", "CreationDate": None}

NB, LBLK = 800, 63
FIGDIR = "/home/claude/ldi/figures"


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
        idx = np.concatenate([np.arange(s, s + LBLK) for s in st])[:n]
        idx = idx[idx < n]
        bb = logit_fit(hits[idx].astype(float), lv[idx])
        draws[i] = 1 / (1 + np.exp(-(bb[0] + bb[1] * grid)))
    return fit, np.percentile(draws, [2.5, 97.5], axis=0), b


def cp(k, n, a=0.05):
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
    B = buffers(build_state(s), ALPHA, gamma=None)
    f, v = B["fwd"].values[::H], B["vol"].values[::H]
    d = {"v": v, "lv": np.log(v)}
    for nm, col in [("flat", "B_flat"), ("cond", "B_cond")]:
        b = rescale_to_coverage(B[col].values[::H], f, P)
        d[nm] = (f > b).astype(int)
    DATA[lab] = d
    print(f"  {lab:16s} n={len(f)}  flat {d['flat'].mean()*100:.2f}%  "
          f"cond {d['cond'].mean()*100:.2f}%")

FR = pd.read_csv("/home/claude/ldi/logs/frontier_data.csv")
FR = FR[(FR.norm == "coverage") & (FR.alpha == 95.0)]

plt.rcParams.update({"font.size": 7.5, "font.family": "serif", "axes.grid": True,
                     "grid.alpha": 0.22, "grid.linewidth": 0.35,
                     "axes.linewidth": 0.55, "xtick.major.width": 0.55,
                     "ytick.major.width": 0.55})

PLAIN = matplotlib.ticker.FuncFormatter(
    lambda x, _: f"{x:g}" if x >= 1 else f"{x:.1f}".rstrip("0").rstrip("."))


def premise_panel(ax, lab, legend=True):
    d = DATA[lab]
    grid = np.linspace(np.percentile(d["lv"], 2.5),
                       np.percentile(d["lv"], 97.5), 160)
    for nm, ls, col, txt, mk in [("flat", "-", "black", "flat buffer", "o"),
                                 ("cond", (0, (5, 2)), "0.40",
                                  "conditional buffer", "s")]:
        fit, band, _ = curve_and_band(d[nm], d["lv"], grid)
        ax.plot(np.exp(grid), fit * 100, ls=ls, color=col, lw=1.15,
                label=txt, zorder=3)
        ax.fill_between(np.exp(grid), band[0] * 100, band[1] * 100,
                        color=col, alpha=0.11, lw=0, zorder=1)
        q = pd.qcut(d["lv"], 5, labels=False)
        for i in range(5):
            m = q == i
            k, n = int(d[nm][m].sum()), int(m.sum())
            lo, hi = cp(k, n)
            xm = np.exp(np.median(d["lv"][m])) * (0.97 if nm == "flat" else 1.03)
            ax.errorbar(xm, k / n * 100,
                        yerr=[[k / n * 100 - lo * 100], [hi * 100 - k / n * 100]],
                        fmt=mk, ms=3.0, mfc="white", mec=col, ecolor=col,
                        elinewidth=0.55, capsize=1.5, zorder=4)
    ax.axhline(5.0, color="0.5", lw=0.7, ls=(0, (1, 1.6)), zorder=2)
    ax.annotate("nominal 5%", (0.015, 5.0), xycoords=("axes fraction", "data"),
                xytext=(0, 3), textcoords="offset points", fontsize=6.3,
                color="0.4", ha="left")
    ax.set_ylim(0, 26)
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(PLAIN)
    ax.xaxis.set_minor_formatter(PLAIN)
    ax.tick_params(axis="x", which="minor", labelsize=6.0)
    ax.set_xlabel("volatility state: lagged EWMA of daily changes (bp)")
    ax.set_ylabel("probability of exhaustion over 5 days (%)")
    if legend:
        ax.legend(frameon=False, fontsize=6.8, loc="upper left")


def frontier_panel(ax, lab):
    f0 = FR[FR.series == lab]
    fw = f0[f0.rule.str.startswith("w=")].sort_values("w")
    ax.plot(fw.pc5d, fw.beta, "-", color="0.25", lw=1.0, zorder=2)
    ax.scatter(fw.pc5d, fw.beta, s=8, facecolors="white", edgecolors="0.25",
               lw=0.55, zorder=3)
    ax.axhline(0.0, color="0.55", lw=0.6, ls=(0, (4, 3)), zorder=1)
    for w, mk, txt, off, ha in [(0.0, "s", "flat rule ($w=0$)", (7, -2), "left"),
                                (1.0, "o", "conditional ($w=1$)", (-4, 13), "right")]:
        r = fw[np.isclose(fw.w, w)].iloc[0]
        ax.scatter(r.pc5d, r.beta, s=28, marker=mk, color="black", zorder=4)
        ax.annotate(txt, (r.pc5d, r.beta), xytext=off,
                    textcoords="offset points", fontsize=6.8, ha=ha)
    pw = f0[f0.rule == "power"]
    if len(pw):
        r = pw.iloc[0]
        ax.scatter(r.pc5d, r.beta, s=26, marker="^", facecolors="white",
                   edgecolors="black", lw=0.8, zorder=4)
        ax.annotate("power rule", (r.pc5d, r.beta), xytext=(9, 7),
                    textcoords="offset points", fontsize=6.8, ha="left")
    ax.set_xlabel("procyclicality: largest 5-day rise in the buffer (bp)")
    ax.set_ylabel(r"conditional coverage: logit slope $\beta$")


# --------------------------------------------------------------- body figure
fig, ax = plt.subplots(1, 2, figsize=(6.9, 2.85))
premise_panel(ax[0], "UK 25y real")
ax[0].set_title("A. the premise: delivered coverage by volatility state",
                fontsize=7.3, loc="left")
frontier_panel(ax[1], "UK 25y real")
ax[1].set_title("B. the frontier: what conditioning costs", fontsize=7.3,
                loc="left")
fig.tight_layout(pad=0.5, w_pad=1.4)
for ext in ["pdf", "png"]:
    fig.savefig(f"{FIGDIR}/fig_body.{ext}", dpi=300,
                bbox_inches="tight", metadata=CLEAN)
plt.close(fig)
print("written figures/fig_body.pdf")

# ----------------------------------------------------------- appendix figure
styles = {"UK 25y real": "-", "UK 25y nominal": (0, (5, 2)),
          "EUR AAA 30y": (0, (1, 1.4)), "US 30y (GSW)": (0, (4, 1.5, 1, 1.5))}
mk = {"UK 25y real": "o", "UK 25y nominal": "s", "EUR AAA 30y": "^",
      "US 30y (GSW)": "D"}
fig, ax = plt.subplots(1, 2, figsize=(6.9, 2.85))
for lab in SER:
    d = DATA[lab]
    rel = d["lv"] - np.median(d["lv"])
    g = np.linspace(np.percentile(rel, 2), np.percentile(rel, 98), 140)
    b = logit_fit(d["flat"].astype(float), rel)
    ax[0].plot(np.exp(g), 100 / (1 + np.exp(-(b[0] + b[1] * g))),
               ls=styles[lab], color="0.2", lw=1.0, label=lab)
ax[0].axhline(5.0, color="0.5", lw=0.7, ls=(0, (1, 1.6)))
ax[0].annotate("nominal 5%", (0.985, 5.0), xycoords=("axes fraction", "data"),
               xytext=(0, 3), textcoords="offset points", fontsize=6.3,
               color="0.4", ha="right")
ax[0].set_xscale("log")
ax[0].xaxis.set_major_formatter(PLAIN)
ax[0].xaxis.set_minor_formatter(PLAIN)
ax[0].tick_params(axis="x", which="minor", labelsize=6.0)
ax[0].set_xlabel("volatility state relative to its own median")
ax[0].set_ylabel("probability of exhaustion (%)")
ax[0].set_title("A. flat buffer, four markets", fontsize=7.3, loc="left")
ax[0].legend(frameon=False, fontsize=6.3, loc="upper left", handlelength=2.6)

for lab in SER:
    f0 = FR[FR.series == lab]
    fw = f0[f0.rule.str.startswith("w=")].sort_values("w")
    ax[1].plot(fw.pc5d, fw.beta, ls=styles[lab], color="0.2", lw=1.0, label=lab)
    for w, m in [(0.0, "s"), (1.0, "o")]:
        r = fw[np.isclose(fw.w, w)].iloc[0]
        ax[1].scatter(r.pc5d, r.beta, s=20, marker=mk[lab], facecolors="white",
                      edgecolors="0.2", lw=0.7, zorder=4)
ax[1].axhline(0.0, color="0.55", lw=0.6, ls=(0, (4, 3)))
ax[1].set_xscale("log")
ax[1].xaxis.set_major_formatter(PLAIN)
ax[1].set_xlabel("procyclicality, 5-day measure (bp, log scale)")
ax[1].set_ylabel(r"$\beta$")
ax[1].set_title("B. frontier, four markets", fontsize=7.3, loc="left")
ax[1].legend(frameon=False, fontsize=6.3, loc="lower left", handlelength=2.6)
fig.tight_layout(pad=0.5, w_pad=1.4)
for ext in ["pdf", "png"]:
    fig.savefig(f"{FIGDIR}/fig_appx_markets.{ext}", dpi=300,
                bbox_inches="tight", metadata=CLEAN)
print("written figures/fig_appx_markets.pdf")
