"""Emit the appendix LaTeX tables directly from the frozen CSVs.

WHY THIS FILE EXISTS.  Every number in the appendix must be traceable to a log,
and hand-transcribing forty rows of results into LaTeX is the single most likely
place for a silent error to enter the paper.  Nothing here recomputes anything:
each table is a formatting of `logs/*.csv` exactly as written by the Phase-2
runners.

Writes to paper/tables/*.tex, one file per table, \\input by paper.tex.
"""
import pathlib
import numpy as np
import pandas as pd

LOGS = pathlib.Path("/home/claude/ldi/logs")
OUT = pathlib.Path("/home/claude/ldi/paper/tables")
OUT.mkdir(parents=True, exist_ok=True)


SHORT = {"flat": "flat",
         "conditional w=1": r"cond.\ $w{=}1$",
         "power (gamma OOS)": r"power, $\gamma$ OOS",
         "power, gamma OOS": r"power, $\gamma$ OOS",
         "power, gamma in-sample 0.85": r"power, $\gamma$ in-sample",
         "shrinkage w=0.629 (matched)": r"shrink.\ $w{=}0.629$",
         "shrinkage w=0.899 (matched)": r"shrink.\ $w{=}0.899$",
         "shrinkage w=0.980 (matched)": r"shrink.\ $w{=}0.980$",
         "shrinkage w=0.5": r"shrink.\ $w{=}0.5$",
         "shrinkage MATCHED w=0.629": r"shrink.\ matched $w{=}0.629$",
         "cond": "conditional"}


def rule(s):
    return SHORT.get(str(s).strip(), esc(s))


def esc(s):
    return (str(s).replace("&", "\\&").replace("%", "\\%").replace("_", "\\_")
            .replace("=", "$=$"))


def num(x, d=3, dash="---"):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return dash
    s = f"{x:.{d}f}"
    return s.replace("-", "$-$")


def pval(p):
    if not np.isfinite(p):
        return "---"
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def write(name, body):
    (OUT / f"{name}.tex").write_text(body)
    print(f"  wrote tables/{name}.tex")


# ---------------------------------------------------------------- Appendix C
ev = pd.read_csv(LOGS / "evaluation_table.csv")
rows = []
for (ser, a), g in ev.groupby(["series", "alpha"], sort=False):
    first = True
    for _, r in g.iterrows():
        lab = esc(ser) if first else ""
        al = f"{a:.0f}" if first else ""
        first = False
        rows.append(
            f"{lab} & {al} & {rule(r['rule'])} & {num(r['mean_buf'],2)} & "
            f"{int(r['x'])} & {num(r['rate'],2)} & {pval(r['p_uc'])} & "
            f"{pval(r['p_cc'])} & {pval(r['p_DQ'])} & {num(r['beta'])} & "
            f"{num(r['z_beta'],2)} \\\\")
    rows.append("\\addlinespace")
write("appC_battery", r"""\begin{table}[htbp]
\centering
\caption{\textbf{Full backtest battery, all rules as estimated.} $p_{uc}$ is
Kupiec's unconditional coverage test, $p_{cc}$ Christoffersen's conditional
coverage test, $p_{DQ}$ the Engle--Manganelli dynamic quantile test with four
lags. $\beta$ is the slope of the exhaustion indicator on log volatility with
its $z$. Note the UK nominal flat rule at $\alpha=95$: $p_{cc}=0.115$, not
rejected, while $\beta=2.141$ with $z=7.44$.}
\label{tab:appC}
\scriptsize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{llllrrrrrrr}
\toprule
Series & $\alpha$ & Rule & $\bar B$ & Exh. & Rate \% & $p_{uc}$ & $p_{cc}$ & $p_{DQ}$ & $\beta$ & $z$\\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
""")

# ---------------------------------------------------------------- Appendix C2
rows = []
for (ser, a), g in ev.groupby(["series", "alpha"], sort=False):
    first = True
    for _, r in g.iterrows():
        lab = esc(ser) if first else ""
        al = f"{a:.0f}" if first else ""
        first = False
        rows.append(
            f"{lab} & {al} & {rule(r['rule'])} & {num(r['tc_rate_lo'],2)} & "
            f"{num(r['tc_rate_hi'],2)} & {int(r['tc_n_lo'])} / {int(r['tc_n_hi'])} & "
            f"{num(r['tc_ratio'],2)} & {num(r['pc1d'],2)} & {num(r['pc5d'],2)} & "
            f"{num(r['pc30d'],2)} & {num(r['peak_trough'],2)} \\\\")
    rows.append("\\addlinespace")
write("appC_procyc", r"""\begin{table}[htbp]
\centering
\caption{\textbf{Tercile coverage and the procyclicality measures of
\citet{mvv2014}}, all rules as estimated. Calm and stressed are exhaustion rates
in the outer terciles of the volatility state, with the underlying counts;
the ratio is undefined in the limit when a calm tercile records no exhaustion,
which is why the logit slope is the headline. $\mathrm{pc}_n$ is the largest
rise in the requirement over $n$ business days; peak/trough is the range of the
requirement over the observation period.}
\label{tab:appC2}
\scriptsize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{llllrrrrrrr}
\toprule
Series & $\alpha$ & Rule & Calm \% & Str.\ \% & Counts & Ratio & $\mathrm{pc}_1$ & $\mathrm{pc}_5$ & $\mathrm{pc}_{30}$ & Pk/Tr\\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
""")

# ---------------------------------------------------------------- Appendix D
fr = pd.read_csv(LOGS / "frontier_data.csv")


def frontier_block(series, alpha, norm):
    g = fr[(fr.series == series) & (fr.alpha == alpha) & (fr.norm == norm)]
    out = []
    for _, r in g.iterrows():
        out.append(f"{esc(r['rule'])} & {num(r['mean_buf'],2)} & {num(r['rate'],2)} & "
                   f"{num(r['beta'])} & {num(r['se'])} & {num(r['z'],2)} & "
                   f"{int(r['n_lo'])} / {int(r['n_hi'])} & {num(r['pc1d'],2)} & "
                   f"{num(r['pc5d'],2)} & {num(r['pc30d'],2)} & "
                   f"{num(r['peak_trough'],2)} \\\\")
    return "\n".join(out)


write("appD_frontier", r"""\begin{table}[htbp]
\centering
\caption{\textbf{The frontier under both normalisations}, UK twenty-five-year
real, $\alpha=95$. Upper panel: constant delivered coverage, the primary
normalisation, each rule rescaled so its realised unconditional exhaustion rate
equals the nominal 5\%. Lower panel: constant cost, each rule rescaled to the
flat rule's mean buffer. The conclusion is invariant; the level of the
unconditional rate is not, and rises with $w$ under the constant-cost
normalisation.}
\label{tab:appD}
\small
\setlength{\tabcolsep}{4pt}
\begin{tabular}{lrrrrrcrrrr}
\toprule
Rule & $\bar B$ & Rate \% & $\beta$ & s.e. & $z$ & Calm/str. & $\mathrm{pc}_1$ & $\mathrm{pc}_5$ & $\mathrm{pc}_{30}$ & Pk/Tr\\
\midrule
\multicolumn{11}{l}{\emph{Panel A: constant delivered coverage (primary)}}\\
\addlinespace
""" + frontier_block("UK 25y real", 95.0, "coverage") + r"""
\addlinespace
\multicolumn{11}{l}{\emph{Panel B: constant cost}}\\
\addlinespace
""" + frontier_block("UK 25y real", 95.0, "cost") + r"""
\bottomrule
\end{tabular}
\end{table}
""")

# ---------------------------------------------------------------- Appendix E
rb = pd.read_csv(LOGS / "robustness.csv")
rows = []
for _, r in rb.iterrows():
    rows.append(
        f"{esc(r['variant'])} & {int(r['n_win'])} & {num(r['flat_beta'])} & "
        f"{num(r['flat_z'],2)} & {num(r['flat_pc5d'],2)} & {num(r['cond_beta'])} & "
        f"{num(r['cond_z'],2)} & {num(r['cond_pc5d'],2)} & {esc(r['VERDICT'])} \\\\")
write("appE_robustness", r"""\begin{table}[htbp]
\centering
\caption{\textbf{Robustness, twenty-five specifications.} Each row re-runs the
whole pipeline under one change and reports the logit slope, its $z$ and the
five-day procyclicality measure for the flat and the conditional rule.
``holds'' means the flat rule still fails conditional coverage and the
conditional rule still passes. The three exceptions are informative and are
discussed in Section~5.3: two are calm sub-periods in which the flat rule is not
significant, and one is a tenor on which the conditional rule over-corrects.}
\label{tab:appE}
\scriptsize
\setlength{\tabcolsep}{3.5pt}
\begin{tabular}{lrrrrrrrl}
\toprule
& & \multicolumn{3}{c}{flat rule} & \multicolumn{3}{c}{conditional rule} & \\
\cmidrule(lr){3-5}\cmidrule(lr){6-8}
Variant & $n$ & $\beta$ & $z$ & $\mathrm{pc}_5$ & $\beta$ & $z$ & $\mathrm{pc}_5$ & Verdict\\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
""")

# ---------------------------------------------------------------- Appendix F
pc = pd.read_csv(LOGS / "placebo_critical_values.csv")
rows = []
for _, r in pc.iterrows():
    rows.append(f"{esc(r['series'])} & {rule(r['rule'])} & {num(r['z'],2)} & "
                f"{num(r['c21'],2)} & {num(r['c63'],2)} & {num(r['c126'],2)} & "
                f"{esc(r['verdict']).replace('REJECTED at every L','rejected, all $L$').replace('not rejected at any L','not rejected')} \\\\")
write("appF_critical", r"""\begin{table}[htbp]
\centering
\caption{\textbf{Critical values calibrated under a block-shuffle null},
500 draws, by rule. The asymptotic 5\% critical value of 1.96 is wrong here:
under a null that preserves the persistence of both the exhaustion indicator and
log volatility, the nominal 5\% test rejects in 32\% of draws. The calibrated
values are computed \emph{per rule} because the inflation depends on how
clustered a rule's exhaustions are; applying the flat rule's critical value to
the conditional rule would acquit the latter by mistake on the two series where
it over-corrects.}
\label{tab:appF}
\small
\begin{tabular}{llrrrrl}
\toprule
Series & Rule & $z$ obs. & $L=21$ & $L=63$ & $L=126$ & Verdict\\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
""")

# ---------------------------------------------------------------- Appendix (fig01 bins)
q = pd.read_csv(LOGS / "fig01_quintiles.csv")
rows = []
for _, r in q.iterrows():
    rows.append(f"{rule(r['rule'])} & {int(r['quintile'])} & {int(r['n'])} & "
                f"{int(r['breaches'])} & {num(r['rate'],2)} & "
                f"[{num(r['cp_lo'],2)}, {num(r['cp_hi'],2)}] \\\\")
write("appC_bins", r"""\begin{table}[htbp]
\centering
\caption{\textbf{Exhaustion frequencies by volatility quintile}, the markers
behind Figure~\ref{fig:main}A, with exact Clopper--Pearson intervals. The calm
cells are thin --- one exhaustion out of 224 in the calmest quintile under the
flat rule --- which is why the figure carries the shape and the tests carry the
inference.}
\label{tab:appbins}
\small
\begin{tabular}{lrrrrc}
\toprule
Rule & Quintile & $n$ & Exhaustions & Rate \% & 95\% interval\\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
""")

print("done")


# ============================================================ text-log tables
def grab(path, start, stop=None, skip=0):
    """Lines of a fixed-width block from a .txt log, verbatim."""
    L = (LOGS / path).read_text().splitlines()
    i = next(k for k, l in enumerate(L) if start in l) + 1 + skip
    out = []
    for l in L[i:]:
        if stop is not None and stop in l:
            break
        if not l.strip():
            if out:
                break
            continue
        out.append(l)
    return out


# --- Appendix I: second-order error -----------------------------------------
rows = []
for l in grab("leverage_translation.txt", "T  B_bp  loss_exact"):
    f = l.split()
    if len(f) != 9:
        continue
    T, B, le, l2, err, Le, L2, Bt, ov = f
    rows.append(f"{float(T):.0f} & {int(float(B))} & {float(le):.2f} & "
                f"{float(l2):.2f} & {num(float(err),2)} & {float(Le):.2f} & "
                f"{float(L2):.2f} & {float(Bt):.0f} & {float(ov):.0f} \\\\")
write("appI_secondorder", r"""\begin{table}[htbp]
\centering
\caption{\textbf{The prescribed second-order calculation overstates resilience,
always.} Zero-coupon exposure of maturity $T$, Bank of England nominal curve at
31 March 2025, parallel rise of $B$ basis points. Loss is in per cent of gross
exposure; $L$ is the maximum leverage at which net asset value reaches zero;
$B_{\text{true}}$ is the rise the fund actually withstands when the prescribed
calculation reports $B$. The error is one-signed by construction and grows with
duration and with the size of the shock. At $T=25$, $B=400$ the truncated
formula returns exactly 50.00\% and a leverage cap of exactly $2.000\times$:
that is the maximum the quadratic can represent, and beyond $B=1/D$ it reports a
\emph{smaller} loss for a larger rise.}
\label{tab:appI}
\small
\begin{tabular}{rrrrrrrrr}
\toprule
$T$ & $B$ (bp) & Loss exact & Loss 2nd & Err.\ pp & $L$ exact & $L$ 2nd & $B_{\text{true}}$ & Overstate\\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
""")

# --- Appendix J: Bonferroni --------------------------------------------------
# NB the header "series  z obs" appears TWICE in multiple_testing.txt; anchor on
# the Bonferroni header specifically, and split the series name by fixed width.
rows = []
for l in grab("multiple_testing.txt", "z obs      K=1"):
    ser, rest = l[:18].strip(), l[18:].split()
    if len(rest) < 7:
        continue
    cells = []
    for v in rest[1:]:
        cells.append("\\textbf{" + v.rstrip("*") + "}$^*$" if v.endswith("*") else v)
    while len(cells) < 6:
        cells.append("")
    rows.append(f"{esc(ser)} & {rest[0]} & " + " & ".join(cells[:6]) + r" \\")
assert len(rows) == 4, rows
write("appJ_bonferroni", r"""\begin{table}[htbp]
\centering
\caption{\textbf{Bonferroni correction on the calibrated null.} Critical values
are those of the block-shuffle null of Appendix~\ref{app:F}, divided across $K$
tests. $K=3$ is the number of distinct primary hypotheses searched over; $K=45$
is every distinct test run in the project, including the six that were
falsified. Bold with an asterisk marks the cells where the observed statistic
still exceeds the corrected value. \textbf{The primary series does not survive
$K=45$} --- 6.33 against 6.57 --- though it survives $K=20$, and the UK nominal
and US curves survive $K=45$. This is reported rather than resolved by
promoting a more convenient series.}
\label{tab:appJ}
\small
\begin{tabular}{lrrrrrrr}
\toprule
Series & $z$ obs. & $K=1$ & $K=3$ & $K=5$ & $K=10$ & $K=20$ & $K=45$\\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
""")

# --- Appendix J2: is the rescaled null normal? -------------------------------
rows = []
for l in grab("multiple_testing.txt", "z obs  c = sd(null)"):
    ser, rest = l[:18].strip(), l[18:].split()
    if len(rest) < 6:
        continue
    rows.append(f"{esc(ser)} & " + " & ".join(rest[:6]) + r" \\")
assert len(rows) == 4, rows
write("appJ_ks", r"""\begin{table}[htbp]
\centering
\caption{\textbf{Is the block-shuffle null normal after rescaling?}
$c$ is the standard deviation of the simulated null, i.e.\ the factor by which
the asymptotic standard error is understated. The internal consistency check
compares the empirical 95th and 99th percentiles of the null with $1.96c$ and
$2.576c$. A Kolmogorov--Smirnov test rejects normality on three of the four
series, so critical values read off the normal far into the tail are
approximate; on the primary series the empirical percentiles are slightly
\emph{above} the normal-implied ones, which makes the normal approximation
mildly anti-conservative. This is a declared limitation, not a corrected one.}
\label{tab:appJ2}
\small
\begin{tabular}{lrrrrrr}
\toprule
Series & $z$ obs. & $c$ & emp.\ $p_{95}$ & $1.96c$ & emp.\ $p_{99}$ & $2.576c$\\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
""")

# --- Appendix K: power vs shrinkage ------------------------------------------
rows = []
for l in grab("d11_power_vs_shrinkage.txt", "rule  mean_buf    lo     hi"):
    f = l.split()
    if len(f) < 12:
        continue
    v = f[-12:]
    name = " ".join(f[:len(f) - 12])
    rows.append(f"{rule(name)} & {v[0]} & {v[1]} & {v[2]} & {v[3]} / {v[4]} & "
                f"{v[5]} & {num(float(v[6]))} & {num(float(v[7]),2)} & "
                f"{v[9]} & {v[11]} \\\\")
write("appK_power", r"""\begin{table}[htbp]
\centering
\caption{\textbf{The power rule does not dominate once $\gamma$ is estimated out
of sample.} UK twenty-five-year real, $\alpha=95$, rules as estimated. The
full-sample exponent is 0.8520; re-estimated on an expanding window it runs from
0.3694 to 0.8519 with mean 0.6628, so an in-sample $\gamma$ is a look-ahead. At
the matched mean buffer of 14.077\,bp the power rule wins the coverage axis and
loses the procyclicality axis --- a worst five-day top-up of 45.76\,bp against
36.01\,bp --- so it is a point inside the frontier, not a better rule. It is
retained here as a worked counterexample on estimation risk.}
\label{tab:appK}
\small
\setlength{\tabcolsep}{4pt}
\begin{tabular}{lrrrcrrrrr}
\toprule
Rule & $\bar B$ & Calm \% & Str.\ \% & Counts & Ratio & $\beta$ & $z$ & Pk/Tr & $\mathrm{pc}_5$\\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
""")

# --- Appendix F2: bootstrap CI on the quantile -------------------------------
rows = []
for l in grab("robustness_run.txt", "R8  block bootstrap length", skip=1):
    if "L=" not in l:
        continue
    import re as _re
    m = _re.search(r"L=\s*(\d+)\s+alpha=\s*([\d.]+)\s+q=\s*([\d.]+) bp\s+"
                   r"CI \[\s*([\d.]+),\s*([\d.]+)\]\s+width\s+([\d.]+) bp "
                   r"\(\s*([\d.]+)% of the estimate\)", l)
    if m:
        L, a, q, lo, hi, w, pct = m.groups()
        rows.append(f"{L} & {float(a):.1f} & {q} & [{lo}, {hi}] & {w} & {pct}\\% \\\\")
write("appF_bootci", r"""\begin{table}[htbp]
\centering
\caption{\textbf{Moving-block bootstrap intervals on the unconditional five-day
quantile}, UK twenty-five-year real, by block length $L$ in business days. The
interval at the 95th percentile is 15--25\% of the estimate and widens sensibly
with the block length. At the 99.8th percentile --- the level the Bank of
England's own staff proposal names for the baseline component --- it is
143--154\% of the estimate at \emph{every} block length. That percentile is not
estimable from this sample, and the failure is not an artefact of the block
length.}
\label{tab:appF2}
\small
\begin{tabular}{rrrcrr}
\toprule
$L$ & $\alpha$ & $q$ (bp) & 95\% interval & Width (bp) & \% of estimate\\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
""")
print("text-log tables done")
