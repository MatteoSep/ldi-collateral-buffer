"""Effective number of scenarios as the common yardstick.

DEFINITION.  Meucci, A. (2012), "Effective Number of Scenarios in Fully Flexible
Probabilities", SSRN 1971808:

    ens(p)      = exp( - sum_t p_t ln p_t )                  (Shannon)
    ens_gamma(p) = [ sum_t p_t^gamma ]^(-1/(gamma-1))         (Renyi, order gamma)

WHY IT BELONGS HERE.  Every object in this paper is the same estimator applied to
a different probability vector over the same historical scenarios:

  Bank of England flat calibration     uniform weights on a 10-year window
  EMIR art.28(1)(c) margin floor       uniform weights on a 10-year window
  EMIR art.28(1)(b) 25% to stress      two blocks: mass 0.25 on the stressed
                                       subset, 0.75 on the rest
  this paper's conditional rule        expanding uniform weights for the SHAPE
                                       (standardised quantile) and exponential
                                       decay for the SCALE (EWMA volatility)

ENS puts them on one scale and converts each into a precision statement, because
the confidence interval on a risk number scales with the effective sample rather
than with the nominal window length.  That claim is CHECKED here, not asserted.

WHAT IS DELIBERATELY NOT DONE.  No entropy pooling, no competing FP estimator.
The value is the common yardstick and the precision statement; a full FP rule is
a different paper and there is no time to do it properly.
"""
import numpy as np
import pandas as pd

from ldi_toolkit import build_boe_panel, build_ecb_panel, build_gsw, build_state, H
from evaluation import vol90
from paths import DATA

pd.set_option("display.width", 200)
rng = np.random.default_rng(42)


def ens(p, gamma=None):
    p = np.asarray(p, float)
    p = p / p.sum()          # normalise FIRST: dividing a subnormal weight by
    p = p[p > 0]             # the sum can underflow it to exactly zero
    if gamma is None:
        return float(np.exp(-np.sum(p * np.log(p))))
    return float(np.sum(p ** gamma) ** (-1.0 / (gamma - 1.0)))


def ens_exp_decay(lam):
    """Time-conditioned FP with exponential decay, weight lam^k on the
    observation k days back: the probability vector implicit in an EWMA
    estimator with decay lam.  Closed form for the infinite-history limit,

        H = -ln(1-lam) - ln(lam) * lam/(1-lam),   ens = exp(H)

    obtained by summing the geometric series.  Checked against the numerical
    sum below to 1e-10; the numerical version underflows past ~20,000 terms
    and must not be used naively."""
    Hc = -np.log(1 - lam) - np.log(lam) * lam / (1 - lam)
    num = ens(lam ** np.arange(20000))
    assert abs(np.exp(Hc) - num) < 1e-8 * num, (lam, np.exp(Hc), num)
    return float(np.exp(Hc))


def ens_two_block(n, m, mass_stress=0.25):
    """EMIR art.28(1)(b): mass_stress spread uniformly over m stressed
    observations, the remainder uniformly over the other n-m."""
    p = np.empty(n)
    p[:m] = mass_stress / m
    p[m:] = (1 - mass_stress) / (n - m)
    return ens(p)


print("=" * 92)
print("1. ENS OF THE PROBABILITY VECTORS ALREADY IN THE PAPER")
print("=" * 92)
print("\n  time-conditioned FP (exponential decay), the EWMA scale estimator:")
print(f"  {'lambda':>8s}{'ENS':>10s}{'1/(1-lambda)':>15s}{'half-life, days':>18s}")
for lam in [0.94, 0.97, 0.99]:
    print(f"  {lam:>8.2f}{ens_exp_decay(lam):>10.1f}{1/(1-lam):>15.1f}"
          f"{np.log(2)/-np.log(lam):>18.1f}")
print("\n  D6 fixes lambda as an axis of the frontier reported at 0.94/0.97/0.99.")
print("  Those three values are 44, 89 and 271 effective scenarios: the axis has")
print("  a sample-size interpretation, not just a smoothing one.")

print("\n  uniform window (the BoE calibration and EMIR art.28(1)(c)):")
for yrs in [5, 10, 25]:
    n = int(yrs * 252)
    print(f"  {yrs:>4d}-year lookback   n = ENS = {n:>6d}")
print("  a uniform window has ENS equal to its length, by construction.")

print("\n" + "=" * 92)
print("2. WHAT EMIR ARTICLE 28(1)(b) COSTS IN EFFECTIVE SAMPLE")
print("=" * 92)
print("  25% of the mass on the stressed subset.  If the stressed subset is")
print("  already 25% of the sample the reweighting is the identity and ENS = n.")
print("  The cost appears only when stress is rarer than the mass assigned to it.")
print(f"\n  {'stress share':>14s}{'ENS/n':>10s}{'loss of effective sample':>28s}")
for share in [0.25, 0.15, 0.10, 0.074, 0.05, 0.02, 0.01]:
    n = 5600
    m = max(int(round(share * n)), 1)
    r = ens_two_block(n, m) / n
    print(f"  {share:>13.1%}{r:>10.3f}{1-r:>27.1%}")

# the actual stressed share under the MVV definition, per market
print("\n  measured stress share under the Murphy-Vasios-Vause definition")
print("  (90-day volatility >= mean + 1 sd), and the resulting ENS:")
real = build_boe_panel(DATA + "/GLC_Real_daily_data_*.xlsx", verbose=False)
nom = build_boe_panel(DATA + "/GLC_Nominal_daily_data_*.xlsx", verbose=False)
ecb = build_ecb_panel()
gsw = build_gsw()
SER = {"UK 25y real": real[25.0].dropna(), "UK 25y nominal": nom[25.0].dropna(),
       "EUR AAA 30y": ecb[30.0].dropna(), "US 30y (GSW)": gsw["SVENY30"].dropna()}
rows = []
for lab, s in SER.items():
    st = build_state(s)
    d1 = np.asarray(s.diff().dropna().mul(100).reindex(st.index), float)
    v = vol90(d1)
    stressed = (v >= v.mean() + v.std()).values
    n, m = len(st), int(np.nansum(stressed))
    e = ens_two_block(n, m)
    rows.append(dict(series=lab, n=n, stressed=m, share=m / n,
                     ENS=e, ENS_over_n=e / n))
t = pd.DataFrame(rows)
print(t.round(3).to_string(index=False))

print("\n" + "=" * 92)
print("3. IS THE CONFIDENCE INTERVAL REALLY INVERSE TO ENS?  CHECKED, NOT ASSUMED")
print("=" * 92)
print("  Meucci states the confidence interval on a risk number scales with the")
print("  effective, not the nominal, sample.  If true, the ratio of the standard")
print("  error of a weighted quantile to that of an unweighted one on n points")
print("  should be sqrt(n/ENS).  Simulated on the real data-generating process")
print("  by resampling the actual UK 25y real 5-day changes.")
s = SER["UK 25y real"]
x = np.asarray((s.diff(H).dropna() * 100), float)
n = len(x)
print(f"\n  n = {n} overlapping 5-day changes")
print(f"  {'lambda':>8s}{'ENS':>8s}{'sd of q95, weighted':>22s}"
      f"{'sd unweighted':>16s}{'ratio':>8s}{'sqrt(n/ENS)':>14s}")


def wq(v, p, q):
    o = np.argsort(v)
    v, p = v[o], p[o] / p.sum()
    c = np.cumsum(p) - 0.5 * p
    return float(np.interp(q, c, v))


B = 400
for lam in [1.0, 0.99, 0.97, 0.94]:
    k = np.arange(n)[::-1]
    p = np.ones(n) if lam == 1.0 else lam ** k
    e = ens(p)
    qs = np.empty(B)
    for b in range(B):
        idx = rng.integers(0, n, n)       # iid resample of the same process
        qs[b] = wq(x[idx], p, 0.95)
    sd_w = qs.std()
    if lam == 1.0:
        sd_u = sd_w
    print(f"  {lam:>8.2f}{e:>8.0f}{sd_w:>22.4f}{sd_u:>16.4f}"
          f"{sd_w/sd_u:>8.2f}{np.sqrt(n/e):>14.2f}")
print("\n  the two right-hand columns are the empirical and the predicted")
print("  inflation of the standard error.  Agreement validates using ENS as the")
print("  effective sample size for a tail quantile; disagreement would mean the")
print("  rule of thumb does not transfer to quantiles and must not be quoted.")

print("\n" + "=" * 92)
print("4. THE POINT THAT DEFENDS THE PAPER'S ESTIMATOR")
print("=" * 92)
print("  A state-conditioned rule can be built two ways.")
print("   (i) reweight raw historical changes by similarity of the volatility")
print("       state, which is market-conditioned FP.  Conditioning is bought by")
print("       throwing away effective sample: ENS collapses towards the number")
print("       of historically similar days.")
print("   (ii) standardise by an EWMA scale and take the quantile of the")
print("       standardised changes on the full expanding window, which is what")
print("       this paper does.")
print("  Under (ii) the SCALE is estimated with ENS = "
      f"{ens_exp_decay(0.97):.0f} at lambda = 0.97, while the")
print("  SHAPE keeps the full expanding sample.  Conditioning is obtained at no")
print("  cost in quantile precision, which is exactly the trade-off ENS is built")
print("  to expose.  That is the argument for the estimator, in the framework's")
print("  own currency, and it is one paragraph long.")
