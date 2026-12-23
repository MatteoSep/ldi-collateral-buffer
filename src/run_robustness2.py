"""Two axes missing from the first battery, both of which could have broken the result.

R13 IS IT EWMA SPECIFICALLY?  The whole conditional rule rests on one state
    variable.  If the finding depends on the exponential-smoothing functional
    form rather than on volatility itself, it is fragile.  Re-run the state with
    a plain rolling realised volatility, 21 and 63 days, instead of EWMA.

R14 PLACEBO.  If the flat rule's breaches were predictable from ANY persistent
    series, the logit slope would mean nothing.  Two placebos: the yield LEVEL,
    which Phase 1 showed is unrelated to 5-day move size, and a block-shuffled
    volatility series that preserves the marginal distribution and destroys the
    alignment with the breaches.
"""
import numpy as np, pandas as pd
from ldi_toolkit import build_boe_panel, build_state, buffers, H
from evaluation import coverage_logit, terciles
from paths import DATA

pd.set_option("display.width", 200)
rng = np.random.default_rng(42)
real = build_boe_panel(DATA + "/GLC_Real_daily_data_*.xlsx", verbose=False)
S = real[25.0].dropna()

def state_realised(s, win, h=H):
    d1 = s.diff().dropna() * 100.0
    vol = d1.rolling(win).std().shift(1)
    fwd = (s.diff(h).dropna() * 100.0).shift(-h)
    return pd.DataFrame({"vol": vol, "fwd": fwd}).dropna()

print("="*112); print("R13  conditioning variable: EWMA vs plain rolling realised volatility"); print("="*112)
rows=[]
for tag, st in [("EWMA lambda=0.97", build_state(S)),
                ("realised 21-day", state_realised(S, 21)),
                ("realised 63-day", state_realised(S, 63))]:
    B = buffers(st, 95.0, gamma=None)
    f, v = B["fwd"].values[::H], B["vol"].values[::H]
    r = dict(state=tag, n=len(f))
    for nm, col in [("flat","B_flat"), ("cond","B_cond")]:
        hits = (f > B[col].values[::H]).astype(int)
        lg = coverage_logit(hits, np.log(v)); tc = terciles(hits, v)
        r[f"{nm}_buf"]=float(B[col].mean()); r[f"{nm}_rate"]=hits.mean()*100
        r[f"{nm}_beta"]=lg["beta"]; r[f"{nm}_z"]=lg["z"]; r[f"{nm}_ratio"]=tc["ratio"]
        r[f"{nm}_nlo"]=tc["n_lo"]; r[f"{nm}_nhi"]=tc["n_hi"]
    rows.append(r)
print(pd.DataFrame(rows).round(3).to_string(index=False))
print("\n  the result must not depend on the smoothing form.  If the three rows")
print("  agree, volatility is doing the work, not the exponential kernel.")

print("\n"+"="*112); print("R14  placebo conditioning variables, flat rule breaches"); print("="*112)
st = build_state(S); B = buffers(st, 95.0, gamma=None)
lvl = S.reindex(B.index).values[::H]
f, v = B["fwd"].values[::H], B["vol"].values[::H]
hits = (f > B["B_flat"].values[::H]).astype(int)
out=[]
lg = coverage_logit(hits, np.log(v))
out.append(("EWMA volatility (the real conditioner)", lg["beta"], lg["z"]))
lg = coverage_logit(hits, lvl)
out.append(("yield LEVEL, per cent", lg["beta"], lg["z"]))
zs=[]
for i in range(200):                       # block shuffle preserves the marginal
    L=63; nb=int(np.ceil(len(v)/L))
    st_idx = rng.integers(0, max(len(v)-L,1), size=nb)
    vp = np.concatenate([v[s:s+L] for s in st_idx])[:len(v)]
    zs.append(coverage_logit(hits, np.log(vp))["z"])
zs=np.array(zs)
out.append((f"block-shuffled volatility (200 draws, mean)", np.nan, zs.mean()))
for nm, b, z in out:
    print(f"  {nm:<44s} beta {b:>8.3f}   z {z:>7.2f}" if np.isfinite(b)
          else f"  {nm:<44s} beta {'--':>8s}   z {z:>7.2f}")
print(f"  block-shuffled z: 2.5th pct {np.percentile(zs,2.5):+.2f}, "
      f"97.5th pct {np.percentile(zs,97.5):+.2f}, share |z|>1.96 = {(np.abs(zs)>1.96).mean():.1%}")
print("\n  a placebo that rejects as often as the real conditioner would mean the")
print("  test is picking up persistence, not mis-specification.")
