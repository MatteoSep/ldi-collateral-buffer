"""LDI collateral buffer — toolkit.  v2, 14 August 2026.

Changes from v1 (all of them change numbers, none of them change the thesis):

  FIX-1  _expanding_q leaked h-1 business days of the future.  fwd[j] spans
         [j, j+h], so a quantile built from x[:i] embeds outcomes realised up
         to date i+h-1.  The window now stops at the last window that has
         actually closed by date i.
  FIX-2  gamma was estimated once on the whole sample and then fed to
         buffers() as a constant, so the recommended power rule was calibrated
         on the future.  fit_gamma_expanding() re-estimates it on an expanding
         window; fit_gamma() is kept for the descriptive table only.
  FIX-3  fit_gamma measured the two-sided tail (.abs()) while breaches are
         one-sided (f > b).  Now one-sided, consistent with evaluation.
  FIX-4  cond_ratio is undefined when the calm tercile has no breach (the EUR
         infinity).  coverage_logit() gives an always-defined, testable
         alternative with a standard error; the tercile ratio is retained as
         the readable headline only.

Layout notes discovered by inspection (do not assume, they bite):
  * BoE sheet names are NOT uniform across vintages.  Pre-2005 files use
    '4. nominal spot curve' / '4.  real spot curve' (note the DOUBLE space);
    2005+ use '4. spot curve'.  find_spot_sheet() matches on structure.
  * BoE spot sheets: row 4 = maturities from column B, row 6+ = data,
    column A = date, values in percent.
  * BoE spot and instantaneous-forward rates are annualised CONTINUOUSLY
    COMPOUNDED.  Verified 14-08-2026 by integrating the published forward
    curve and reproducing the published spot curve: residual 0.024 bp under
    continuous compounding vs 0.235 bp, systematically signed, under annual
    compounding.  The info sheet does not state the convention.
  * The 30-year point exists only from 2016-01-04 in both the real and the
    nominal archive.  Pre-2016 files stop at 25 years.  Use 25y (real from
    1998-01-29, nominal from 1992-04-30) or 20y for long history.
  * GSW csv: skiprows=9, columns SVENY01..SVENY30, values in percent.
  * ECB portal csv: the 20y and 30y exports carry extra comparison columns.
    Duplicated series are bit-identical (checked: max abs diff 0.0).
  * PPF 7800 pdf: 8 duplicate month rows are annual Purple Book rebasings,
    not errors.  Keep the later row and declare the rule.
  * PensionProtectionFundPurpleBook2025accessible.pdf is NOT a pdf.  It is a
    zip of per-page jpeg + txt.  pdfinfo fails on it; unzip it.

Conventions fixed on 14 August 2026:
  H     = 5 business days      (TPR recapitalisation window)
  vol   = EWMA of daily yield changes, LAGGED one day (no look-ahead)
  every quantile is estimated on an EXPANDING window that has CLOSED
"""
import glob
import os
import re
import warnings

import numpy as np
import openpyxl
import pandas as pd
from paths import DATA

warnings.filterwarnings("ignore")

H = 5
LAM = 0.97
BURN = 1250          # ~5 years before the first out-of-sample decision
SEED = 42

# ----------------------------------------------------------------- parsers


def find_spot_sheet(wb):
    """Sheet names are NOT uniform.  Five layouts observed:
         '4. spot curve'            GLC 2005+, OIS 2016+
         '4. nominal spot curve'    GLC nominal pre-2005
         '4.  real spot curve'      GLC real pre-2005     (DOUBLE space)
         '4.  inf spot curve'       GLC inflation pre-2005
         '2. spot curve'            OIS 2009-2015 (only 3 sheets, no short end)
    Match on structure: a spot sheet that is not a short-end sheet.
    """
    c = [s for s in wb.sheetnames
         if "spot" in s.lower() and "short" not in s.lower()
         and not s.lower().startswith("info")]
    if len(c) != 1:
        raise ValueError(f"foglio spot ambiguo: {wb.sheetnames}")
    return c[0]


def read_boe_sheet(path, sheet=None):
    """Read one BoE curve sheet.  sheet=None -> the spot sheet."""
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    ws = wb[sheet if sheet is not None else find_spot_sheet(wb)]
    hdr = next(ws.iter_rows(min_row=4, max_row=4, values_only=True))
    mats = [float(h) for h in hdr[1:] if h is not None]
    n = len(mats) + 1
    dates, vals = [], []
    for row in ws.iter_rows(min_row=6, max_col=n, values_only=True):
        d = pd.to_datetime(row[0], errors="coerce")
        if pd.isna(d):
            continue
        dates.append(d)
        vals.append([pd.to_numeric(v, errors="coerce") if v is not None else np.nan
                     for v in row[1:n]])
    wb.close()
    return pd.DataFrame(vals, index=pd.DatetimeIndex(dates),
                        columns=mats).dropna(how="all")


def read_boe_file(path):
    return read_boe_sheet(path, None)


def build_boe_panel(pattern, verbose=True):
    frames = []
    for f in sorted(glob.glob(pattern)):
        df = read_boe_file(f)
        if verbose and len(df):
            print(f"  {os.path.basename(f):46s} {len(df):6d} righe  "
                  f"{df.index.min().date()} -> {df.index.max().date()}  "
                  f"scad {df.columns.min()}-{df.columns.max()}")
        frames.append(df)
    p = pd.concat(frames).sort_index()
    p = p[~p.index.duplicated(keep="last")]
    return p.sort_index(axis=1)


def build_ecb_panel(pattern=DATA + "/ECB_Data_Portal_*.csv"):
    out = []
    for f in sorted(glob.glob(pattern)):
        d = pd.read_csv(f)
        d["DATE"] = pd.to_datetime(d["DATE"])
        d = d.set_index("DATE").drop(columns=["TIME PERIOD"])
        d.columns = [float(re.search(r"SR_(\d+)Y", c).group(1)) for c in d.columns]
        out.append(d)
    p = pd.concat(out, axis=1)
    return p.loc[:, ~p.columns.duplicated()].sort_index().sort_index(axis=1)


def build_gsw(path=DATA + "/feds200628.csv"):
    g = pd.read_csv(path, skiprows=9, low_memory=False)
    g["Date"] = pd.to_datetime(g["Date"])
    g = g.set_index("Date").sort_index()
    sv = [c for c in g.columns if c.startswith("SVENY")]
    return g[sv].apply(pd.to_numeric, errors="coerce")


def read_doc_text(path):
    """FIX-6.  Two of the project 'pdf' files are not pdfs.  Both
    PPF_7800_data_august_2026.pdf and
    PensionProtectionFundPurpleBook2025accessible.pdf begin with 'PK': they are
    zip bundles of per-page jpeg + txt with a manifest.json.  pdfinfo and
    pdftotext fail on them, silently returning an empty string, which is how
    the v1 parser produced an empty DataFrame instead of an error.  Sniff the
    magic bytes and take the right route; never trust the extension.
    """
    with open(path, "rb") as fh:
        magic = fh.read(2)
    if magic == b"PK":
        import json
        import zipfile
        with zipfile.ZipFile(path) as z:
            names = set(z.namelist())
            if "manifest.json" in names:
                man = json.loads(z.read("manifest.json"))
                order = [p["text"]["path"] for p in man["pages"]]
            else:
                order = sorted((n for n in names if n.endswith(".txt")),
                               key=lambda n: int(re.sub(r"\D", "", n) or 0))
            return "\n".join(z.read(n).decode("utf-8", "replace") for n in order)
    import subprocess
    out = subprocess.run(["pdftotext", "-layout", path, "-"],
                         capture_output=True, text=True)
    if not out.stdout.strip():
        raise RuntimeError(f"no text extracted from {path}: {out.stderr[:200]}")
    return out.stdout


def build_ppf7800(path=DATA + "/PPF_7800_data_august_2026.pdf"):
    txt = read_doc_text(path)
    pat = re.compile(r"^\s*([A-Z][a-z]{2}-\d{2})\s+([\d,\.]+)\s+([\d,\.]+)"
                     r"\s+(-?[\d,\.]+)\s+([\d\.]+)%")
    rows = []
    for line in txt.split("\n"):
        m = pat.match(line)
        if m:
            d, a, l, b, fr = m.groups()
            rows.append(dict(date=pd.to_datetime(d, format="%b-%y"),
                             assets=float(a.replace(",", "")),
                             liab=float(l.replace(",", "")),
                             fr=float(fr)))
    df = pd.DataFrame(rows)
    # 8 duplicate months = annual Purple Book rebasings; keep the new basis
    return df.drop_duplicates("date", keep="last").set_index("date").sort_index()


# ------------------------------------------------------- vol and buffers


def build_state(series, lam=LAM, h=H):
    """Lagged EWMA vol (bp) and forward h-day change (bp).  No look-ahead."""
    s = series.dropna()
    d1 = s.diff().dropna() * 100.0
    vol = np.sqrt(d1.pow(2).ewm(alpha=1 - lam, adjust=False).mean()).shift(1)
    fwd = (s.diff(h).dropna() * 100.0).shift(-h)
    return pd.DataFrame({"vol": vol, "fwd": fwd}).dropna()


def _expanding_q(x, alpha, burn=BURN, h=H):
    """Expanding quantile using only h-day windows that have CLOSED.

    FIX-1.  x[j] spans dates [j, j+h].  At date i the most recent window that
    has closed is j = i - h, so the estimator may use x[:i-h+1] and no more.
    v1 used x[:i] and therefore embedded up to h-1 days of the future in every
    single buffer level.
    """
    out = np.full(len(x), np.nan)
    for i in range(burn, len(x)):
        j = i - h + 1
        if j > 0:
            out[i] = np.percentile(x[:j], alpha)
    return out


def buffers(state, alpha, gamma=None, h=H, burn=BURN):
    """Three rules, all expanding-window, all closed-window:
       B_flat  unconditional quantile of h-day changes      (regulator-like)
       B_cond  quantile of standardised changes x current vol   (linear)
       B_pow   k * vol**gamma, k an expanding quantile          (power)

    gamma may be a scalar (descriptive / sensitivity use) or an array of the
    same length as state (out-of-sample use, from fit_gamma_expanding).
    """
    v, f = state["vol"].values, state["fwd"].values
    z = f / (v * np.sqrt(h))
    out = pd.DataFrame(index=state.index)
    out["vol"], out["fwd"] = v, f
    out["B_flat"] = _expanding_q(f, alpha, burn, h)
    out["B_cond"] = _expanding_q(z, alpha, burn, h) * v * np.sqrt(h)
    if gamma is not None:
        # FIX-5.  With a time-varying exponent the exponent IN FORCE at date i
        # must be applied to the whole closed history when standardising it.
        # Vectorising as _expanding_q(f / v**g) applies g_j to observation j,
        # which is a different (and incoherent) estimator.
        g = (np.full(len(v), float(gamma)) if np.isscalar(gamma)
             else np.asarray(gamma, float))
        bp = np.full(len(v), np.nan)
        for i in range(burn, len(v)):
            j, gi = i - h + 1, g[i]
            if j <= 0 or not np.isfinite(gi):
                continue
            bp[i] = np.percentile(f[:j] / v[:j] ** gi, alpha) * v[i] ** gi
        out["B_pow"] = bp
    return out.dropna()


def fit_gamma(state, alpha=95.0, nq=10, i_end=None):
    """Scaling exponent: required buffer ~ vol**gamma.

    FIX-3: one-sided upper tail, consistent with breaches being f > b.
    i_end limits the estimator to the first i_end rows (for expanding use).
    """
    s = state.iloc[:i_end] if i_end is not None else state
    q = pd.qcut(s["vol"], nq, labels=False)
    x, y = [], []
    for i in range(nq):
        m = q == i
        if m.sum() < 20:
            continue
        x.append(np.log(s["vol"][m].median()))
        y.append(np.log(max(np.percentile(s["fwd"][m], alpha), 1e-8)))
    return float(np.polyfit(np.array(x), np.array(y), 1)[0])


def fit_gamma_expanding(state, alpha=95.0, nq=10, burn=BURN, h=H, step=21):
    """FIX-2.  gamma re-estimated on closed data only, refreshed every `step`
    days and held constant in between (an implementable review cycle, not a
    daily refit).  Returns an array aligned with state.
    """
    n = len(state)
    g = np.full(n, np.nan)
    last = None
    for i in range(burn, n):
        if (i - burn) % step == 0 or last is None:
            j = i - h + 1
            try:
                last = fit_gamma(state, alpha=alpha, nq=nq, i_end=j)
            except Exception:
                pass
        g[i] = last
    return g


# ------------------------------------------------------------- evaluation


def evaluate(B, comp, alpha, h=H):
    """Coverage and procyclicality, on NON-OVERLAPPING windows.

    PRIMARY coverage metric is cond_ratio: breach rate in the top volatility
    tercile divided by the bottom tercile.  A correctly specified rule breaches
    equally in calm and in stress, so cond_ratio -> 1.  Unconditional coverage
    is noisy and secondary.  Evaluate at alpha 95 or 99: at 99.5+ there are
    only 4-9 expected breaches and the estimates are noise.

    cond_ratio is undefined when the calm tercile has no breach; read it
    together with coverage_logit(), which is always defined and testable.
    Tercile thresholds are full-sample percentiles: this is a diagnostic
    split, not an input to any decision, but it must be declared.
    """
    b = B.values[::h]
    f, v = comp["fwd"].values[::h], comp["vol"].values[::h]
    br = f > b
    t1, t2 = np.percentile(v, [33.3, 66.7])
    rlo, rhi = br[v <= t1].mean() * 100, br[v >= t2].mean() * 100
    dB = np.diff(B.values)
    vd = comp["vol"].values[1:]
    up = dB[vd >= np.percentile(vd, 90)]
    up = up[up > 0]
    return dict(
        buf=float(B.mean()),
        rate=float(br.mean() * 100),
        rate_lo=float(rlo),
        rate_hi=float(rhi),
        cond_ratio=float(rhi / rlo) if rlo > 0 else np.inf,
        n_lo=int(br[v <= t1].sum()),
        n_hi=int(br[v >= t2].sum()),
        peak_trough=float(B.max() / B.min()),
        p95_p05=float(np.percentile(B.values, 95) / np.percentile(B.values, 5)),
        topup_hi=float(up.mean()) if len(up) else 0.0,
        max_up_h=float(pd.Series(B.values).diff(h).max()),
    )


def coverage_logit(B, comp, h=H):
    """FIX-4.  Logit of the breach indicator on log(vol), non-overlapping.

    beta = 0 is correct conditional coverage.  beta > 0 means the rule breaches
    more when volatility is high, i.e. the promised confidence level is not
    delivered state by state.  Always defined, has a standard error, and the
    tercile ratio is recoverable as exp(beta * dlogvol) between tercile medians.
    Newton-Raphson on 2 parameters; no external dependency.
    """
    b = B.values[::h]
    f, v = comp["fwd"].values[::h], comp["vol"].values[::h]
    y = (f > b).astype(float)
    X = np.column_stack([np.ones_like(v), np.log(v)])
    beta = np.zeros(2)
    for _ in range(200):
        p = 1.0 / (1.0 + np.exp(-X @ beta))
        W = p * (1 - p)
        Hm = X.T @ (X * W[:, None])
        g = X.T @ (y - p)
        try:
            step = np.linalg.solve(Hm, g)
        except np.linalg.LinAlgError:
            break
        beta = beta + step
        if np.max(np.abs(step)) < 1e-10:
            break
    p = 1.0 / (1.0 + np.exp(-X @ beta))
    W = p * (1 - p)
    cov = np.linalg.pinv(X.T @ (X * W[:, None]))
    se = np.sqrt(np.diag(cov))
    lv = np.log(v)
    t1, t2 = np.percentile(lv, [33.3, 66.7])
    dlv = np.median(lv[lv >= t2]) - np.median(lv[lv <= t1])
    return dict(beta=float(beta[1]), se=float(se[1]),
                z=float(beta[1] / se[1]) if se[1] > 0 else np.nan,
                n=int(len(y)), n_breach=int(y.sum()),
                implied_ratio=float(np.exp(beta[1] * dlv)))


def block_bootstrap_q(x, alpha, L=21, B=2000, seed=SEED):
    """Block bootstrap CI for a tail quantile.  L must be >= the horizon."""
    rng = np.random.default_rng(seed)
    x = np.asarray(x)
    n = len(x)
    nb = int(np.ceil(n / L))
    out = np.empty(B)
    for i in range(B):
        st = rng.integers(0, n - L, size=nb)
        out[i] = np.percentile(np.concatenate([x[s:s + L] for s in st])[:n], alpha)
    return float(np.percentile(x, alpha)), tuple(np.percentile(out, [2.5, 97.5]))
