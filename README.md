# The Confidence Level of a Fixed Collateral Buffer

**Coverage and procyclicality in the UK liability-driven investment regime.** Paper and full replication code, submitted to the CFA Quant Awards 2026 (Matteo Sepirsi Consalvi, Sapienza University of Rome).

## Question

UK defined benefit schemes hedge interest-rate risk with leveraged LDI funds, and UK regulators set a resilience buffer for those hedges as a fixed rise in gilt yields. The confidence level that such a flat buffer actually delivers had never been measured. The paper measures it by applying to the pension buffer the anti-procyclicality toolkit the Bank of England and ESMA already use for central counterparty margin.

## Main results

On Bank of England gilt curves, out of sample from 2004 to 2026:

- A flat buffer scaled to the closest attainable 5% unconditional coverage gives a fitted **98.1%** confidence at the 10th percentile of rate volatility and **91.9%** at the 90th, against a nominal 95%. The logit slope of breaches on log volatility is **1.664**, where correct conditional coverage would be zero.
- Scaling the buffer by realised volatility removes that dependence (slope 0.146) for 2.1% more average buffer. However, the largest five-day rise in the requirement goes from 0.35 to 55.20 bp, which is £55.7bn of contingent liquidity across the universe against £0.3bn of permanent capital.
- The binding cost is liquidity timing, not capital. The same rule over-corrects on US 30-year yields, so what transfers across markets is the coverage-procyclicality frontier, not the rule.

## Methods

Expanding-window quantile buffers with no look-ahead, EWMA volatility scaling, Kupiec and Christoffersen-style coverage tests, logit tests of conditional coverage, Murphy-Vasios-Vause (2014) procyclicality measures, block-bootstrap confidence intervals, Bonferroni and KS checks, power analysis, effective number of scenarios (Meucci 2012), and a liability engine for the UK DB universe calibrated to the PPF Purple Book 2025. There are robustness checks along twelve axes (horizon, EWMA decay, tenor, subperiods, partition phase, and more).

## Repository layout

```
ldi_collateral_buffer_paper.pdf   submitted paper (27 pages)
src/
  ldi_toolkit.py                  buffers, coverage and procyclicality core
  evaluation.py                   evaluation framework on published definitions
  liabilities.py                  liability engine anchored to Purple Book 2025
  run_*.py                        one script per result: evaluation, frontier,
                                  robustness, ENS, liability gate, figures, ...
  make_appendix_tables.py         writes paper/tables/*.tex from the result CSVs
paper/
  paper.tex, tables/, fig01.pdf, figA1.pdf, figE1.pdf, figI1.pdf
  scripts/fig_appE.py, fig_appI.py  appendix figures E.1 and I.1
```

## Data

Not included. All series are public:

- Bank of England yield curves: daily GLC nominal, real and inflation curves, and OIS (bankofengland.co.uk, "Yield curves").
- Federal Reserve: Gürkaynak-Sack-Wright US Treasury curve (`feds200628.csv`).
- ECB Data Portal: euro area yield curve, 1 to 30 years.
- Pension Protection Fund: Purple Book 2025 and PPF 7800 data.

## Reproduce

Python 3.12, numpy, pandas, scipy, matplotlib, openpyxl; seed 42. The scripts run from `src/` and read raw data from `/mnt/project/` (the original working directory). Point that path to your data folder, then run the `run_*.py` scripts, `make_appendix_tables.py`, and `pdflatex paper.tex` three times from `paper/`.
