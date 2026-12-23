"""R15  Are the liability-engine anchors an artefact of one Purple Book vintage?

The engine is calibrated to two numbers from Figure 5.10 of the Purple Book 2025
and everything denominated in pounds descends from them.  If those two numbers
move materially between editions, D_mod = 12.6434 and the 15.74% real share of
PV01 are vintage-specific and the sterling figures in section 6 inherit that.

SCOPE, and why it is narrow.  The 2024 edition changed the roll-forward
methodology and restated 2023 on the new basis, so a 2023 reading is not on the
same footing as 2024 and 2025 and treating it as a third homogeneous point
manufactures stability.  Only 2024 and 2025 are compared.  Two points is not a
trend; the test here is a difference, not a time series, and is reported as one.

Everything below is read from the per-page text layer of the two published
editions in the Project mount, quoted in the log, and recomputed here with the
same arithmetic the engine uses:

    D_mod       = (nominal sensitivity + real sensitivity) / liabilities / 0.001
    real share  = real sensitivity / (nominal + real)
    PV01        = liabilities x D_mod x 1e-4

with each sensitivity taken as the average of the up and down legs of Figure
5.10, which is what the engine's targets are.
"""
import json

# --- Purple Book Figure 5.10, verbatim from the published editions -----------
# 2024: PPFThePurpleBook2024.pdf, page 19 of the bundle, "Figure 5.10 | ...
#       as at 31 March 2024 (base = GBP 947.9 billion)"
#       nominal -0.1pp 958.6 / +0.1pp 937.0 ; real -0.1pp 950.1 / +0.1pp 945.6
# 2025: PensionProtectionFundPurpleBook2025accessible.pdf, page 21 of the
#       bundle, "... as at 31 March 2025 (base = GBP 854.2 billion)"
#       nominal -0.1pp 863.3 / +0.1pp 845.1 ; real -0.1pp 855.9 / +0.1pp 852.5
VINTAGES = {
    2024: dict(base=947.9, assets=1_167.1,
               nom_dn=958.6, nom_up=937.0, real_dn=950.1, real_up=945.6,
               fig59_03pp=4.0, fig59_01pp=1.3),
    2025: dict(base=854.2, assets=1_068.1,
               nom_dn=863.3, nom_up=845.1, real_dn=855.9, real_up=852.5,
               fig59_03pp=3.7, fig59_01pp=1.2),
}

SEP = "=" * 96
print(SEP)
print("R15  liability-engine anchors, Purple Book 2024 against 2025")
print(SEP)
print("  2024 and 2025 only.  The 2024 edition changed the roll-forward")
print("  methodology and restated 2023, so pre-2024 vintages are not on the")
print("  same basis and are deliberately excluded.  Two points, not a trend.\n")

out = {}
for yr, v in VINTAGES.items():
    nom = ((v["nom_dn"] - v["base"]) + (v["base"] - v["nom_up"])) / 2.0
    real = ((v["real_dn"] - v["base"]) + (v["base"] - v["real_up"])) / 2.0
    tot = nom + real
    d_mod = tot / v["base"] / 0.001
    share = real / tot
    pv01 = v["base"] * d_mod * 1e-4
    chord = v["fig59_03pp"] / 0.3          # the Figure 5.9 chord, for contrast
    out[yr] = dict(nom=nom, real=real, tot=tot, d_mod=d_mod,
                   share=share, pv01=pv01, chord=chord, base=v["base"],
                   assets=v["assets"])
    print(f"  {yr}")
    print(f"    s179 liabilities, GBP bn                {v['base']:>10.1f}")
    print(f"    +-0.1pp nominal only, GBP bn            {nom:>10.2f}"
          f"   (legs {v['nom_dn'] - v['base']:+.1f} / {v['base'] - v['nom_up']:+.1f})")
    print(f"    +-0.1pp real only, GBP bn               {real:>10.2f}"
          f"   (legs {v['real_dn'] - v['base']:+.1f} / {v['base'] - v['real_up']:+.1f})")
    print(f"    total PV01 per 0.1pp, GBP bn            {tot:>10.2f}")
    print(f"    D_mod = total / liabilities / 0.001     {d_mod:>10.4f} years")
    print(f"    real share of PV01                      {share * 100:>10.2f} %")
    print(f"    liability PV01, GBP bn/bp               {pv01:>10.4f}")
    print(f"    Figure 5.9 chord {v['fig59_03pp']}/0.3            "
          f"{chord:>10.2f} years  (understates D_mod: convexity)")
    print()

a, b = out[2024], out[2025]
print(SEP)
print("  change, 2024 -> 2025")
print(SEP)


def line(name, x, y, unit="", pct=True):
    d = y - x
    rel = (d / x * 100.0) if x else float("nan")
    tail = f"   {rel:+7.2f} %" if pct else ""
    print(f"  {name:<38s}{x:>10.4f}{y:>12.4f}{d:>+11.4f} {unit}{tail}")


print(f"  {'':38s}{'2024':>10s}{'2025':>12s}{'change':>11s}")
line("D_mod, years", a["d_mod"], b["d_mod"], "y")
line("real share of PV01, %", a["share"] * 100, b["share"] * 100, "pp")
line("liability PV01, GBP bn/bp", a["pv01"], b["pv01"], "")
line("s179 liabilities, GBP bn", a["base"], b["base"], "")

print()
print("  READING.  The two anchors the engine is calibrated to are NOT stable")
print("  across the two comparable vintages, and the direction is informative:")
print(f"    D_mod falls {a['d_mod']:.4f} -> {b['d_mod']:.4f} years, "
      f"{(b['d_mod'] / a['d_mod'] - 1) * 100:+.2f}%")
print(f"    the real share of PV01 falls {a['share'] * 100:.2f} -> "
      f"{b['share'] * 100:.2f}%")
print("  Falling duration is what a year of rising real yields and a year of")
print("  run-off both produce, and it is the same direction the Pensions")
print("  Regulator reports for LDI exposure duration (about 20 years at end-2021")
print("  to about 13 at 31 March 2025).  This is a moving quantity, not a")
print("  mis-measured constant.")
print()
print("  CONSEQUENCE FOR THE PAPER.  Every sterling figure in section 6 is")
print("  stated as at 31 March 2025 and inherits the 2025 anchors.  On the 2024")
print("  anchors the same identity gives:")
for tag, r in (("2024", a), ("2025", b)):
    n350 = 350 * r["pv01"] * 0.9349
    print(f"    {tag}: 350 bp x PV01 {r['pv01']:.4f} x 93.49% = "
          f"GBP {n350:,.1f}bn = {n350 / r['assets'] * 100:.1f}% of assets "
          f"({r['assets']:,.1f}bn)")
print("  so the qualitative statement --- the worked total does not bind in")
print("  aggregate --- survives the vintage change, while the exact percentage")
print("  does not. The paper must date its figures, which it does.")
print()
print("  LIMIT OF THIS TEST.  Two observations.  It shows the anchors move; it")
print("  cannot show how, and no trend is claimed.  Pre-2024 editions are not")
print("  comparable and were not opened for this purpose.")

print("\n" + json.dumps({str(k): {kk: round(vv, 6) for kk, vv in v.items()}
                         for k, v in out.items()}, indent=2))
