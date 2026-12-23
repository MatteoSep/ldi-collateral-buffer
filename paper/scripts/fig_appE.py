import numpy as np, matplotlib, re
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pathlib
PAPER = pathlib.Path(__file__).resolve().parents[1]
plt.rcParams.update({'font.family':'DejaVu Serif','font.size':6.6,'axes.linewidth':0.6,
                     'xtick.major.width':0.6,'ytick.major.width':0.6,'legend.frameon':False})

# --- letti direttamente da tables/appE_robustness.tex, nessun ricalcolo -------
rows=[]
for ln in open(str(PAPER / 'tables' / 'appE_robustness.tex'),encoding='utf-8'):
    if not re.match(r'^(BASE|R\d+)', ln.strip()): continue
    c=[x.strip() for x in ln.replace('\\\\','').split('&')]
    f=lambda x: float(x.replace('$-$','-').replace('−','-'))
    rows.append(dict(name=c[0], n=int(c[1].replace('{,}','')), bf=f(c[2]), zf=f(c[3]), pf=f(c[4]),
                     bc=f(c[5]), zc=f(c[6]), pc=f(c[7]), v=c[8]))
print("righe lette:", len(rows))

lab=[]
for r in rows:
    s=re.sub(r'^(BASE|R\d+)\s+','',r['name'])
    s=s.replace('{,}',',').replace('$=$','=').replace('lam=','$\\lambda$=').replace('lambda=','$\\lambda$=')
    s=s.replace('UK 25y real, h=5, $\\lambda$=0.97, expanding','base specification')
    s=s.replace('sub-period ','').replace('horizon ','').replace('drop everything from','drop from')
    s=s.replace(', burn 500','')
    lab.append(f"{r['name'].split()[0]}  {s}")

y=np.arange(len(rows))[::-1]
fig, ax = plt.subplots(1, 2, figsize=(505.027/72, 300/72),
                       gridspec_kw={'width_ratios':[1.0,0.72]})

# ---- pannello A: z della flat rule ----
a=ax[0]
a.axvspan(3.32, 3.98, color='0.90', zorder=0)
a.axvline(1.96, color='0.55', lw=0.7, ls=(0,(3,2)), zorder=1)
for i,(r,yy) in enumerate(zip(rows,y)):
    exc = (r['v'] == 'flat n.s.')   # in A l'eccezione riguarda la flat rule, non la conditional
    base = r['name'].startswith('BASE')
    a.plot([0, r['zf']],[yy,yy], color='0.80', lw=0.5, zorder=2)
    a.plot([r['zf']],[yy], marker='s' if base else 'o', ms=3.4,
           mfc='0.12' if not exc else 'white', mec='0.12', mew=0.8, ls='none', zorder=3)
a.set_yticks(y); a.set_yticklabels(lab, fontsize=5.6)
a.set_xlim(0, 8.4); a.set_ylim(-0.8, len(rows)-0.2)
a.set_xlabel('flat rule: $z$ on the logit slope')
a.set_title('A. the flat rule under twenty-five specifications', fontsize=6.9, loc='left')
a.text(2.02, len(rows)-4.4, 'asymptotic 1.96', fontsize=5.6, color='0.45', rotation=90, va='top')
a.text(3.65, len(rows)-4.4, 'calibrated band,\nbase rule', fontsize=5.6, color='0.42',
       ha='center', va='top')

# ---- pannello B: pc5 della conditional rule, il costo della cura ----
b=ax[1]
pcs=[r['pc'] for r in rows]
b.axvline(57.22, color='0.55', lw=0.7, ls=(0,(3,2)), zorder=1)
for r,yy in zip(rows,y):
    b.plot([0, r['pc']],[yy,yy], color='0.80', lw=0.5, zorder=2)
    excb = (r['v'] == 'cond rejected')   # in B l'eccezione riguarda la conditional rule
    b.plot([r['pc']],[yy], marker='s' if r['name'].startswith('BASE') else 'o', ms=3.4,
           mfc='white' if excb else '0.12', mec='0.12', mew=0.8, ls='none', zorder=3)
b.set_yticks(y); b.set_yticklabels([])
b.set_xlim(0, 95); b.set_ylim(-0.8, len(rows)-0.2)
b.set_xlabel('conditional rule: $\\mathrm{pc}_5$ (bp)')
b.set_title('B. the cost of the cure is not stable', fontsize=6.9, loc='left')
b.text(58.5, len(rows)-4.4, 'base, 57.2', fontsize=5.6, color='0.45', rotation=90, va='top')
print(f"pc5 conditional: min {min(pcs):.2f}  max {max(pcs):.2f}")

for a_ in ax:
    a_.grid(True, axis='x', lw=0.35, color='0.90'); a_.set_axisbelow(True)
    for s in ('top','right','left'): a_.spines[s].set_visible(False)
    a_.tick_params(axis='y', length=0)
fig.tight_layout(pad=0.4)
fig.savefig(str(PAPER / 'figE1.pdf'), format='pdf')
print("salvata")
