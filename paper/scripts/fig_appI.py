import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pathlib
PAPER = pathlib.Path(__file__).resolve().parents[1]
plt.rcParams.update({'font.family':'DejaVu Serif','font.size':7.2,'axes.linewidth':0.6,
                     'xtick.major.width':0.6,'ytick.major.width':0.6,'legend.frameon':False})
B = np.linspace(0, 0.06, 601)
Ts=[15,20,25,30]; styles=['-','--','-.',':']
fig, ax = plt.subplots(1, 2, figsize=(499.557/72, 214.932/72))

for T, st in zip(Ts, styles):
    ax[0].plot(B*1e4, 100*(1-np.exp(-T*B)), color='0.12', ls=st, lw=1.1, label=f'$T={T}$')
    ax[0].plot(B*1e4, 100*(T*B - 0.5*T**2*B**2), color='0.64', ls=st, lw=1.1)
    bs = 1e4/T
    ax[0].plot([bs],[50.0], ls='none', color='0.30', marker='o', ms=3.2, mfc='white', mec='0.30', mew=0.8, zorder=6)
ax[0].axvspan(300, 400, color='0.91', zorder=0)
ax[0].text(350, 2.0, 'regulatory band', ha='center', fontsize=6.2, color='0.35')
ax[0].axhline(50, color='0.45', lw=0.5, ls=(0,(1,2)), zorder=1)
ax[0].text(10, 51.8, 'truncated formula ceiling', fontsize=6.2, color='0.45')
ax[0].set_xlabel('parallel rise in yields, $B$ (bp)')
ax[0].set_ylabel('loss (% of gross exposure)')
ax[0].set_title('A. exact loss (dark) and the prescribed second order (light)', fontsize=7.2, loc='left')
ax[0].set_xlim(0,600); ax[0].set_ylim(0,80)
ax[0].legend(loc='upper left', fontsize=6.2, handlelength=2.2, borderpad=0.2)

Bd=np.linspace(50,600,551)
for T, st in zip(Ts, styles):
    loss2=T*(Bd/1e4)-0.5*T**2*(Bd/1e4)**2
    Btrue=-np.log(np.clip(1-loss2,1e-9,None))/T*1e4
    peak=1e4/T; m=Bd<=peak
    ax[1].plot(Bd[m],Btrue[m], color='0.12', ls=st, lw=1.1, label=f'$T={T}$')
    ax[1].plot(Bd[~m],Btrue[~m], color='0.12', ls=st, lw=1.1, alpha=0.28)
    ax[1].plot([peak],[-np.log(1-(T*(peak/1e4)-0.5*T**2*(peak/1e4)**2))/T*1e4],
               ls='none', color='0.30', marker='o', ms=3.2, mfc='white', mec='0.30', mew=0.8, zorder=6)
ax[1].plot([50,600],[50,600], color='0.55', lw=0.7, ls=(0,(4,3)), zorder=1)
ax[1].text(322, 346, 'no error', fontsize=6.2, color='0.45', rotation=41)
ax[1].axvspan(300,400, color='0.91', zorder=0)
ax[1].plot([300],[272], ls='none', marker='s', ms=3.4, color='0.12', zorder=7)
ax[1].annotate('told 300, withstands 272', xy=(300,272), xytext=(96,330),
               fontsize=6.2, color='0.12',
               arrowprops=dict(arrowstyle='-', lw=0.6, color='0.35'))
ax[1].set_xlabel('resilience the prescribed calculation reports (bp)')
ax[1].set_ylabel('resilience actually withstood (bp)')
ax[1].set_title('B. what a fund is told it withstands against what it does', fontsize=7.2, loc='left')
ax[1].set_xlim(50,600); ax[1].set_ylim(50,440)
ax[1].legend(loc='upper left', fontsize=6.2, handlelength=2.2, borderpad=0.2)
for a in ax:
    a.grid(True, lw=0.35, color='0.89'); a.set_axisbelow(True)
    for s in ('top','right'): a.spines[s].set_visible(False)
fig.tight_layout(pad=0.4)
fig.savefig(str(PAPER / 'figI1.pdf'), format='pdf')
print("ok")
