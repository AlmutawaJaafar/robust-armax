"""
make_figures.py -- produce the two figures the rate claims need.

NOTE: Figure 1 below is superseded.  The Figure 1 of the revised paper is
produced by make_fig_ratesA.py; the PA-PEM panel drawn here belongs to the
propagation-aware robust PEM section, which was removed in the revision.
Only the Fig. 2 (bias identification) output of this script is used.

Fig. 1  log-log error vs n for the two-stage estimator and PA-PEM, clean and
        5% contaminated, with fitted slopes and the predicted B_1 floor drawn
        as a horizontal line.  This is the visual counterpart of Table 3 and
        of the claim that the two-stage estimator sits AT its floor while
        PA-PEM attains the parametric rate.

Fig. 2  the B_1 identification: Stage-1 ARX-block error vs n on clean data,
        the same error after subtracting the predicted bias
        Sigma^{-1} b_pop, and the predicted floor.  Slope of the debiased
        curve should be ~ -1/2.

Both are written as PDF (vector) for inclusion via graphicx.
"""
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams.update({
    'font.size': 9, 'axes.labelsize': 9, 'legend.fontsize': 8,
    'xtick.labelsize': 8, 'ytick.labelsize': 8,
    'figure.dpi': 200, 'savefig.bbox': 'tight', 'axes.grid': True,
    'grid.alpha': 0.25, 'grid.linewidth': 0.5,
})

R = json.load(open('results_all.json'))
NS = [200, 500, 1000, 2000, 5000]
B1 = 0.246


def series(frac, method):
    return np.array([R['T3'][f'{n}|{frac}|{method}']['total']['mean'] for n in NS])


def se(frac, method):
    return np.array([R['T3'][f'{n}|{frac}|{method}']['total']['se'] for n in NS])


# ---------------------------------------------------------------- Fig 1
fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.7), sharey=True)
for ax, frac, ttl in zip(axes, [0.0, 0.05], ['clean', r'$5\%$ contamination']):
    for m, mk, col in [('Two-stage', 'o', '#1f4e79'), ('PA-PEM', 's', '#a83232')]:
        y, e = series(frac, m), se(frac, m)
        sl = np.polyfit(np.log(NS), np.log(y), 1)[0]
        ax.errorbar(NS, y, yerr=e, marker=mk, ms=4, lw=1.2, color=col, capsize=2,
                    label=f'{m}  (slope ${sl:+.3f}$)')
    ax.axhline(B1, ls=':', lw=1.0, color='0.35')
    ax.text(NS[0] * 1.05, B1 * 0.90, r'$B_1 = 0.246$', ha='left', va='top',
            fontsize=7.5, color='0.35')
    ref = series(frac, 'PA-PEM')[0] * (np.array(NS, float) / NS[0]) ** -0.5
    ax.plot(NS, ref, ls='--', lw=0.9, color='0.55', label=r'$n^{-1/2}$ reference')
    ax.set_xscale('log'); ax.set_yscale('log')
    ax.set_xlabel(r'$n$'); ax.set_title(ttl, fontsize=9)
    ax.legend(frameon=False, loc='lower left')
axes[0].set_ylabel(r'$\|\hat\theta-\theta^*\|_2$')
fig.savefig('fig_rates.pdf')
print("wrote fig_rates.pdf")

# ---------------------------------------------------------------- Fig 2
ns2 = [500, 2000, 8000, 32000]
alg = np.array([0.2912, 0.2499, 0.2441, 0.2446])      # Stage-1 ARX, clean
deb = np.array([0.1079, 0.0451, 0.0245, 0.0130])      # after subtracting bias
fig, ax = plt.subplots(figsize=(3.4, 2.7))
s1 = np.polyfit(np.log(ns2), np.log(alg), 1)[0]
s2 = np.polyfit(np.log(ns2), np.log(deb), 1)[0]
ax.plot(ns2, alg, 'o-', ms=4, lw=1.2, color='#1f4e79',
        label=f'Stage-1 error  (slope ${s1:+.3f}$)')
ax.plot(ns2, deb, 's-', ms=4, lw=1.2, color='#2e7d32',
        label=f'minus $\\Sigma^{{-1}}b_{{\\rm pop}}$  (slope ${s2:+.3f}$)')
ax.axhline(B1, ls=':', lw=1.0, color='0.35')
# place the floor label below the dotted line and right of the data,
# so it no longer runs through the Stage-1 curve
ax.text(ns2[-1], B1 * 0.93, r'predicted $B_1=0.246$', fontsize=7.5,
        color='0.35', ha='right', va='top')
ax.set_xscale('log'); ax.set_yscale('log')
ax.set_xlabel(r'$n$'); ax.set_ylabel(r'$\|\hat\theta_{\rm arx}-\theta^*_{\rm arx}\|_2$')
ax.legend(frameon=False, loc='lower left')
fig.savefig('fig_bias.pdf')
print("wrote fig_bias.pdf")
print(f"  Fig1 slopes: 2stg clean {np.polyfit(np.log(NS),np.log(series(0.0,'Two-stage')),1)[0]:+.3f}"
      f" / PA-PEM clean {np.polyfit(np.log(NS),np.log(series(0.0,'PA-PEM')),1)[0]:+.3f}")
print(f"  Fig2 slopes: raw {s1:+.3f} / debiased {s2:+.3f}")
