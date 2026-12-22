"""Regenerate fig_ratesA.pdf (Figure 1 of paperA) from results_all.json.

Two panels, clean and 5% contamination, two-stage estimator only, with the
predicted B_1 floor and an n^{-1/2} reference anchored at the n=200 value.

    python3.10 make_fig_ratesA.py            # reads ./results_all.json
    python3.10 make_fig_ratesA.py --inline   # uses the values hardcoded below
"""
import json
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FixedFormatter, NullFormatter

plt.rcParams.update({
    "font.size": 9, "axes.labelsize": 9, "legend.fontsize": 8,
    "xtick.labelsize": 8, "ytick.labelsize": 8,
    "figure.dpi": 200, "savefig.bbox": "tight", "axes.grid": True,
    "grid.alpha": 0.25, "grid.linewidth": 0.5,
})

NS = [200, 500, 1000, 2000, 5000]
B1 = 0.246

# 30-replication run of 2026-11-30 (m_0 = 13, invertibility guard at 0.90)
INLINE = {
    0.0:  ([0.3302, 0.3183, 0.2975, 0.2871, 0.2889],
           [0.0114, 0.0097, 0.0066, 0.0047, 0.0029]),
    0.05: ([0.3343, 0.3166, 0.2955, 0.2805, 0.2801],
           [0.0164, 0.0105, 0.0069, 0.0057, 0.0036]),
}

if "--inline" in sys.argv:
    get = lambda f: (np.array(INLINE[f][0]), np.array(INLINE[f][1]))
    src = "inline values"
else:
    R = json.load(open("results_all.json"))
    def get(f):
        d = [R["T3"][f"{n}|{f}|Two-stage"]["total"] for n in NS]
        return np.array([x["mean"] for x in d]), np.array([x["se"] for x in d])
    src = "results_all.json"

fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.7), sharey=True)
for ax, frac, ttl in zip(axes, [0.0, 0.05], ["clean", r"$5\%$ contamination"]):
    y, e = get(frac)
    sl = np.polyfit(np.log(NS), np.log(y), 1)[0]
    ax.errorbar(NS, y, yerr=e, marker="o", ms=4, lw=1.2, color="#1f4e79",
                capsize=2, label=f"Two-stage  (slope ${sl:+.3f}$)")
    ax.axhline(B1, ls=":", lw=1.0, color="0.35")
    ax.text(NS[0] * 1.05, B1 * 0.90, r"$B_1 = 0.246$", ha="left", va="top",
            fontsize=7.5, color="0.35")
    ref = y[0] * (np.array(NS, float) / NS[0]) ** -0.5
    ax.plot(NS, ref, ls="--", lw=0.9, color="0.55",
            label=r"$n^{-1/2}$ reference")
    ax.set_xscale("log")
    ax.set_yscale("log")
    # major ticks only, plain integer labels: the default log minor-tick
    # labels overlap and are illegible at this figure width
    ax.xaxis.set_major_locator(FixedLocator(NS))
    ax.xaxis.set_major_formatter(FixedFormatter([str(n) for n in NS]))
    ax.xaxis.set_minor_locator(FixedLocator([]))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel(r"$n$")
    ax.set_title(ttl, fontsize=9)
    ax.legend(frameon=False, loc="lower left")
    print(f"  {ttl:<22s} slope {sl:+.4f}")
axes[0].set_ylabel(r"$\|\hat\theta-\theta^*\|_2$")
fig.tight_layout()
fig.savefig("fig_ratesA.pdf")
print(f"wrote fig_ratesA.pdf from {src}")
