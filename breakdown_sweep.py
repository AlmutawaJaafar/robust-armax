#!/usr/bin/env python3
"""Breakdown sweep up to the ceiling the separated model allows.

add_outliers enforces a minimum gap of 5 between outliers, so the
separated contamination model saturates near eps = 0.126 at n = 500:
requesting 15%, 20% or 30% all yield the same ~62.8 outliers.  This
script therefore sweeps to that ceiling and REPORTS THE REALISED
fraction alongside the requested one, so the saturation is visible
rather than hidden.

Answers Reviewer 2's question "how does the method behave when the
conditions required for the theoretical guarantee are not satisfied?"
for the contamination fraction specifically.

Assumption 7 requires eps < 1/(3(p+r+1)+1) = 1/16 = 6.25% for
ARMAX(2,2,2).  Table 3 stops at eps = 10%.  This sweeps 10-30% and
locates where the estimator actually breaks down.

Uses rebuild_all.py's own data(), err() and stat() helpers, and the
same paired-seed convention (BASE + rep), so the numbers are directly
comparable with Table 3.

Usage, from the directory holding rebuild_all.py:
    python3.10 breakdown_sweep.py            # 30 reps, as Table 3
    python3.10 breakdown_sweep.py 10         # quick look

Writes results_breakdown.json and prints a ready-to-read table.
"""
import json
import sys
import time

import numpy as np

from data_generation import generate_armax_system, true_parameter_vector
from rebuild_all import data, err, stat          # reuse, do not re-implement

EPS = [0.10, 0.11, 0.12, 0.125, 0.15]   # 0.15 is requested, not realisable
METHODS = ['Two-stage', 'ARX-only', 'Huber-IRLS', 'OLS']
N = 500
P0 = (2, 2, 2)
OUT = 'results_breakdown.json'


def main():
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    a, b, c = generate_armax_system(2, 2, 2, seed=42)
    th0 = true_parameter_vector(a, b, c)

    # Assumption 7 limit for ARMAX(2,2,2)
    p, q, r = P0
    lim = 1.0 / (3 * (p + r + 1) + 1)
    print(f"Assumption 7 limit: eps < {lim:.4f}  ({100*lim:.2f}%)")
    print(f"n = {N}, reps = {reps}, methods = {', '.join(METHODS)}\n")

    res = {}
    t0 = time.time()
    for f in EPS:
        res[f"{f}"] = {}
        got = [len(data(a, b, c, N, f, i)[3]) for i in range(reps)]
        res[f"{f}"]['realised'] = dict(mean=float(np.mean(got)),
                                       frac=float(np.mean(got) / N))
        for m in METHODS:
            vals = [err(m, *data(a, b, c, N, f, i)[1:3], P0, th0)
                    for i in range(reps)]
            res[f"{f}"][m] = stat(vals)
        row = res[f"{f}"]['Two-stage']
        rl = res[f"{f}"]['realised']
        print(f"  requested {f:.3f} -> realised {rl['frac']:.3f} "
              f"({rl['mean']:.1f} outliers) | two-stage = {row['mean']:.4f} "
              f"+/- {row['se']:.4f}  (n={row['n']}/{reps})", flush=True)
        json.dump(res, open(OUT, 'w'), indent=1)

    print(f"\n[saved] {OUT}   ({time.time()-t0:.0f}s)\n")

    # ---- summary table -------------------------------------------------
    hdr = (f"{'req':>6s} {'real':>6s} " +
           " ".join(f"{m:>14s}" for m in METHODS))
    print(hdr)
    print("-" * len(hdr))
    for f in EPS:
        cells = []
        for m in METHODS:
            s = res[f"{f}"][m]
            cells.append("diverged" if s['n'] == 0
                         else f"{s['mean']:.3f}+/-{s['se']:.3f}")
        print(f"{f:>6.3f} {res[f'{f}']['realised']['frac']:>6.3f} "
              + " ".join(f"{c:>14s}" for c in cells))

    # ---- where does it break? -----------------------------------------
    base = res[f"{EPS[0]}"]['Two-stage']['mean']
    print(f"\nTwo-stage at eps=0.10: {base:.4f}")
    for f in EPS[1:]:
        s = res[f"{f}"]['Two-stage']
        if s['n'] == 0:
            print(f"  eps={f:.2f}: all {reps} replications failed")
        else:
            print(f"  eps={f:.2f}: {s['mean']:.4f}  "
                  f"({s['mean']/base:.2f}x the 10% value, "
                  f"{reps - s['n']} failures)")
    print("\nPaste this whole output back.")


if __name__ == '__main__':
    main()
