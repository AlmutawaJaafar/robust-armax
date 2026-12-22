#!/usr/bin/env python3.10
"""
huber_scale_daisy2.py -- corrected Part 2.

Fixes the error in huber_scale_rerun.py, which hard-coded ARMAX(2,2,2)
while Table 10 of the paper uses ARMAX(3,2,2).  This script performs the
order-selection step exactly as daisy_rebuild.py does and then runs at the
SELECTED order, so the 'abs' rows are directly comparable to Table 10.

It also reports the median and the maximum alongside mean +/- SE, and counts
divergent replications, because Huber-PEM showed a standard error as large
as its mean at order (2,2,2).

Changes nothing on disk except its own output file.  Does NOT touch
results_daisy.json or results_all.json.

Run from the directory holding baseline_methods.py etc.:

    python3.10 huber_scale_daisy2.py              # 30 reps, selected order
    python3.10 huber_scale_daisy2.py 10           # 10 reps, quick look
    python3.10 huber_scale_daisy2.py 30 3,2,2     # force an order

Writes: huber_scale_daisy_fixed.json
"""
import json
import os
import sys
import time

import numpy as np

from data_generation import add_outliers
from baseline_methods import (ols_armax, lad_armax, huber_armax,
                              bip_tau_armax, student_t_em_armax,
                              huber_pem_armax)
from robust_armax import two_stage_v3
from proposed_method import compute_mad

BASE = 20260826
KAPPA = 1.345


# ----------------------------------------------------------------------
def load(path='dryer.dat'):
    if not os.path.exists(path):
        sys.exit(f"ABORT: {path} not found in {os.getcwd()}")
    d = np.loadtxt(path)
    return d[:, 0], d[:, 1]


def stat(v):
    v = np.asarray([x for x in v if np.isfinite(x)], float)
    if len(v) == 0:
        return dict(mean=float('nan'), se=float('nan'), med=float('nan'),
                    mx=float('nan'), n=0)
    return dict(mean=float(v.mean()),
                se=float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else 0.0,
                med=float(np.median(v)),
                mx=float(v.max()),
                n=int(len(v)))


def innovations(ah, bh, ch, y, u, P):
    p, q, r = P
    lo = max(p, q, r)
    n = len(y)
    xh = np.zeros(n)
    for t in range(lo, n):
        v = (sum(ah[i] * y[t - 1 - i] for i in range(p))
             + sum(bh[j] * u[t - j] for j in range(q + 1))
             + sum(ch[k] * xh[t - 1 - k] for k in range(r)))
        xh[t] = y[t] - v
    return xh[lo:]


def pilot_scale(y, u, P):
    try:
        _, ah, bh, ch = ols_armax(y, u, *P)[:4]
        s = compute_mad(innovations(ah, bh, ch, y, u, P))
        return float(s) if np.isfinite(s) and s > 0 else None
    except Exception:
        return None


def fit_mad_scaled(fn, y, u, P, refinements=1):
    s = pilot_scale(y, u, P)
    if s is None:
        return None
    delta = max(KAPPA * s, 1e-9)
    out = fn(y, u, *P, delta=delta)[:4]
    for _ in range(refinements):
        th, ah, bh, ch = out
        e = innovations(ah, bh, ch, y, u, P)
        s_new = compute_mad(e)
        if not np.isfinite(s_new) or s_new <= 0:
            break
        delta = max(KAPPA * float(s_new), 1e-9)
        out = fn(y, u, *P, delta=delta)[:4]
    return (*out, delta)


# ----------------------------------------------------------------------
if __name__ == '__main__':
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    forced = None
    if len(sys.argv) > 2:
        forced = tuple(int(x) for x in sys.argv[2].split(','))

    t0 = time.time()
    u, y = load()
    n_tot = len(y)
    ys = (y - y.mean()) / y.std()
    us = (u - u.mean()) / u.std()
    n_tr = min(600, n_tot - 100)
    ytr0, utr0, yte, ute = ys[:n_tr], us[:n_tr], ys[n_tr:], us[n_tr:]
    print(f"DaISy dryer: n_total={n_tot}, n_train={n_tr}, n_test={len(yte)}")
    print(f"reps = {reps}   (paper uses 30)")

    def predict_mse(ah, bh, ch, P):
        p, q, r = P
        lo = max(p, q, r)
        nt = len(yte)
        yp = np.zeros(nt)
        xh = np.zeros(nt)
        for t in range(lo, nt):
            v = (sum(ah[i] * yte[t - 1 - i] for i in range(p))
                 + sum(bh[j] * ute[t - j] for j in range(q + 1))
                 + sum(ch[k] * xh[t - 1 - k] for k in range(r)))
            yp[t] = v
            xh[t] = yte[t] - v
        m = float(np.mean((yte[lo:] - yp[lo:]) ** 2))
        return m if np.isfinite(m) and m < 1e8 else np.nan

    # ---- order selection on CLEAN data, as daisy_rebuild.py does -------
    print("\n  order selection (clean, OLS test MSE):")
    best, bm = None, np.inf
    for P in [(2, 2, 1), (2, 2, 2), (3, 2, 1), (3, 2, 2)]:
        try:
            _, ah, bh, ch = ols_armax(ytr0, utr0, *P)[:4]
            m = predict_mse(ah, bh, ch, P)
        except Exception:
            m = np.nan
        print(f"    ARMAX{P}: {m:.6f}")
        if np.isfinite(m) and m < bm:
            bm, best = m, P
    P = forced if forced else best
    print(f"  selected {best}" + (f"   -- OVERRIDDEN to {P}" if forced else ""))
    print(f"  (the paper's Table 10 reports ARMAX(3,2,2))")

    s0 = pilot_scale(ytr0, utr0, P)
    if s0:
        print(f"\n  clean OLS innovation MAD at order {P} = {s0:.4f}")
        print(f"  absolute delta=1.345 is {KAPPA / s0:.1f} x that scale; "
              f"a MAD-scaled threshold would be {KAPPA * s0:.4f}")

    fracs = [0.0, 0.05, 0.10]
    variants = {
        'OLS': ('ols', '-'),
        'LAD': ('lad', '-'),
        'Huber-IRLS  abs': ('irls', 'abs'),
        'Huber-IRLS  MAD': ('irls', 'mad'),
        'Huber-PEM   abs': ('pem', 'abs'),
        'Huber-PEM   MAD': ('pem', 'mad'),
        'BIP-ARMA': ('bip', '-'),
        'Student-t EM': ('stu', '-'),
        'Two-stage': ('two', '-'),
    }
    simple = {'ols': ols_armax, 'lad': lad_armax, 'bip': bip_tau_armax,
              'stu': student_t_em_armax}
    hub = {'irls': huber_armax, 'pem': huber_pem_armax}

    out = {'meta': dict(reps=reps, base_seed=BASE, order=list(P),
                        selected_order=list(best), n_train=n_tr,
                        n_test=len(yte), M=3.0, fracs=fracs,
                        clean_ols_mad=s0)}

    print(f"\n  {'variant':<18}" + "".join(f"{f'{f:.0%}':>18}" for f in fracs))
    for label, (kind, mode) in variants.items():
        row = {}
        for f in fracs:
            vals = []
            for rep in range(reps):
                ytr = ytr0.copy()
                if f > 0:
                    ytr, _, _ = add_outliers(ytr, int(n_tr * f),
                                             outlier_magnitude=3.0,
                                             seed=BASE + rep)
                try:
                    if kind == 'two':
                        _, ah, bh, ch = two_stage_v3(ytr, utr0, *P)[:4]
                    elif kind in simple:
                        _, ah, bh, ch = simple[kind](ytr, utr0, *P)[:4]
                    elif mode == 'abs':
                        _, ah, bh, ch = hub[kind](ytr, utr0, *P)[:4]
                    else:
                        res = fit_mad_scaled(hub[kind], ytr, utr0, P)
                        if res is None:
                            vals.append(np.nan)
                            continue
                        _, ah, bh, ch, _ = res
                    vals.append(predict_mse(ah, bh, ch, P))
                except Exception:
                    vals.append(np.nan)
            row[str(f)] = stat(vals)
        out[label] = row
        print(f"  {label:<18}" + "".join(
            f"{row[str(f)]['mean']:.4f}±{row[str(f)]['se']:.4f}".rjust(18)
            for f in fracs), flush=True)

    # ---- spread diagnostics: where mean and median disagree ------------
    print(f"\n  spread check (mean / median / max), {reps} replications:")
    print(f"  {'variant':<18}" + "".join(f"{f'{f:.0%}':>26}" for f in fracs))
    for label in variants:
        cells = []
        for f in fracs:
            r = out[label][str(f)]
            cells.append(f"{r['mean']:.3f}/{r['med']:.3f}/{r['mx']:.3f}"
                         .rjust(26))
        print(f"  {label:<18}" + "".join(cells))

    print("\n  A mean far above the median means a few replications diverged")
    print("  and dominate the average; that is what to watch for in Huber-PEM.")

    json.dump(out, open('huber_scale_daisy_fixed.json', 'w'), indent=1)
    print(f"\n  [saved] huber_scale_daisy_fixed.json")
    print(f"\ntotal wall time {time.time() - t0:.1f} s")
    print("paste this whole output back.")
