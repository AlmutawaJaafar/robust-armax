#!/usr/bin/env python3.10
"""
huber_scale_rerun.py -- re-run ONLY the two Huber baselines with a
MAD-scaled Huber threshold, and compare against the absolute threshold
currently reported.

Why: Table 2 reports delta = 1.345 applied as an ABSOLUTE threshold to the
raw residuals for Huber-IRLS and Huber-PEM, while the proposed method uses
delta_H = 1.345 * s_hat with s_hat a MAD scale estimate (robust_armax.stage1).
Standard Huber M-estimation always uses a robust scale, so a referee can
argue part of the reported gap is a baseline-configuration effect.

This script changes NOTHING on disk except its own two output files.
It does not touch results_all.json or results_daisy.json.

Protocol is copied from rebuild_all.py and daisy_rebuild.py so the
comparison is paired: same system, same seeds (BASE + rep), same orders,
same contamination levels, same error metrics.

Run from the directory holding baseline_methods.py etc.:

    python3.10 huber_scale_rerun.py              # 30 reps  (matches the paper)
    python3.10 huber_scale_rerun.py 10           # 10 reps, quick look first

Writes: huber_scale_synth.json, huber_scale_daisy.json
"""
import json
import os
import sys
import time

import numpy as np

from data_generation import (generate_armax_system, simulate_armax,
                             add_outliers, true_parameter_vector)
from baseline_methods import huber_armax, huber_pem_armax, ols_armax
from robust_armax import two_stage_v3
from proposed_method import compute_mad

BASE = 20260826
KAPPA = 1.345


# ----------------------------------------------------------------------
# shared helpers (verbatim protocol from the existing drivers)
# ----------------------------------------------------------------------
def stat(v):
    v = np.asarray([x for x in v if np.isfinite(x)], float)
    if len(v) == 0:
        return dict(mean=float('nan'), se=float('nan'), n=0)
    return dict(mean=float(v.mean()),
                se=float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else 0.0,
                n=int(len(v)))


def data(a, b, c, n, frac, rep, noise='gaussian', M=5.0):
    """Paired seeds: seed depends ONLY on rep.  (rebuild_all.data)"""
    seed = BASE + rep
    y, u, xi = simulate_armax(a, b, c, n, noise_type=noise, sigma=1.0, seed=seed)
    if frac > 0:
        yt, O, _ = add_outliers(y, int(n * frac), outlier_magnitude=M, seed=seed)
    else:
        yt, O = y.copy(), np.array([], int)
    return y, yt, u, O


def innovations(ah, bh, ch, y, u, P):
    """One-step innovations of a fitted ARMAX model on (y, u)."""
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
    """MAD of the OLS innovations -- the starting scale estimate."""
    try:
        _, ah, bh, ch = ols_armax(y, u, *P)[:4]
        s = compute_mad(innovations(ah, bh, ch, y, u, P))
        return float(s) if np.isfinite(s) and s > 0 else None
    except Exception:
        return None


def fit_mad_scaled(fn, y, u, P, refinements=1):
    """
    Fit with delta = KAPPA * MAD(residuals), refining the scale from the
    model's own innovations.  Returns (theta, a, b, c, delta_used).
    """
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
# PART 1 -- synthetic, parameter error  (the Table 3 protocol)
# ----------------------------------------------------------------------
def run_synth(reps):
    print("=" * 74)
    print("PART 1  synthetic ARMAX(2,2,2), n=500, parameter error ||theta-theta*||")
    print("=" * 74)
    a, b, c = generate_armax_system(2, 2, 2, seed=42)
    P = (2, 2, 2)
    th0 = true_parameter_vector(a, b, c)
    fracs = [0.0, 0.02, 0.05, 0.10]

    variants = {
        'Huber-IRLS  abs  d=1.345': ('irls', 'abs'),
        'Huber-IRLS  MAD  d=1.345s': ('irls', 'mad'),
        'Huber-PEM   abs  d=1.345': ('pem', 'abs'),
        'Huber-PEM   MAD  d=1.345s': ('pem', 'mad'),
        'Two-stage   (reference)': ('two', '-'),
        'OLS         (reference)': ('ols', '-'),
    }
    fn_of = {'irls': huber_armax, 'pem': huber_pem_armax}

    out = {'meta': dict(reps=reps, base_seed=BASE, order=list(P),
                        n=500, M=5.0, fracs=fracs)}
    deltas = {k: [] for k in variants}

    print(f"\n  {'variant':<28}" + "".join(f"{f'{f:.0%}':>16}" for f in fracs))
    for label, (kind, mode) in variants.items():
        row = {}
        for f in fracs:
            vals = []
            for rep in range(reps):
                _, yt, u, _ = data(a, b, c, 500, f, rep)
                try:
                    if kind == 'two':
                        th = two_stage_v3(yt, u, *P)[0]
                    elif kind == 'ols':
                        th = ols_armax(yt, u, *P)[0]
                    elif mode == 'abs':
                        th = fn_of[kind](yt, u, *P)[0]
                    else:
                        res = fit_mad_scaled(fn_of[kind], yt, u, P)
                        if res is None:
                            vals.append(np.nan)
                            continue
                        th = res[0]
                        deltas[label].append(res[4])
                    e = float(np.linalg.norm(th - th0))
                    vals.append(e if np.isfinite(e) else np.nan)
                except Exception:
                    vals.append(np.nan)
            row[str(f)] = stat(vals)
        out[label] = row
        print(f"  {label:<28}" + "".join(
            f"{row[str(f)]['mean']:.4f}±{row[str(f)]['se']:.4f}".rjust(16)
            for f in fracs), flush=True)

    print("\n  mean delta actually used by the MAD variants:")
    for k, v in deltas.items():
        if v:
            print(f"    {k:<28} {np.mean(v):.4f}   "
                  f"(absolute variant uses {KAPPA})")
            out.setdefault('delta_used', {})[k] = float(np.mean(v))

    json.dump(out, open('huber_scale_synth.json', 'w'), indent=1)
    print("\n  [saved] huber_scale_synth.json")
    return out


# ----------------------------------------------------------------------
# PART 2 -- DaISy dryer, prediction MSE  (the Table 10 protocol)
# ----------------------------------------------------------------------
def run_daisy(reps):
    print()
    print("=" * 74)
    print("PART 2  DaISy hair dryer, one-step prediction MSE on a clean test set")
    print("=" * 74)
    if not os.path.exists('dryer.dat'):
        print("  SKIPPED: dryer.dat not found in this directory.")
        return None

    d = np.loadtxt('dryer.dat')
    u, y = d[:, 0], d[:, 1]
    n_tot = len(y)
    ys = (y - y.mean()) / y.std()
    us = (u - u.mean()) / u.std()
    n_tr = min(600, n_tot - 100)
    ytr0, utr0, yte, ute = ys[:n_tr], us[:n_tr], ys[n_tr:], us[n_tr:]
    P = (2, 2, 2)
    print(f"  n_total={n_tot}, n_train={n_tr}, n_test={len(yte)}, order={P}")

    s0 = pilot_scale(ytr0, utr0, P)
    if s0:
        print(f"  clean OLS innovation MAD = {s0:.4f}  ->  an absolute "
              f"delta=1.345 is {KAPPA / s0:.1f} x that scale")
        print(f"  a MAD-scaled threshold would instead be "
              f"delta = {KAPPA * s0:.4f}")

    def predict_mse(ah, bh, ch):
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

    fracs = [0.0, 0.05, 0.10]
    variants = {
        'Huber-IRLS  abs  d=1.345': ('irls', 'abs'),
        'Huber-IRLS  MAD  d=1.345s': ('irls', 'mad'),
        'Huber-PEM   abs  d=1.345': ('pem', 'abs'),
        'Huber-PEM   MAD  d=1.345s': ('pem', 'mad'),
        'Two-stage   (reference)': ('two', '-'),
        'OLS         (reference)': ('ols', '-'),
    }
    fn_of = {'irls': huber_armax, 'pem': huber_pem_armax}
    out = {'meta': dict(reps=reps, base_seed=BASE, order=list(P),
                        n_train=n_tr, n_test=len(yte), M=3.0, fracs=fracs,
                        clean_ols_mad=s0)}

    print(f"\n  {'variant':<28}" + "".join(f"{f'{f:.0%}':>16}" for f in fracs))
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
                    elif kind == 'ols':
                        _, ah, bh, ch = ols_armax(ytr, utr0, *P)[:4]
                    elif mode == 'abs':
                        _, ah, bh, ch = fn_of[kind](ytr, utr0, *P)[:4]
                    else:
                        res = fit_mad_scaled(fn_of[kind], ytr, utr0, P)
                        if res is None:
                            vals.append(np.nan)
                            continue
                        _, ah, bh, ch, _ = res
                    vals.append(predict_mse(ah, bh, ch))
                except Exception:
                    vals.append(np.nan)
            row[str(f)] = stat(vals)
        out[label] = row
        print(f"  {label:<28}" + "".join(
            f"{row[str(f)]['mean']:.4f}±{row[str(f)]['se']:.4f}".rjust(16)
            for f in fracs), flush=True)

    json.dump(out, open('huber_scale_daisy.json', 'w'), indent=1)
    print("\n  [saved] huber_scale_daisy.json")
    return out


# ----------------------------------------------------------------------
def summarise(sy, da):
    print()
    print("=" * 74)
    print("SUMMARY -- does the reported gap survive a scaled baseline?")
    print("=" * 74)

    def ratio(tag, res, f_lo, f_hi):
        if res is None:
            return
        print(f"\n  {tag}")
        for base in ('Huber-IRLS', 'Huber-PEM'):
            for mode in ('abs', 'MAD'):
                key = [k for k in res
                       if k.startswith(base) and f'  {mode} ' in k]
                if not key:
                    continue
                r = res[key[0]]
                lo = r[str(f_lo)]['mean']
                hi = r[str(f_hi)]['mean']
                if np.isfinite(lo) and lo > 0 and np.isfinite(hi):
                    print(f"    {base:<12} {mode:<4} clean={lo:.4f}  "
                          f"contaminated={hi:.4f}  degradation={hi/lo:.2f}x")
        ts = [k for k in res if k.startswith('Two-stage')]
        if ts:
            r = res[ts[0]]
            lo, hi = r[str(f_lo)]['mean'], r[str(f_hi)]['mean']
            if np.isfinite(lo) and lo > 0:
                print(f"    {'Two-stage':<12} {'-':<4} clean={lo:.4f}  "
                      f"contaminated={hi:.4f}  degradation={hi/lo:.2f}x")

    ratio("synthetic, 0% -> 10% contamination", sy, 0.0, 0.10)
    ratio("DaISy, 0% -> 10% contamination", da, 0.0, 0.10)
    print("\n  Compare the 'abs' rows against the numbers currently in the paper")
    print("  (they should match), then read the 'MAD' rows: those are what a")
    print("  referee would call a correctly configured Huber baseline.")


if __name__ == '__main__':
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    t0 = time.time()
    print(f"reps = {reps}   (paper uses 30)\n")
    sy = run_synth(reps)
    da = run_daisy(reps)
    summarise(sy, da)
    print(f"\ntotal wall time {time.time() - t0:.1f} s")
    print("paste this whole output back.")
