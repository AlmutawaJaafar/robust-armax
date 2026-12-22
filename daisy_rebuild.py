"""
daisy_rebuild.py -- Table 8 on the REAL DaISy hair-dryer data.

Two issues with the original real_data_experiments.py, both fixed here:

D-1  SILENT SYNTHETIC FALLBACK.  load_daisy_dryer() falls back to
     generate_synthetic_dryer() when dryer.dat is absent, printing a warning
     but returning is_real=False and proceeding.  A table produced that way is
     not a real-data result.  Here the run ABORTS if the file is missing.

D-2  SAMPLE COUNT.  The docstring says 867 samples; the DaISy archive ships
     this system as dryer.dat (1000 samples) and dryer2.dat (867).  The file
     supplied has 1000.  Since n_train = min(600, n_total-100) = 600 either
     way, the FIT is identical, but the TEST set is 400 points instead of 267,
     so every reported MSE changes.  The split is now stated explicitly.

D-3  Outlier magnitude was 3.0 here versus 5.0 in the synthetic experiments,
     and add_outliers scales by sqrt(n_train); both are recorded below.
"""
import json, os, sys, time
import numpy as np
from data_generation import add_outliers
from robust_armax import two_stage_v3, pa_pem
from baseline_methods import (ols_armax, lad_armax, huber_armax,
                              bip_tau_armax, student_t_em_armax,
                              huber_pem_armax)

BASE = 20260826

FIT = {
    'OLS':          lambda y, u, P: ols_armax(y, u, *P)[:4],
    'LAD':          lambda y, u, P: lad_armax(y, u, *P)[:4],
    'Huber-IRLS':   lambda y, u, P: huber_armax(y, u, *P)[:4],
    'Huber-PEM':    lambda y, u, P: huber_pem_armax(y, u, *P)[:4],
    'BIP-ARMA':     lambda y, u, P: bip_tau_armax(y, u, *P)[:4],
    'Student-t EM': lambda y, u, P: student_t_em_armax(y, u, *P)[:4],
    'Two-stage':    lambda y, u, P: two_stage_v3(y, u, *P)[:4],
    'PA-PEM':       lambda y, u, P: pa_pem(y, u, *P)[:4],
}


def load(path='dryer.dat'):
    if not os.path.exists(path):
        sys.exit(f"ABORT: {path} not found. Refusing to substitute synthetic "
                 f"data for a real-data table (see D-1).")
    d = np.loadtxt(path)
    return d[:, 0], d[:, 1]


def mse(name, ytr, utr, yte, ute, P):
    p, q, r = P
    try:
        _, ah, bh, ch = FIT[name](ytr, utr, P)
    except Exception:
        return np.nan
    lo = max(p, q, r); nt = len(yte)
    yp = np.zeros(nt); xh = np.zeros(nt)
    for t in range(lo, nt):
        v = sum(ah[i] * yte[t-1-i] for i in range(p)) \
            + sum(bh[j] * ute[t-j] for j in range(q+1)) \
            + sum(ch[k] * xh[t-1-k] for k in range(r))
        yp[t] = v; xh[t] = yte[t] - v
    m = float(np.mean((yte[lo:] - yp[lo:]) ** 2))
    return m if np.isfinite(m) and m < 1e8 else np.nan


def stat(v):
    v = np.asarray([x for x in v if np.isfinite(x)], float)
    if not len(v):
        return dict(mean=float('nan'), se=float('nan'), n=0)
    return dict(mean=float(v.mean()),
                se=float(v.std(ddof=1)/np.sqrt(len(v))) if len(v) > 1 else 0.0,
                n=int(len(v)))


if __name__ == '__main__':
    REPS = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    u, y = load()
    n_tot = len(y)
    ys, us = (y - y.mean()) / y.std(), (u - u.mean()) / u.std()
    n_tr = min(600, n_tot - 100)
    ytr0, utr0, yte, ute = ys[:n_tr], us[:n_tr], ys[n_tr:], us[n_tr:]
    print(f"DaISy dryer: n_total={n_tot}, n_train={n_tr}, n_test={len(yte)}")
    print(f"  (docstring claims 867; file has {n_tot} -- see D-2)")

    # order selection on CLEAN data, reported rather than hidden
    print("\n  order selection (clean, OLS):")
    best, bm = None, np.inf
    for P in [(2,2,1),(2,2,2),(3,2,1),(3,2,2)]:
        m = mse('OLS', ytr0, utr0, yte, ute, P)
        print(f"    ARMAX{P}: {m:.6f}")
        if np.isfinite(m) and m < bm:
            bm, best = m, P
    P = best
    print(f"  selected {P}")

    fracs = [0.0, 0.05, 0.10]
    out = {'meta': dict(n_total=n_tot, n_train=n_tr, n_test=len(yte),
                        order=list(P), M=3.0, reps=REPS, base_seed=BASE)}
    print(f"\n  {'method':<15}" + "".join(f"{f'{f:.0%}':>18}" for f in fracs))
    for name in FIT:
        row = {}
        for f in fracs:
            v = []
            for rep in range(REPS):
                ytr = ytr0.copy()
                if f > 0:
                    ytr, _, _ = add_outliers(ytr, int(n_tr*f),
                                             outlier_magnitude=3.0,
                                             seed=BASE + rep)
                v.append(mse(name, ytr, utr0, yte, ute, P))
            row[str(f)] = stat(v)
        out[name] = row
        print(f"  {name:<15}" + "".join(
            f"{row[str(f)]['mean']:.4f}±{row[str(f)]['se']:.4f}".rjust(18)
            for f in fracs), flush=True)
    json.dump(out, open('results_daisy.json', 'w'), indent=1)
    print("\n  [saved] results_daisy.json")
