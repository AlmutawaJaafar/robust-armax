"""
rebuild_all.py -- regenerate every table on the frozen v3 estimator.

Leader pruning (Lemma L4) changed the estimator, so all previously reported
numbers describe a different algorithm and must be regenerated in one pass.

Staged: each table is written to results_all.json as soon as it completes, so
partial progress survives interruption.  Run:  python3 rebuild_all.py [reps]
"""
import json, os, sys, time
import numpy as np

from data_generation import (generate_armax_system, simulate_armax,
                             add_outliers, true_parameter_vector,
                             build_armax_regressor)
from robust_armax import two_stage_v3, pa_pem
from baseline_methods import (ols_armax, lad_armax, huber_armax, arx_only,
                              bip_tau_armax, student_t_em_armax,
                              huber_pem_armax)

BASE = 20260826
OUT = 'results_all.json'
RES = json.load(open(OUT)) if os.path.exists(OUT) else {}


def save(key, val):
    RES[key] = val
    json.dump(RES, open(OUT, 'w'), indent=1)
    print(f"  [saved] {key}", flush=True)


def stat(v):
    v = np.asarray([x for x in v if np.isfinite(x)], float)
    if len(v) == 0:
        return dict(mean=float('nan'), se=float('nan'), n=0)
    return dict(mean=float(v.mean()),
                se=float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else 0.0,
                n=int(len(v)))


def data(a, b, c, n, frac, rep, noise='gaussian', M=5.0):
    """Paired seeds: seed depends ONLY on rep."""
    seed = BASE + rep
    y, u, xi = simulate_armax(a, b, c, n, noise_type=noise, sigma=1.0, seed=seed)
    if frac > 0:
        yt, O, _ = add_outliers(y, int(n * frac), outlier_magnitude=M, seed=seed)
    else:
        yt, O = y.copy(), np.array([], int)
    return y, yt, u, O


FIT = {
    'OLS':          lambda yt, u, P: ols_armax(yt, u, *P)[:4],
    'LAD':          lambda yt, u, P: lad_armax(yt, u, *P)[:4],
    'Huber-IRLS':   lambda yt, u, P: huber_armax(yt, u, *P)[:4],
    'Huber-PEM':    lambda yt, u, P: huber_pem_armax(yt, u, *P)[:4],
    'BIP-ARMA':     lambda yt, u, P: bip_tau_armax(yt, u, *P)[:4],
    'Student-t EM': lambda yt, u, P: student_t_em_armax(yt, u, *P)[:4],
    'ARX-only':     lambda yt, u, P: arx_only(yt, u, *P)[:4],
    'Two-stage':    lambda yt, u, P: two_stage_v3(yt, u, *P)[:4],
    'PA-PEM':       lambda yt, u, P: pa_pem(yt, u, *P)[:4],
}


def err(name, yt, u, P, th):
    try:
        e = np.linalg.norm(FIT[name](yt, u, P)[0] - th)
        return e if np.isfinite(e) else np.nan
    except Exception:
        return np.nan


def pred_mse(name, ytr, utr, yte, ute, P):
    """One-step prediction MSE on a clean test set."""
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


# ======================================================================
if __name__ == '__main__':
    REPS = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    only = sys.argv[2:] if len(sys.argv) > 2 else None
    t00 = time.time()
    a, b, c = generate_armax_system(2, 2, 2, seed=42)
    P0 = (2, 2, 2); th0 = true_parameter_vector(a, b, c)
    ALL = list(FIT)

    def want(k):
        return (only is None or k in only) and k not in RES

    # ---- T1: error vs contamination -----------------------------------
    if want('T1'):
        print("T1: error vs contamination", flush=True)
        o = {}
        for f in [0.0, 0.02, 0.05, 0.10]:
            for m in ALL:
                o[f"{f}|{m}"] = stat([err(m, *data(a, b, c, 500, f, i)[1:3],
                                          P0, th0) for i in range(REPS)])
            print(f"   frac={f} done", flush=True)
        save('T1', o)

    # ---- T3/T6: rates vs n --------------------------------------------
    if want('T3'):
        print("T3/T6: rates vs n", flush=True)
        o = {}
        for n in [200, 500, 1000, 2000, 5000]:
            for f in [0.0, 0.05]:
                for m in ['OLS', 'Two-stage', 'PA-PEM']:
                    es, ea, eb, ec = [], [], [], []
                    for i in range(REPS):
                        _, yt, u, _ = data(a, b, c, n, f, i)
                        try:
                            tt, ah, bh, ch = FIT[m](yt, u, P0)
                            es.append(np.linalg.norm(tt - th0))
                            ea.append(np.linalg.norm(ah - a))
                            eb.append(np.linalg.norm(bh - b))
                            ec.append(np.linalg.norm(ch - c))
                        except Exception:
                            es.append(np.nan)
                    o[f"{n}|{f}|{m}"] = dict(total=stat(es), a=stat(ea),
                                             b=stat(eb), c=stat(ec))
            print(f"   n={n} done", flush=True)
        save('T3', o)

    # ---- T2: propagation factor ---------------------------------------
    if want('T2'):
        print("T2: propagation factor", flush=True)
        o = {}
        for (p, r) in [(1, 1), (2, 1), (2, 2), (3, 2), (3, 3)]:
            aa, bb, cc = generate_armax_system(p, 2, r, seed=42)
            thx = true_parameter_vector(aa, bb, cc); P = (p, 2, r)
            for m in ['Two-stage', 'PA-PEM']:
                o[f"{p}|{r}|{m}"] = stat([
                    err(m, *data(aa, bb, cc, 500, 0.05, i)[1:3], P, thx)
                    for i in range(REPS)])
            o[f"{p}|{r}|factor"] = p + r + 1
            print(f"   p={p},r={r} done", flush=True)
        save('T2', o)

    # ---- T4: noise distributions --------------------------------------
    if want('T4'):
        print("T4: noise distributions", flush=True)
        o = {}
        for nz in ['gaussian', 'student_t', 'laplace']:
            for m in ALL:
                o[f"{nz}|{m}"] = stat([
                    err(m, *data(a, b, c, 500, 0.05, i, noise=nz)[1:3], P0, th0)
                    for i in range(REPS)])
            print(f"   {nz} done", flush=True)
        save('T4', o)

    # ---- T5: timing ----------------------------------------------------
    if want('T5'):
        print("T5: timing", flush=True)
        o = {}
        _, yt, u, _ = data(a, b, c, 500, 0.05, 0)
        for m in ALL:
            ts = []
            for _ in range(5):
                t0 = time.time()
                try:
                    FIT[m](yt, u, P0)
                except Exception:
                    pass
                ts.append(time.time() - t0)
            o[m] = stat(ts)
        save('T5', o)

    # ---- T7: misspecification -----------------------------------------
    if want('T7'):
        print("T7: misspecification", flush=True)
        o = {}
        for P in [(2, 2, 1), (2, 2, 2), (2, 2, 3), (1, 2, 2), (3, 2, 2), (3, 2, 3)]:
            for m in ['OLS', 'BIP-ARMA', 'Huber-PEM', 'Two-stage', 'PA-PEM']:
                v = []
                for i in range(REPS):
                    y, yt, u, _ = data(a, b, c, 700, 0.05, i)
                    v.append(pred_mse(m, yt[:500], u[:500], y[500:], u[500:], P))
                o[f"{P[0]}{P[1]}{P[2]}|{m}"] = stat(v)
            print(f"   {P} done", flush=True)
        save('T7', o)

    # ---- T9: tuning sensitivity ---------------------------------------
    if want('T9'):
        print("T9: tuning sensitivity", flush=True)
        o = {}
        for al in [0.3, 0.5, 0.7, 0.9, 1.0]:
            o[f"alpha|{al}"] = stat([
                np.linalg.norm(two_stage_v3(*data(a, b, c, 500, 0.05, i)[1:3],
                                            2, 2, 2, alpha=al)[0] - th0)
                for i in range(REPS)])
        for w in [0.001, 0.005, 0.01, 0.05, 0.1, 0.2]:
            o[f"omega|{w}"] = stat([
                np.linalg.norm(two_stage_v3(*data(a, b, c, 500, 0.05, i)[1:3],
                                            2, 2, 2, omega_0=w)[0] - th0)
                for i in range(REPS)])
        for C0 in [1.0, 1.5, 2.0, 3.0, 4.0]:
            o[f"C0|{C0}"] = stat([
                np.linalg.norm(two_stage_v3(*data(a, b, c, 500, 0.05, i)[1:3],
                                            2, 2, 2, C0=C0)[0] - th0)
                for i in range(REPS)])
        save('T9', o)

    print(f"\nTOTAL {time.time()-t00:.0f}s", flush=True)
