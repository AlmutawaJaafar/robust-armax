"""Produces: Remark 7(i) and 7(iii) numbers.

  5.00 / 5.03   closure factor |Otilde|/o on the synthetic nominal design
  0 / 0         misses / false positives under the shipped union rule
  7.43          |Otilde|/o on DaISy under the earliest-index fallback
  12.34         |Otilde|/o on DaISy with no pruning at all
  0.0114        DaISy 5% MSE, shipped
  0.0251        DaISy 5% MSE, union rule forced on
  0.0299        DaISy 5% MSE, largest-residual-only rule forced on

usage:  python3.10 v5_pruning_rules.py <path-to-code-dir> <path-to-dryer.dat>

NOTE on index frames: stage1 returns `detected + start`, i.e. SAMPLE indices,
while the sets handled inside its loop are in REGRESSOR-ROW indices.  Compare
the returned set against the raw outlier indices with NO shift.
"""
import sys
CODE = sys.argv[1] if len(sys.argv) > 1 else '.'
DAT = sys.argv[2] if len(sys.argv) > 2 else 'dryer.dat'
sys.path.insert(0, CODE)
import numpy as np
import robust_armax as R
from data_generation import (generate_armax_system, simulate_armax, add_outliers)

BASE = 20260826
p, q, r = 2, 2, 2


def largest_only(det, p, residuals=None):
    det = np.sort(np.asarray(det, dtype=int))
    if len(det) == 0:
        return det
    runs = [[int(det[0])]]
    for t in det[1:]:
        if t - runs[-1][-1] <= p:
            runs[-1].append(int(t))
        else:
            runs.append([int(t)])
    if residuals is None:
        return np.array([rr[0] for rr in runs], dtype=int)
    return np.array(sorted(rr[int(np.argmax([abs(residuals[j]) for j in rr]))]
                           for rr in runs), dtype=int)


def nopruning(det, p, residuals=None):
    return np.sort(np.asarray(det, dtype=int))


# ---- part 1: synthetic closure factor, misses, false positives ----------
a, b, c = generate_armax_system(p, q, r, seed=0)
print("SYNTHETIC closure factor under the shipped union rule")
print(f"  paper: |Otilde|/o = 5.00 against p+r+1 = {p+r+1}; 0 misses, 0 FP\n")
print(f"{'n':>7}{'eps':>7}{'|closure|/o':>14}{'|kept|/o':>10}{'misses':>8}{'FP':>6}")
for n in (500, 2000):
    for frac in (0.02, 0.05, 0.10):
        cf, kf, ms, fp = [], [], [], []
        for rep in range(20):
            seed = BASE + rep
            y, u, _ = simulate_armax(a, b, c, n, noise_type='gaussian',
                                     sigma=1.0, seed=seed)
            yt, oset, _ = add_outliers(y, int(n * frac),
                                       outlier_magnitude=5.0, seed=seed)
            th, resid, det, s1 = R.stage1(yt, u, p, q)
            clo = R.propagation_closure(det, p, r, len(resid))
            o = max(len(oset), 1)
            O = set(int(t) for t in oset)          # NO shift: det is in sample frame
            D = set(int(x) for x in det)
            cf.append(len(clo) / o); kf.append(len(D) / o)
            ms.append(len(O - D)); fp.append(len(D - O))
        print(f"{n:>7}{frac:>7.0%}{np.mean(cf):>14.2f}{np.mean(kf):>10.2f}"
              f"{np.mean(ms):>8.2f}{np.mean(fp):>6.2f}")

# ---- part 2: DaISy, four pruning configurations -------------------------
d = np.loadtxt(DAT)
u_, y_ = d[:, 0], d[:, 1]
ys, us = (y_ - y_.mean()) / y_.std(), (u_ - u_.mean()) / u_.std()
ntr = min(600, len(y_) - 100)
ytr0, utr0, yte, ute = ys[:ntr], us[:ntr], ys[ntr:], us[ntr:]
P = (3, 2, 2)


def mse(ytr):
    pp, qq, rr_ = P
    try:
        _, ah, bh, ch = R.two_stage_v3(ytr, utr0, pp, qq, rr_)[:4]
    except Exception:
        return np.nan
    lo = max(P); nt = len(yte); yp = np.zeros(nt); xh = np.zeros(nt)
    for t in range(lo, nt):
        v = (sum(ah[i] * yte[t - 1 - i] for i in range(pp))
             + sum(bh[j] * ute[t - j] for j in range(qq + 1))
             + sum(ch[k] * xh[t - 1 - k] for k in range(rr_)))
        yp[t] = v; xh[t] = yte[t] - v
    m = float(np.mean((yte[lo:] - yp[lo:]) ** 2))
    return m if np.isfinite(m) and m < 1e8 else np.nan


og, op = R.ar_gain_ok, R.prune_to_leaders
print("\nDaISy 5% contamination, 20 reps   Table 11 shipped value: 0.0120\n")
print(f"{'configuration':<42}{'MSE':>9}{'s.e.':>9}{'|clo|/o':>10}")
for lab, g, pr in [("SHIPPED (gain fails -> earliest-only)", og, op),
                   ("no pruning at all", og, nopruning),
                   ("forced union (Definition 1)", lambda *a_, **k: True, op),
                   ("forced largest-residual-only", lambda *a_, **k: True, largest_only)]:
    R.ar_gain_ok, R.prune_to_leaders = g, pr
    v, cf = [], []
    for rep in range(20):
        ytr, oset, _ = add_outliers(ytr0.copy(), int(ntr * 0.05),
                                    outlier_magnitude=3.0, seed=BASE + rep)
        v.append(mse(ytr))
        th, resid, det, s1 = R.stage1(ytr, utr0, P[0], P[1])
        clo = R.propagation_closure(det, P[0], P[2], len(resid))
        cf.append(len(clo) / max(len(oset), 1))
    v = np.array(v, float); vv = v[np.isfinite(v)]
    print(f"{lab:<42}{vv.mean():>9.4f}"
          f"{vv.std(ddof=1)/np.sqrt(len(vv)):>9.4f}{np.mean(cf):>10.2f}")
R.ar_gain_ok, R.prune_to_leaders = og, op
print(f"\n  p+r+1 = {P[0]+P[2]+1}   2p+r+1 = {2*P[0]+P[2]+1}")

print("\nPaste this whole output back.")
