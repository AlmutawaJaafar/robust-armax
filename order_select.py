"""Reproduce Table 1 (model-order selection on the DaISy dryer) in full.

Imports the split and the prediction-MSE routine from daisy_rebuild.py, so
the test-MSE column is computed exactly as the DaISy table's is, and adds
the three columns daisy_rebuild never printed: training residual variance,
AIC and BIC.

    python3.10 order_select.py

Run it in the folder holding dryer.dat, daisy_rebuild.py and the rest.
"""
import numpy as np

from baseline_methods import ols_armax
from daisy_rebuild import load, mse

ORDERS = [(1, 2, 1), (2, 2, 1), (2, 2, 2), (3, 2, 1),
          (3, 2, 2), (3, 2, 3), (4, 2, 2)]
CANDIDATES = ORDERS[:5]          # the five above the rule in Table 1


def train_resid_var(ytr, utr, P):
    """One-step training residual variance of the OLS-ARMAX fit."""
    p, q, r = P
    _, ah, bh, ch = ols_armax(ytr, utr, *P)[:4]
    lo = max(p, q, r)
    n = len(ytr)
    xh = np.zeros(n)
    res = []
    for t in range(lo, n):
        v = (sum(ah[i] * ytr[t - 1 - i] for i in range(p))
             + sum(bh[j] * utr[t - j] for j in range(q + 1))
             + sum(ch[k] * xh[t - 1 - k] for k in range(r)))
        xh[t] = ytr[t] - v
        res.append(xh[t])
    return float(np.mean(np.square(res))), len(res)


if __name__ == '__main__':
    u, y = load()
    n_tot = len(y)
    ys, us = (y - y.mean()) / y.std(), (u - u.mean()) / u.std()
    n_tr = min(600, n_tot - 100)
    ytr, utr, yte, ute = ys[:n_tr], us[:n_tr], ys[n_tr:], us[n_tr:]
    print(f"DaISy dryer: n_total={n_tot}, n_train={n_tr}, n_test={len(yte)}")
    print("clean data, OLS-ARMAX, k = p + (q+1) + r\n")
    print(f"{'order':>10}{'k':>4}{'n_eff':>7}{'sigma2':>12}"
          f"{'AIC':>11}{'BIC':>11}{'test MSE':>12}")

    rows = []
    for P in ORDERS:
        p, q, r = P
        k = p + (q + 1) + r
        s2, n_eff = train_resid_var(ytr, utr, P)
        aic = n_eff * np.log(s2) + 2 * k
        bic = n_eff * np.log(s2) + k * np.log(n_eff)
        tm = mse('OLS', ytr, utr, yte, ute, P)
        rows.append((P, k, n_eff, s2, aic, bic, tm))
        mark = '' if P in CANDIDATES else '   (outside candidate set)'
        print(f"{str(P):>10}{k:>4}{n_eff:>7}{s2:>12.6f}"
              f"{aic:>11.1f}{bic:>11.1f}{tm:>12.6f}{mark}")

    cand = [x for x in rows if x[0] in CANDIDATES]
    print("\nover the candidate set:")
    for lab, i, best in (('AIC', 4, min), ('BIC', 5, min),
                         ('test MSE', 6, min)):
        w = best(cand, key=lambda x: x[i])
        print(f"  {lab:<9} selects {w[0]}")

    allr = rows
    a = min(allr, key=lambda x: x[4])
    b = min(allr, key=lambda x: x[5])
    t = min(allr, key=lambda x: x[6])
    sel = [x for x in rows if x[0] == (3, 2, 2)][0]
    print("\nwidening the set:")
    print(f"  AIC      selects {a[0]}, better than (3,2,2) by "
          f"{sel[4]-a[4]:.1f} nats")
    print(f"  BIC      selects {b[0]}")
    print(f"  test MSE selects {t[0]}, better than (3,2,2) by "
          f"{sel[6]-t[6]:.2e}")
    top3 = sorted(allr, key=lambda x: x[6])[:3]
    print(f"  top three test MSEs span "
          f"{top3[-1][6]-top3[0][6]:.2e}")
    print("\nPaste this whole output back.")
