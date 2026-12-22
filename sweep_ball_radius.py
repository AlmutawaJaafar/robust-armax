"""Group C items 1-3: ||DPhi|| on balls LARGER than the 0.10 the paper uses.

WHY
---
Hypothesis 2 asks for an R_c containing the iterates AND an Lbar<1 on that
ball.  Section 7.5 verifies the second at R_c = 0.10, but Table 5 puts the
realised ||c_hat - c*||_2 between 0.153 and 0.177, so the fixed point sits
OUTSIDE the ball the constant was measured on.  Three questions follow:

  item 1 (the submission blocker)
      what is max||DPhi|| on B(c*, R) for R = 0.18 and 0.20, i.e. a ball
      that does contain the realised fixed points?
  item 2 (external audit M2)
      on the restated hypothesis -- a convex set containing both the
      initialiser 0 and c* -- does contraction hold?  They report 30/30 at
      n=2000 with max 0.671 on B(0, 0.50), 29/30 at n=500 with one value
      1.028, and (3,2,3) unsupported at 1.04 and 1.20.
  item 3 (external audit M3b)
      they claim ||DPhi|| already reaches 1.48 on B(c*, 0.20), which would
      also contradict the paper's [0.92,0.94] failure range.

HOW
---
Phi, the grid and the numerical Jacobian are taken verbatim from your
sweep_ma_radius.py, with three generalisations: the ball radius, the ball
CENTRE (c* or the origin, since the restated hypothesis is centred on a set
containing 0), and the fitted MA order r, so the order sweep of item 2 can
use the same code.  Nothing of yours is modified or re-implemented.

    python3.10 sweep_ball_radius.py              # 10 reps, as the paper
    python3.10 sweep_ball_radius.py 30           # 30, as the audit reports
    python3.10 sweep_ball_radius.py 10 . dryer.dat

Grid density matters at larger radii: a 25-point grid that resolves
B(c*,0.10) samples B(0,0.50) far more thinly, so each ball is measured at
both 25 and 100 points and both are printed.  A maximum that rises with
density is a maximum that was under-resolved.
"""
import sys, os

_av = sys.argv[1:]
REPS = 10
if _av and _av[0].isdigit():
    REPS = int(_av.pop(0))
CODE = _av[0] if len(_av) > 0 else os.getcwd()
sys.path.insert(0, CODE)

import numpy as np
from data_generation import simulate_armax, add_outliers, true_parameter_vector
from robust_armax import (irls_huber, threshold_regressor, propagation_closure,
                          clean_residuals, _sigma_clean, stage1)

BASE = 20260826
p, q = 2, 2
a = np.array([0.5, -0.3])
b = np.array([1.0, 0.5, -0.3])
omega0, eps_nom = 0.01, 0.05
TAU_MA = (3.0 / (omega0 * eps_nom)) ** 0.25
C_STAR = np.array([0.4, -0.2])          # the nominal design of the paper


def make_Phi(rc, closure, lo, n, r):
    """Raw (undamped) Stage-2 update map -- verbatim from sweep_ma_radius.py,
    with r passed in rather than taken from module scope."""
    clo_local = {t - lo for t in closure if lo <= t < n}

    def Phi(c):
        xi = rc.copy()
        for t in range(lo, n):
            v = 0.0
            for j in range(len(c)):
                v += c[j] * xi[t - 1 - j]
            xi[t] = rc[t] - v
        n_eff = n - lo
        Pm = np.zeros((n_eff, r))
        for t in range(n_eff):
            for j in range(r):
                Pm[t, j] = xi[t + lo - 1 - j]
        Pth = threshold_regressor(Pm, TAU_MA)
        er = rc[lo:]
        w = np.ones(n_eff)
        for t in clo_local:
            if 0 <= t < n_eff:
                w[t] = omega0
        s = _sigma_clean(er - Pth @ c, clo_local, 0, n_eff)
        dH = max(1.345 * s, 1e-9)
        return irls_huber(Pth, er, dH, w, theta_init=c)
    return Phi


def max_jac(Phi, centre, Rc, r, m=25, seed=0):
    """Largest operator norm of the numerical Jacobian over a grid in
    B(centre, Rc) -- the same construction as sweep_ma_radius.max_jac."""
    rng = np.random.default_rng(seed)
    pts = [centre]
    for _ in range(m - 1):
        v = rng.standard_normal(r)
        v = v / max(np.linalg.norm(v), 1e-12)
        pts.append(centre + Rc * v * rng.uniform(0.2, 1.0))
    worst = 0.0
    hstep = 1e-4
    for c in pts:
        J = np.zeros((r, r))
        try:
            for j in range(r):
                e = np.zeros(r); e[j] = hstep
                J[:, j] = (Phi(c + e) - Phi(c - e)) / (2 * hstep)
            s = np.linalg.svd(J, compute_uv=False)[0]
        except Exception:
            continue
        if np.isfinite(s):
            worst = max(worst, float(s))
    return worst


def one_fit(n, frac, rep, r_fit):
    """Run Stage 1 once and return the pieces Phi needs."""
    seed = BASE + rep
    y, u, _ = simulate_armax(a, b, C_STAR, n, noise_type='gaussian',
                             sigma=1.0, seed=seed)
    yt, _, _ = add_outliers(y, int(n * frac), outlier_magnitude=5.0, seed=seed)
    th1, resid, det, start1 = stage1(yt, u, p, q)
    closure = propagation_closure(det, p, r_fit, len(resid))
    lo = max(start1, r_fit)
    rc = clean_residuals(resid, closure, lo, len(resid), r=r_fit)
    return make_Phi(rc, closure, lo, len(resid), r_fit)


def fixed_point(n, frac, rep, r_fit, iters=40):
    """Iterate the raw Phi to its fixed point and report where it sits."""
    Phi = one_fit(n, frac, rep, r_fit)
    c = np.zeros(r_fit)
    for _ in range(iters):
        nc = Phi(c)
        if not np.all(np.isfinite(nc)):
            return None
        if np.linalg.norm(nc - c) < 1e-10:
            c = nc; break
        c = 0.7 * nc + 0.3 * c          # the algorithm's damping
    return c


def sweep(label, centre, radii, r_fit, n, frac, reps):
    print(f"\n  {label}   (r={r_fit}, n={n}, eps={frac:.0%}, {reps} reps)")
    print(f"    {'R':>6}{'m':>5}{'mean':>9}{'min':>9}{'max':>9}{'reps>=1':>10}")
    for Rc in radii:
        for m in (25, 100):
            vals = []
            for rep in range(reps):
                try:
                    Phi = one_fit(n, frac, rep, r_fit)
                    vals.append(max_jac(Phi, centre, Rc, r_fit, m=m, seed=rep))
                except Exception as e:
                    print(f"      (rep {rep} failed: {type(e).__name__}: {e})")
            if not vals:
                continue
            v = np.array(vals, float)
            nbad = int(np.sum(v >= 1.0))
            print(f"    {Rc:>6.2f}{m:>5}{np.nanmean(v):>9.3f}{np.nanmin(v):>9.3f}"
                  f"{np.nanmax(v):>9.3f}{f'{nbad}/{len(v)}':>10}", flush=True)


def max_jac_boundary(Phi, centre, Rc, r, m=240, seed=0):
    """Largest operator norm of the numerical Jacobian over a grid ON the
    BOUNDARY of B(centre, Rc).  ||DPhi|| grows with the MA root radius and
    hence with ||c||, so the supremum over the ball is attained on its
    boundary; a radially-spread interior grid under-samples exactly there."""
    pts = []
    if r == 2:
        th = np.linspace(0.0, 2.0 * np.pi, m, endpoint=False)
        for a in th:
            pts.append(centre + Rc * np.array([np.cos(a), np.sin(a)]))
    else:
        rng = np.random.default_rng(seed)
        for _ in range(m):
            v = rng.standard_normal(r)
            pts.append(centre + Rc * v / max(np.linalg.norm(v), 1e-12))
    worst = 0.0
    hstep = 1e-4
    for c in pts:
        J = np.zeros((r, r))
        try:
            for j in range(r):
                e = np.zeros(r); e[j] = hstep
                J[:, j] = (Phi(c + e) - Phi(c - e)) / (2 * hstep)
            worst = max(worst, float(np.linalg.svd(J, compute_uv=False)[0]))
        except Exception:
            continue
    return worst


def boundary_report(n, frac, reps, R0, r_fit=2, m=240):
    vals = []
    for rep in range(reps):
        try:
            Phi = one_fit(n, frac, rep, r_fit)
        except Exception:
            continue
        vals.append(max_jac_boundary(Phi, np.zeros(r_fit), R0, r_fit, m=m,
                                     seed=1000 + rep))
    v = np.array(vals)
    return v


def invariance(n, frac, reps, R0, r_fit=2, m=200):
    """Does Phi map B(0,R0) into itself?  Banach needs this, and it does not
    follow from contraction plus a fixed point inside the ball."""
    worst, out = 0.0, 0
    tot = 0
    for rep in range(reps):
        try:
            Phi = one_fit(n, frac, rep, r_fit)
        except Exception:
            continue
        rng = np.random.default_rng(1000 + rep)
        for _ in range(m):
            v = rng.standard_normal(r_fit)
            v = v / max(np.linalg.norm(v), 1e-12)
            c = R0 * v * rng.uniform(0.0, 1.0) ** (1.0 / r_fit)
            try:
                img = float(np.linalg.norm(Phi(c)))
            except Exception:
                continue
            tot += 1
            worst = max(worst, img)
            if img > R0:
                out += 1
    return worst, out, tot


if __name__ == '__main__':
    print("sweep_ball_radius.py -- Group C items 1-3")
    print(f"nominal c* = {C_STAR}, root radius 0.690, tau_ma = {TAU_MA:.3f}")
    print(f"||c*||_2 = {np.linalg.norm(C_STAR):.4f}; Table 5 puts the realised")
    print("||c_hat - c*||_2 between 0.153 and 0.177\n")

    # ---- item 1 + item 3: balls around c* that contain the fixed point ----
    for n in (500, 2000):
        sweep("ITEM 1/3  ball around c*", C_STAR,
              [0.10, 0.18, 0.20, 0.30], 2, n, 0.05, REPS)

    # ---- where IS the fixed point?  measure, do not infer from Table 5 ----
    print("\n  WHERE THE FIXED POINT ACTUALLY SITS (damped iteration from 0)")
    print(f"    {'n':>6}{'||c_hat-c*||':>14}{'||c_hat||':>11}"
          f"{'min R_c needed':>16}{'min R_0 needed':>16}")
    need_c, need_0 = [], []
    for n in (500, 2000):
        dc, d0 = [], []
        for rep in range(REPS):
            try:
                ch = fixed_point(n, 0.05, rep, 2)
            except Exception:
                ch = None
            if ch is None:
                continue
            dc.append(float(np.linalg.norm(ch - C_STAR)))
            d0.append(float(np.linalg.norm(ch)))
        if dc:
            print(f"    {n:>6}{np.mean(dc):>14.4f}{np.mean(d0):>11.4f}"
                  f"{max(dc):>16.4f}{max(d0):>16.4f}")
            need_c.append(max(dc)); need_0.append(max(d0))
    if need_c:
        print(f"    -> a c*-centred ball needs R_c >= {max(need_c):.3f};"
              f" an origin-centred one needs R_0 >= {max(need_0):.3f}")
        print("    (the audit's restated hypothesis uses R_0 = 0.50, which")
        print("     only contains the fixed point if the second number is below it)")

    # ---- item 2: the restated hypothesis, a set containing 0 and c* ----
    for n in (500, 2000):
        sweep("ITEM 2  ball around the origin (contains 0 and c*)",
              np.zeros(2), [0.50, 0.65], 2, n, 0.05, REPS)

    # ---- item 2, order sweep: r = 1, 2, 3 on B(0, 0.50) ----
    print("\n  ITEM 2  order sweep on B(0, 0.50), n=2000, eps=5%")
    print(f"    {'r_fit':>7}{'m':>5}{'mean':>9}{'min':>9}{'max':>9}{'reps>=1':>10}")
    for r_fit in (1, 2, 3):
        for m in (25, 100):
            vals = []
            for rep in range(REPS):
                try:
                    Phi = one_fit(2000, 0.05, rep, r_fit)
                    vals.append(max_jac(Phi, np.zeros(r_fit), 0.50, r_fit,
                                        m=m, seed=rep))
                except Exception as e:
                    print(f"      (r={r_fit} rep {rep} failed: "
                          f"{type(e).__name__}: {e})")
            if vals:
                v = np.array(vals, float)
                print(f"    {r_fit:>7}{m:>5}{np.nanmean(v):>9.3f}"
                      f"{np.nanmin(v):>9.3f}{np.nanmax(v):>9.3f}"
                      f"{f'{int(np.sum(v>=1.0))}/{len(v)}':>10}", flush=True)

    # ---- is B(0,R0) forward invariant?  Banach needs Phi(C) subset C ----
    print("\n  IS B(0,R0) FORWARD INVARIANT?  (Banach needs Phi(C) in C;")
    print("   contraction plus a fixed point inside C does NOT imply it)")
    print(f"    {'n':>6}{'R0':>7}{'max ||Phi(c)||':>16}{'points outside':>16}")
    for n in (500, 2000):
        for R0 in (0.50, 0.65):
            w, out, tot = invariance(n, 0.05, REPS, R0)
            print(f"    {n:>6}{R0:>7.2f}{w:>16.4f}"
                  f"{f'{out}/{tot}':>16}", flush=True)
    print("    max ||Phi(c)|| <= R0 with 0 outside means the ball is invariant")
    print("    and the Banach argument closes on it.")

    # ---- BOUNDARY GRID: the supremum lives on the boundary ----
    print("\n  BOUNDARY GRID on ||c||=R0  (240 pts, 30 reps)")
    print("   ||DPhi|| grows with ||c||, so the sup over the ball is on its")
    print("   boundary; the interior grid above under-samples there.")
    print(f"    {'n':>6}{'R0':>7}{'mean':>9}{'max':>9}{'reps>=1':>10}")
    for n in (500, 2000):
        v = boundary_report(n, 0.05, 30, 0.50)
        if len(v):
            print(f"    {n:>6}{0.50:>7.2f}{v.mean():>9.3f}{v.max():>9.3f}"
                  f"{f'{int((v>=1).sum())}/{len(v)}':>10}", flush=True)
    print("    carry Lbar = the max over 30 reps, not the interior-grid value")

    print()
    print("  READING IT")
    print("  item 1/3: if max at R=0.18 and 0.20 stays below 1, the paper's")
    print("    Lbar<1 survives at a radius containing the fixed point and the")
    print("    blocker closes.  If it reaches ~1.48 at R=0.20 the audit is")
    print("    right and Theorem 2's constant does not apply to the runs.")
    print("  item 2: compare with their 0.671 at n=2000 and the single 1.028")
    print("    at n=500 on B(0,0.50).")
    print("  order sweep: they report r<=2 supported and r=3 not (1.04, 1.20).")
    print("  If a max rises between m=25 and m=100, the 25-point grid the")
    print("  paper uses is under-resolving that ball.")
    print("\nPaste this whole output back.")
