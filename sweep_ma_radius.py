"""R2.3: when can the Stage-2 contraction hypothesis be expected to hold,
and what happens when it does not?

The paper already reports that every grid point with ||DPhi||>=1 has MA root
radius in [0.92,0.94].  This sweeps the root radius directly, from 0.30 to
0.95, and at each value measures

  max ||DPhi||_op  over a grid in B(c*, 0.10)      (the hypothesis itself)
  G = ||1/C*||_1                                   (the predicted mechanism)
  L_Phi from eq:LPhi                               (the closed-form bound)
  two-stage parameter error, guard off and guard on

c* is built with roots at rho*exp(+-i pi/3), i.e. c* = [-rho, rho^2], so the
root radius is exactly rho.
"""
import sys, os

# Usage:  python3.10 sweep_ma_radius.py [REPS] [CODE_DIR] [DRYER.DAT]
# REPS defaults to 10, which is what the paper's spread claims rest on;
# at 3 reps the across-replication spread is not resolved.
_av = sys.argv[1:]
REPS = 10
if _av and _av[0].isdigit():
    REPS = int(_av.pop(0))
CODE = _av[0] if len(_av) > 0 else os.getcwd()
DAT  = _av[1] if len(_av) > 1 else os.path.join(CODE, 'dryer.dat')
sys.path.insert(0, CODE)
import numpy as np
from data_generation import simulate_armax, add_outliers, true_parameter_vector
import robust_armax as R
from robust_armax import (irls_huber, threshold_regressor, propagation_closure,
                          clean_residuals, _sigma_clean, stage1, two_stage_v3)

BASE = 20260826
p, q, r = 2, 2, 2
a = np.array([0.5, -0.3])
b = np.array([1.0, 0.5, -0.3])
omega0, eps_nom = 0.01, 0.05
TAU_MA = (3.0 / (omega0 * eps_nom)) ** 0.25
KAPPA_MA2 = 0.447          # paper's kappa_ma^2 on the nominal design


def c_of_radius(rho):
    """MA roots at rho*exp(+-i pi/3): z^2 - rho z + rho^2."""
    return np.array([-rho, rho ** 2])


def gain_G(c, N=3000):
    """||1/C*(z)||_1 = sum_s |h_s|, h the impulse response of 1/C*."""
    h = np.zeros(N); h[0] = 1.0
    for s in range(1, N):
        h[s] = -sum(c[j] * h[s - 1 - j] for j in range(len(c)) if s - 1 - j >= 0)
        if not np.isfinite(h[s]) or abs(h[s]) > 1e12:
            return np.inf
    return float(np.abs(h).sum())


def make_Phi(rc, closure, lo, n):
    """The raw (undamped) Stage-2 update map Phi, exactly as in stage2."""
    clo_local = {t - lo for t in closure if lo <= t < n}

    def Phi(c):
        xi = rc.copy()
        for t in range(lo, n):
            v = 0.0
            for j in range(r):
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


def max_jac(Phi, cstar, Rc=0.10, m=25, seed=0):
    rng = np.random.default_rng(seed)
    worst = 0.0
    pts = [cstar] + [cstar + Rc * (lambda v: v / max(np.linalg.norm(v), 1e-12))(
        rng.standard_normal(r)) * rng.uniform(0.2, 1.0) for _ in range(m - 1)]
    for c in pts:
        J = np.zeros((r, r))
        hstep = 1e-4
        for j in range(r):
            e = np.zeros(r); e[j] = hstep
            J[:, j] = (Phi(c + e) - Phi(c - e)) / (2 * hstep)
        s = np.linalg.svd(J, compute_uv=False)[0]
        if np.isfinite(s):
            worst = max(worst, float(s))
    return worst


RADII = [0.30, 0.50, 0.70, 0.80, 0.85, 0.90, 0.92, 0.95]
n, frac = 2000, 0.05

print("Stage-2 contraction vs MA root radius")
print(f"ARMAX(2,2,2), n={n}, eps={frac:.0%}, {REPS} reps, grid 25 pts in B(c*,0.10)\n")
print("max||DPhi|| columns are PER-REPLICATION statistics of the grid max;")
print("'reps>=1' counts replications in which contraction demonstrably fails.\n")
print(f"{'radius':>7}{'G':>9}{'L_Phi':>9}{'mean':>8}{'min':>8}{'max':>8}"
      f"{'reps>=1':>9}{'err g-off':>11}{'err g-on':>10}")
rows = []
for rho in RADII:
    cs = c_of_radius(rho)
    G = gain_G(cs)
    ts = true_parameter_vector(a, b, cs)
    jacs, e_off, e_on = [], [], []
    for rep in range(REPS):
        seed = BASE + rep
        y, u, _ = simulate_armax(a, b, cs, n, noise_type='gaussian',
                                 sigma=1.0, seed=seed)
        yt, _, _ = add_outliers(y, int(n * frac), outlier_magnitude=5.0, seed=seed)
        th1, resid, det, start1 = stage1(yt, u, p, q)
        closure = propagation_closure(det, p, r, len(resid))
        lo = max(start1, r)
        rc = clean_residuals(resid, closure, lo, len(resid), r=r)
        jacs.append(max_jac(make_Phi(rc, closure, lo, len(resid)), cs, seed=rep))
        for tag, marg in (('off', 10.0), ('on', 0.90)):
            try:
                th = two_stage_v3(yt, u, p, q, r, inv_margin=marg)[0]
                v = float(np.linalg.norm(th - ts))
            except Exception:
                v = np.nan
            (e_off if tag == 'off' else e_on).append(v)
    ja = np.array(jacs, float)
    mj, mn, mu = float(np.nanmax(ja)), float(np.nanmin(ja)), float(np.nanmean(ja))
    nbad = int(np.sum(ja >= 1.0))
    # closed-form bound: L_Phi = 2 sqrt(r) L_xi (delta_H + c_U s_phi)/kappa_ma^2
    # with L_xi = sqrt(r) G^2 s_e ; report with the paper's nominal factors
    LPhi = 2 * np.sqrt(r) * (np.sqrt(r) * G ** 2 * 1.0) * (1.345 + 1.0) / KAPPA_MA2
    f = lambda v: float(np.nanmean(v))
    rows.append((rho, G, LPhi, mu, mn, mj, nbad, f(e_off), f(e_on)))
    print(f"{rho:>7.2f}{G:>9.2f}{LPhi:>9.1f}{mu:>8.3f}{mn:>8.3f}{mj:>8.3f}"
          f"{f'{nbad}/{REPS}':>9}{f(e_off):>11.4f}{f(e_on):>10.4f}")

print()
allok = [x for x in rows if x[6] == 0]
if allok:
    print(f"  contraction holds in EVERY replication for radius <= "
          f"{max(x[0] for x in allok):.2f}")
allbad = [x for x in rows if x[6] == REPS]
if allbad:
    print(f"  fails in every replication from radius >= "
          f"{min(x[0] for x in allbad):.2f}"
          f"  (G there = {min(x[1] for x in allbad):.2f})")
marg = [x for x in rows if 0 < x[6] < REPS]
for x in marg:
    print(f"  radius {x[0]:.2f} is MARGINAL: {x[6]}/{REPS} replications fail, "
          f"mean {x[3]:.3f}, spread [{x[4]:.3f},{x[5]:.3f}]")
print(f"  nominal design c*=[0.4,-0.2] has root radius 0.690, G = "
      f"{gain_G(np.array([0.4,-0.2])):.2f}")

print("\nPaste this whole output back.")
