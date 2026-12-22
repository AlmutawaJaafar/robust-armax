#!/usr/bin/env python3.10
"""
exp_certified_v2.py -- Experiment 4 re-run under the corrected Assumption 4.

WHY.  The submitted Assumption 4 came from the covariance step of Theorem 1:
    omega_0 * eps  <=  kappa_l^4 / (64 (p+1)^2 K^4)  =  1.1646e-4 .
The corrected Theorem 1 is localised around the pseudo-true parameter
theta-tilde, so the binding condition is a SCORE condition instead:
    omega_0 * eps  <=  lambda_0 / (16 * M * (p+1) * tau*) ,
    lambda_0 = (1 - (p+1) eps_bar) * pi_0 * kappa_l^2 .
With the measured pi_0 = 0.4127 at the best window M = 4 (measure_pi0.py,
400k samples x 3 seeds) this gives 9.301e-5, i.e. eps <= 0.93% at
omega_0 = 0.01, against the 1.16% currently stated.

This script reproduces exp_certified.py's protocol EXACTLY -- same system,
same seeds, same magnitude, same metric, REPS = 30 -- and reports the old
and new certified columns side by side so the change is visible.

Writes results_certified_v2.json ONLY.  results_certified.json is untouched.

    python3.10 exp_certified_v2.py
"""
import json

import numpy as np

from data_generation import (generate_armax_system, simulate_armax,
                             add_outliers, true_parameter_vector)
from robust_armax import two_stage_v3

BASE, REPS, N = 20260826, 30, 500

# ---- the two budgets -------------------------------------------------
KAPPA_L2 = 0.4486                    # paper's value (local exp_certified.py
                                     # rounds this to 0.447 and so gives
                                     # 1.156e-4; the published table uses
                                     # 0.4486 -> 1.1646e-4)
RHS_OLD = KAPPA_L2 ** 2 / (64 * 9 * 3.0)

PI0, M_WIN, TAU = 0.4127, 4.0, 8.8011     # measured by measure_pi0.py
EPS_BAR, P = 0.05, 2
ETA = 0.5          # half the population curvature reserved for the sampling
                   # deviation and the rows removed as false positives
LAMBDA0 = ETA * (1 - (P + 1) * EPS_BAR) * PI0 * KAPPA_L2
RHS_NEW = LAMBDA0 / (16 * M_WIN * (P + 1) * TAU)

# tau* is NOT a constant: stage1 sets tau_phi = (K4/(omega_0*eps_nom))**0.25,
# so lowering omega_0 RAISES tau* and tightens the budget.  The certified
# downweight is therefore the root of
#     omega_0 * eps * tau*(omega_0) = LAMBDA0 / (16*M*(p+1)) .
K4_CODE, EPS_NOM_CODE = 3.0, 0.05
BUDGET = LAMBDA0 / (16 * M_WIN * (P + 1))


def tau_of(om):
    return (K4_CODE / max(om * EPS_NOM_CODE, 1e-12)) ** 0.25


def certified_omega(eps):
    lo, hi = 1e-10, 0.01
    if lo * eps * tau_of(lo) > BUDGET:
        return lo
    if hi * eps * tau_of(hi) <= BUDGET:
        return hi
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if mid * eps * tau_of(mid) <= BUDGET:
            lo = mid
        else:
            hi = mid
    return lo

a, b, c = generate_armax_system(2, 2, 2, seed=42)
th = true_parameter_vector(a, b, c)

print(f"  old budget (covariance step)   omega_0*eps <= {RHS_OLD:.4e}"
      f"   -> eps <= {RHS_OLD/0.01:.2%} at omega_0=0.01")
print(f"  new budget (localisation step, eta={ETA}) at the design tau*:"
      f" omega_0*eps <= {RHS_NEW:.4e}"
      f"   -> eps <= {RHS_NEW/0.01:.2%} at omega_0=0.01")
print(f"  certified omega_0 solves omega_0*eps*tau*(omega_0) <= {BUDGET:.4e}:")
for _e in [0.01, 0.02, 0.05, 0.10]:
    _w = certified_omega(_e)
    print(f"    eps={_e:.2f}: omega_0 = {_w:.4e}  (tau* = {tau_of(_w):.2f})")
print(f"    lambda_0 = (1-{(P+1)*EPS_BAR:.2f})*{PI0}*{KAPPA_L2} = {LAMBDA0:.4f},"
      f"  M = {M_WIN}, tau* = {TAU}")
print()

hdr = (f"{'eps':>6} {'om0 OLD':>11} {'err OLD':>17} "
       f"{'om0 NEW':>11} {'err NEW':>17} {'default .01':>17} {'pen NEW':>9}")
print(hdr)
print("-" * len(hdr))

out = {'meta': dict(reps=REPS, n=N, base_seed=BASE, rhs_old=RHS_OLD,
                    rhs_new=RHS_NEW, pi0=PI0, M=M_WIN, tau=TAU,
                    kappa_l2=KAPPA_L2, lambda0=LAMBDA0)}


def run(om):
    e = []
    for rep in range(REPS):
        y, u, _ = simulate_armax(a, b, c, N, sigma=1.0, seed=BASE + rep)
        yt, _, _ = add_outliers(y, int(N * eps), outlier_magnitude=5.0,
                                seed=BASE + rep)
        e.append(np.linalg.norm(two_stage_v3(yt, u, 2, 2, 2, omega_0=om)[0] - th))
    e = np.array(e)
    return float(e.mean()), float(e.std(ddof=1) / np.sqrt(len(e)))


for eps in [0.01, 0.02, 0.05, 0.10]:
    om_old = min(0.01, RHS_OLD / eps)
    om_new = certified_omega(eps)       # solves the tau*(omega_0) coupling
    r_old = run(om_old)
    r_new = run(om_new)
    r_dflt = run(0.01)
    pen_new = 100 * (r_new[0] / r_dflt[0] - 1)
    pen_old = 100 * (r_old[0] / r_dflt[0] - 1)
    compliant = abs(om_new - 0.01) > 1e-12      # False => default is compliant
    out[str(eps)] = dict(omega_old=om_old, omega_new=om_new,
                         err_old=list(r_old), err_new=list(r_new),
                         err_default=list(r_dflt),
                         penalty_old=pen_old, penalty_new=pen_new,
                         default_compliant=not compliant)
    print(f"{eps:6.2f} {om_old:11.3e} {r_old[0]:.4f}+-{r_old[1]:.4f}".ljust(37)
          + f"{om_new:11.3e} {r_new[0]:.4f}+-{r_new[1]:.4f}".rjust(29)
          + f"{r_dflt[0]:.4f}+-{r_dflt[1]:.4f}".rjust(17)
          + f"{pen_new:+8.1f}%", flush=True)

print()
print("  Notes for the write-up:")
for eps in [0.01, 0.02, 0.05, 0.10]:
    d = out[str(eps)]
    if d['default_compliant']:
        print(f"    eps={eps:.2f}: default omega_0=0.01 IS compliant"
              f" -> certified and default coincide (penalty 0 by construction)")
    else:
        print(f"    eps={eps:.2f}: default omega_0=0.01 is NOT compliant"
              f" (needs <= {d['omega_new']:.3e}); penalty {d['penalty_new']:+.1f}%")
print(f"\n  max penalty under the new budget:"
      f" {max(out[str(e)]['penalty_new'] for e in [0.01,0.02,0.05,0.10]):+.1f}%"
      f"   (paper currently reports +5.4%)")

json.dump(out, open('results_certified_v2.json', 'w'), indent=1)
print("\n  [saved] results_certified_v2.json")
print("paste this whole output back.")
