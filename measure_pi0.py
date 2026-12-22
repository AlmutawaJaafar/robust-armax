#!/usr/bin/env python3.10
"""
measure_pi0.py -- measure the quadratic-region curvature fraction pi_0.

WHY.  Lemma A.4 of the paper lower-bounds P(|a_t| <= 3/4) by a fourth-moment
Markov argument that needs delta_H >= 2.09 * C_max * sigma_4 ~ 4.40, whereas
the algorithm uses delta_H = 1.345 * s_hat ~ 1.47.  The bound is therefore
vacuous and has to be replaced by a measured design constant

    Sigma_{Q,M} := E[ phi_bar phi_bar^T 1{|eps_bar| <= delta_H/2}
                                        1{||phi_bar|| <= M} ]
    pi_0(M)     := lambda_min(Sigma_{Q,M}) / kappa_ell^2 .

The localised Theorem 1 then has curvature lambda_0 = (1-(p+1)eps)*pi_0*kappa_ell^2
and certified range     omega_0 * eps  <=  lambda_0 / (16 * M * (p+1) * tau*).

This script measures pi_0(M) on the nominal design and prints the resulting
certified range, so we can see whether Assumption 4's current 1.16e-4 holds,
improves, or tightens -- and hence whether Experiment 4 must be re-run.

READ-ONLY.  Writes one file, pi0_measurement.json.  Touches nothing else.

    python3.10 measure_pi0.py             # n = 400000, 3 seeds
    python3.10 measure_pi0.py 200000 2    # quicker
"""
import json
import sys

import numpy as np

from data_generation import (generate_armax_system, simulate_armax,
                             build_armax_regressor)
from proposed_method import compute_mad, irls_huber

P, Q, R_ORD = 2, 2, 2
K4, EPS_NOM, OMEGA0 = 3.0, 0.05, 0.01
TAU = (K4 / (OMEGA0 * EPS_NOM)) ** 0.25          # = 8.804, the tau* of the paper
EPS_BAR = 0.05                                    # design contamination bound


def one_seed(n, seed):
    a, b, c = generate_armax_system(P, Q, R_ORD, seed=42)
    theta_arx_star = np.concatenate([a, b])
    y, u, xi = simulate_armax(a, b, c, n, noise_type='gaussian',
                              sigma=1.0, seed=seed)

    Phi, y_raw, _ = build_armax_regressor(y, u, P, Q, r=0, e=None)
    s_row = np.minimum(1.0, TAU / np.maximum(np.linalg.norm(Phi, axis=1), 1e-12))
    Phi_th = Phi * s_row[:, None]
    y_th = y_raw * s_row

    # kappa_ell^2 from the UNtruncated population covariance
    Sig = Phi.T @ Phi / len(Phi)
    kappa_l2 = float(np.linalg.eigvalsh(Sig).min())

    # theta-tilde: minimiser of the clean truncated Huber objective.
    # Iterate IRLS to convergence with delta_H refreshed from the residuals.
    theta = np.linalg.lstsq(Phi_th, y_th, rcond=None)[0]
    w_all = np.ones(len(y_th))          # clean data: every row carries weight 1
    for _ in range(40):
        s_hat = compute_mad(y_th - Phi_th @ theta)
        dH = 1.345 * max(s_hat, 1e-9)
        new = irls_huber(Phi_th, y_th, dH, w_all, theta_init=theta)
        if np.linalg.norm(new - theta) < 1e-12:
            theta = new
            break
        theta = new
    theta_tilde = theta
    s_hat = compute_mad(y_th - Phi_th @ theta_tilde)
    dH = 1.345 * s_hat

    eps_bar = y_th - Phi_th @ theta_tilde          # population residual at theta-tilde
    nrm = np.linalg.norm(Phi_th, axis=1)
    in_quad = np.abs(eps_bar) <= dH / 2

    out = dict(seed=int(seed), n=int(n), kappa_l2=kappa_l2,
               s_hat=float(s_hat), delta_H=float(dH), tau_star=float(TAU),
               B_exact=float(np.linalg.norm(theta_tilde - theta_arx_star)),
               P_quad_half=float(in_quad.mean()),
               P_quad_3q=float((np.abs(eps_bar) <= 0.75 * dH).mean()),
               by_M={})

    for M in [2.0, 3.0, 4.0, 5.0, 6.0, 8.0, TAU]:
        sel = in_quad & (nrm <= M)
        if sel.sum() < 50 * (P + Q + 1):
            continue
        SQ = Phi_th[sel].T @ Phi_th[sel] / len(Phi_th)   # divide by n, not |sel|
        lam = float(np.linalg.eigvalsh(SQ).min())
        pi0 = lam / kappa_l2
        lam0 = (1 - (P + 1) * EPS_BAR) * pi0 * kappa_l2
        cert = lam0 / (16 * M * (P + 1) * TAU)
        out['by_M'][f"{M:.3f}"] = dict(
            M=float(M), frac_rows=float(sel.mean()), lam_min=lam, pi0=pi0,
            lambda0=lam0, certified_omega_eps=cert,
            eps_at_omega0_001=cert / 0.01, R_localisation=float(dH / (4 * M)))
    return out


if __name__ == '__main__':
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 400000
    nseed = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    runs = []
    for k in range(nseed):
        print(f"seed {20260826 + k} ...", flush=True)
        runs.append(one_seed(n, 20260826 + k))

    r0 = runs[0]
    print("\n" + "=" * 78)
    print(f"nominal design, n = {n}, {nseed} seeds")
    print("=" * 78)
    print(f"  kappa_ell^2        {np.mean([r['kappa_l2'] for r in runs]):.4f}"
          f"   (paper: 0.4486)")
    print(f"  s_hat              {np.mean([r['s_hat'] for r in runs]):.4f}")
    print(f"  delta_H            {np.mean([r['delta_H'] for r in runs]):.4f}"
          f"   (Lemma A.4 needs >= 4.40)")
    print(f"  tau*               {TAU:.4f}")
    print(f"  B_exact            {np.mean([r['B_exact'] for r in runs]):.4f}"
          f"   (paper: 0.2446 measured, B_1 = 0.2463)")
    print(f"  P(|eps| <= dH/2)   {np.mean([r['P_quad_half'] for r in runs]):.4f}")
    print(f"  P(|eps| <= 3dH/4)  {np.mean([r['P_quad_3q'] for r in runs]):.4f}"
          f"   (the paper's proof assumes >= 0.5)")

    print(f"\n  {'M':>7} {'rows':>7} {'pi_0':>8} {'lambda_0':>9}"
          f" {'cert w0*eps':>12} {'eps @ w0=.01':>13} {'R_loc':>7}")
    keys = sorted(r0['by_M'], key=float)
    best = None
    for k in keys:
        vals = [r['by_M'][k] for r in runs if k in r['by_M']]
        if not vals:
            continue
        m = {f: float(np.mean([v[f] for v in vals])) for f in vals[0]}
        flag = ""
        if best is None or m['certified_omega_eps'] > best[1]:
            best = (m['M'], m['certified_omega_eps'], m['eps_at_omega0_001'])
        print(f"  {m['M']:7.3f} {m['frac_rows']:7.3f} {m['pi0']:8.4f}"
              f" {m['lambda0']:9.4f} {m['certified_omega_eps']:12.3e}"
              f" {m['eps_at_omega0_001']:12.3%} {m['R_localisation']:7.4f}{flag}")

    print("\n" + "-" * 78)
    print(f"  BEST M = {best[0]:.3f}:  certified omega_0*eps = {best[1]:.3e}"
          f"   -> eps <= {best[2]:.2%} at omega_0 = 0.01")
    print(f"  PAPER'S CURRENT VALUE:   1.165e-04            -> eps <= 1.16%")
    verdict = ("UNCHANGED or BETTER -- Assumption 4 keeps its number, "
               "Experiment 4 need NOT be re-run."
               if best[1] >= 1.165e-4 else
               "TIGHTER -- Assumption 4's number changes, so Experiment 4 "
               "must be re-run at the new omega_0.")
    print(f"  VERDICT: {verdict}")
    print("-" * 78)

    json.dump(runs, open('pi0_measurement.json', 'w'), indent=1)
    print("\n  [saved] pi0_measurement.json")
    print("paste this whole output back.")
